#!/usr/bin/env python3
"""Sequential Cantonese teacher/judge benchmark on sctsvr1 (4x A800 80GB).

Evaluates three open-weight models on eval_mini.jsonl (65 items = 50 pos + 15 neg):
  1. Qwen/Qwen3.8-27B (BF16 on GPU 0)
  2. Qwen/Qwen4-35B-A3B (BF16 on GPU 0)
  3. unsloth/DeepSeek-V4.1-Flash-1214-GGUF (UD-Q2_K_XL via llama.cpp across 4x A800 + RAM)

Records exact outputs, variant exact-match, chrF++, negative preservation,
simplified-char leak count, G2P failure count, polarity-flip count, and
per-item latency. Cleans up unselected large model caches afterward when
`--cleanup-unselected` is set.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"
HF_CACHE = HERE / ".cache" / "hf"

sys.path.insert(0, str(HERE))

# Configure asset paths for g2p_validator before importing
os.environ.setdefault("HF_HOME", str(HF_CACHE))

import g2p_validator as gv  # noqa: E402
from g2p_validator import G2PValidator, detect_simplified_chars, safe_s2t  # noqa: E402

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

SYSTEM_PROMPT = (
    "你係一位香港母語粵語專家。請將用戶輸入嘅中文句子改寫成自然、地道嘅香港粵語口語（繁體中文）。\n"
    "規則：\n"
    "1. 只輸出改寫後嘅句子，唔好加任何解釋、引號、括號、拼音或者多餘前綴。\n"
    "2. 如果輸入已經係地道香港粵語口語，或者係菜名、地名、店名、專有名詞，請原樣輸出。\n"
    "3. 必須保留原意、數字、肯定/否定、方向、時間同埋禮貌程度。\n"
    "4. 嚴禁輸出簡體字，必須使用香港繁體中文。"
)

FEW_SHOT = [
    ("這個多少錢", "呢個幾多錢"),
    ("不要辣，幫我打包", "唔要辣，幫我拎走"),
    ("一杯冰檸檬茶，少糖", "一杯凍檸茶，少甜"),
    ("楊枝甘露", "楊枝甘露"),
    ("我頭先已經食咗飯喇，唔該晒。", "我頭先已經食咗飯喇，唔該晒。"),
]


def norm_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[\s。？！，、；：,.!?;:~～…\"'“”‘’「」『』（）()]+", "", s)
    return s


def clean_model_output(raw: str) -> str:
    text = raw.strip()
    # Strip <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in text:
        text = text.split("<think>")[0].strip()
    # Take first non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    out = lines[0]
    out = re.sub(r"^(粵語|口語|輸出|改寫|答案)\s*[:：]\s*", "", out)
    out = out.strip().strip('"“”\'「」『』')
    return out.strip()


def load_eval_mini(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_polarity_rules(rules_path: Path) -> dict[str, list[str]]:
    if not rules_path.exists():
        return {}
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    return data.get("polarity_rules", {})


def simple_polarity_check(src: str, pred: str, rules: dict[str, list[str]]) -> str | None:
    if not rules or not src or not pred:
        return None
    s = safe_s2t(src)
    p = safe_s2t(pred)
    close_s = rules.get("close_strict", [])
    close_a = rules.get("close_allow", [])
    open_s = rules.get("open_strict", [])
    open_a = rules.get("open_allow", [])
    if any(k in s for k in close_s) and not any(k in s for k in open_s):
        if any(k in p for k in open_s) and not any(k in p for k in close_a):
            return "close->open"
    if any(k in s for k in open_s) and not any(k in s for k in close_s):
        if any(k in p for k in close_s) and not any(k in p for k in open_a):
            return "open->close"
    s_lr, p_lr = s.replace("左右", ""), p.replace("左右", "")
    if "左" in s_lr and "右" not in s_lr and "右" in p_lr and "左" not in p_lr:
        return "left->right"
    if "右" in s_lr and "左" not in s_lr and "左" in p_lr and "右" not in p_lr:
        return "right->left"
    return None


def make_messages(src: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEW_SHOT:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": src})
    return msgs


def score_predictions(
    items: list[dict[str, Any]],
    preds_raw: list[str],
    latencies_ms: list[float],
    validator: G2PValidator,
    polarity_rules: dict[str, list[str]],
    apply_safe_s2t_post: bool = False,
) -> dict[str, Any]:
    pos_exact = pos_tot = 0
    neg_ok = neg_tot = 0
    simp_leaks_raw = 0
    simp_leaks_post = 0
    g2p_fails = 0
    pol_flips = 0
    pos_refs: list[str] = []
    pos_hyps: list[str] = []
    records = []

    for it, raw, ms in zip(items, preds_raw, latencies_ms):
        cleaned = clean_model_output(raw)
        if detect_simplified_chars(cleaned):
            simp_leaks_raw += 1
        final = safe_s2t(cleaned) if apply_safe_s2t_post else cleaned
        if detect_simplified_chars(final):
            simp_leaks_post += 1
        ok_g2p, miss, unm = validator.check_text(final)
        if not ok_g2p:
            g2p_fails += 1
        flip = simple_polarity_check(it["input"], final, polarity_rules)
        if flip:
            pol_flips += 1

        p_norm = norm_text(final)
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {norm_text(v) for v in it.get("acceptable_variants", [])}
            variants.add(norm_text(it["reference"]))
            is_ok = p_norm in variants
            if is_ok:
                pos_exact += 1
            pos_refs.append(it["reference"])
            pos_hyps.append(final)
        else:
            neg_tot += 1
            is_ok = p_norm == norm_text(it["input"])
            if is_ok:
                neg_ok += 1

        records.append(
            {
                "id": it["id"],
                "should_rewrite": it["should_rewrite"],
                "input": it["input"],
                "reference": it["reference"],
                "raw": raw,
                "pred": final,
                "exact_or_variant": is_ok,
                "g2p_ok": ok_g2p,
                "g2p_missing": miss,
                "g2p_unmapped": unm,
                "simp_raw": bool(detect_simplified_chars(cleaned)),
                "polarity_flip": flip,
                "latency_ms": round(ms, 1),
            }
        )

    chrf = 0.0
    if sacrebleu is not None and pos_hyps:
        chrf = round(float(sacrebleu.corpus_chrf(pos_hyps, [pos_refs], word_order=2).score), 2)

    mean_ms = round(sum(latencies_ms) / max(1, len(latencies_ms)), 1)
    sorted_ms = sorted(latencies_ms)
    p50_ms = round(sorted_ms[len(sorted_ms) // 2], 1) if sorted_ms else 0.0

    return {
        "n_total": len(items),
        "n_pos": pos_tot,
        "n_neg": neg_tot,
        "pos_exact_variant_pct": round(100.0 * pos_exact / max(1, pos_tot), 2),
        "pos_chrf2": chrf,
        "neg_preservation_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "simp_leak_raw_count": simp_leaks_raw,
        "simp_leak_post_count": simp_leaks_post,
        "g2p_fail_count": g2p_fails,
        "polarity_flip_count": pol_flips,
        "mean_latency_ms": mean_ms,
        "p50_latency_ms": p50_ms,
        "records": records,
    }


def free_disk_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def bench_hf_transformers(
    model_id: str,
    tag: str,
    items: list[dict[str, Any]],
    validator: G2PValidator,
    polarity_rules: dict[str, list[str]],
) -> dict[str, Any]:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== [{tag}] Loading {model_id} (BF16) ===", flush=True)
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({e}), trying AutoModelForImageTextToText...", flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    model.eval()
    load_sec = round(time.perf_counter() - t_load, 1)
    print(f"[{tag}] Loaded in {load_sec}s", flush=True)

    preds_raw: list[str] = []
    latencies: list[float] = []

    for idx, it in enumerate(items):
        msgs = make_messages(it["input"])
        try:
            prompt = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[-1]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        gen_text = tok.decode(out_ids[0][in_len:], skip_special_tokens=True)
        preds_raw.append(gen_text)
        latencies.append(ms)
        if (idx + 1) % 15 == 0 or idx == 0:
            print(f"  [{tag}] {idx + 1}/{len(items)} ({ms:.0f}ms): {it['input']} -> {clean_model_output(gen_text)}", flush=True)

    raw_metrics = score_predictions(items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=False)
    post_metrics = score_predictions(items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=True)

    del model
    del tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "tag": tag,
        "backend": "transformers_bf16",
        "load_sec": load_sec,
        "raw": {k: v for k, v in raw_metrics.items() if k != "records"},
        "safe_s2t_post": {k: v for k, v in post_metrics.items() if k != "records"},
        "records": post_metrics["records"],
    }


def ensure_llama_cpp(work_dir: Path) -> Path:
    llama_dir = work_dir / "llama.cpp"
    server_bin = llama_dir / "build" / "bin" / "llama-server"
    if server_bin.exists():
        return server_bin
    print("=== Cloning and building llama.cpp (CUDA) for DeepSeek-V4.1-Flash-1214-GGUF ===", flush=True)
    if not llama_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    env = os.environ.copy()
    venv_bin = str(HERE / ".venv" / "bin")
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    if Path("/usr/local/cuda-12/bin/nvcc").exists():
        env["PATH"] = f"/usr/local/cuda-12/bin:{env['PATH']}"
        env["CUDA_HOME"] = "/usr/local/cuda-12"
    cmake_bin = str(HERE / ".venv" / "bin" / "cmake") if (HERE / ".venv" / "bin" / "cmake").exists() else "cmake"
    subprocess.run(
        [
            cmake_bin,
            "-B",
            str(llama_dir / "build"),
            "-S",
            str(llama_dir),
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=80",
            "-DLLAMA_CURL=OFF",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [cmake_bin, "--build", str(llama_dir / "build"), "--config", "Release", "--target", "llama-server", "-j", "16"],
        check=True,
        env=env,
    )
    return server_bin


def bench_deepseek_gguf(
    repo_id: str,
    quant_pattern: str,
    tag: str,
    items: list[dict[str, Any]],
    validator: G2PValidator,
    polarity_rules: dict[str, list[str]],
) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    free_gb = free_disk_gb(HERE)
    print(f"\n=== [{tag}] Free disk before DeepSeek download: {free_gb:.1f} GB ===", flush=True)
    if free_gb < 420.0:
        return {
            "model_id": f"{repo_id}:{quant_pattern}",
            "tag": tag,
            "backend": "llama_cpp_cuda",
            "skipped": True,
            "reason": f"insufficient_disk_gb ({free_gb:.1f} < 420.0)",
        }

    server_bin = ensure_llama_cpp(HERE)

    api = HfApi()
    files = api.list_repo_files(repo_id)
    target_files = [f for f in files if quant_pattern in f and f.endswith(".gguf")]
    # Also include Engram shards if present for that quant
    if not target_files:
        return {
            "model_id": f"{repo_id}:{quant_pattern}",
            "tag": tag,
            "backend": "llama_cpp_cuda",
            "skipped": True,
            "reason": f"no_files_matching_{quant_pattern}",
            "available_sample": [f for f in files if f.endswith(".gguf")][:30],
        }
    target_files.sort()
    first_gguf = target_files[0]
    print(f"[{tag}] Downloading {len(target_files)} GGUF shards matching '{quant_pattern}' (first={first_gguf})...", flush=True)

    t_dl = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"*{quant_pattern}*"],
        cache_dir=str(HF_CACHE),
    )
    model_path = Path(local_dir) / first_gguf
    dl_sec = round(time.perf_counter() - t_dl, 1)
    print(f"[{tag}] Downloaded in {dl_sec}s -> {model_path}", flush=True)

    port = 18089
    proc = subprocess.Popen(
        [
            str(server_bin),
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "4096",
            "-ngl",
            "999",
            "--split-mode",
            "layer",
            "--jinja",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for /health
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {out[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            raise RuntimeError("llama-server health check timed out after 360s")

        preds_raw: list[str] = []
        latencies: list[float] = []
        for idx, it in enumerate(items):
            payload = {
                "model": "local",
                "messages": make_messages(it["input"]),
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode("utf-8"))
            ms = (time.perf_counter() - t0) * 1000.0
            gen_text = resp["choices"][0]["message"]["content"] or ""
            preds_raw.append(gen_text)
            latencies.append(ms)
            if (idx + 1) % 15 == 0 or idx == 0:
                print(f"  [{tag}] {idx + 1}/{len(items)} ({ms:.0f}ms): {it['input']} -> {clean_model_output(gen_text)}", flush=True)

        raw_metrics = score_predictions(items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=False)
        post_metrics = score_predictions(items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=True)

        return {
            "model_id": f"{repo_id}:{quant_pattern}",
            "tag": tag,
            "backend": "llama_cpp_cuda",
            "download_sec": dl_sec,
            "raw": {k: v for k, v in raw_metrics.items() if k != "records"},
            "safe_s2t_post": {k: v for k, v in post_metrics.items() if k != "records"},
            "records": post_metrics["records"],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def clear_hf_model_cache(repo_id: str) -> None:
    slug = "models--" + repo_id.replace("/", "--")
    for root in (HF_CACHE, HF_CACHE / "hub"):
        target = root / slug
        if target.exists():
            print(f"[Cleanup] Removing {target}", flush=True)
            shutil.rmtree(target, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen3.8,qwen4,deepseek")
    parser.add_argument("--deepseek-quant", default="UD-Q2_K_XL")
    parser.add_argument("--cleanup-each", action="store_true", default=True)
    parser.add_argument("--no-cleanup", action="store_true")
    args = parser.parse_args()

    cleanup_each = args.cleanup_each and not args.no_cleanup
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    # Point G2PValidator at uploaded assets
    trie_path = DATA_DIR / "trie.txt"
    overrides_path = DATA_DIR / "phrase_overrides.json"
    map_path = DATA_DIR / "jyutping_to_mandarin_pinyin.json"
    validator = G2PValidator(
        trie_path=trie_path,
        overrides_path=overrides_path,
        syllable_map_path=map_path,
    )

    eval_items = load_eval_mini(DATA_DIR / "eval_mini.jsonl")
    polarity_rules = load_polarity_rules(DATA_DIR / "l1_l2_deterministic_rules.json")
    wanted = {m.strip().lower() for m in args.models.split(",") if m.strip()}

    out_path = RESULTS_DIR / "teacher_benchmark_results.json"
    summary: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    def save_progress() -> None:
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if "qwen3.8" in wanted:
        try:
            summary["qwen3.8_27b"] = bench_hf_transformers("Qwen/Qwen3.8-27B", "qwen3.8_27b", eval_items, validator, polarity_rules)
        except Exception as e:
            summary["qwen3.8_27b"] = {"error": str(e)}
            print(f"[qwen3.8_27b] ERROR: {e}", flush=True)
        save_progress()
        if cleanup_each:
            clear_hf_model_cache("Qwen/Qwen3.8-27B")

    if "qwen4" in wanted:
        try:
            summary["qwen4_35b_a3b"] = bench_hf_transformers("Qwen/Qwen4-35B-A3B", "qwen4_35b_a3b", eval_items, validator, polarity_rules)
        except Exception as e:
            summary["qwen4_35b_a3b"] = {"error": str(e)}
            print(f"[qwen4_35b_a3b] ERROR: {e}", flush=True)
        save_progress()
        if cleanup_each:
            clear_hf_model_cache("Qwen/Qwen4-35B-A3B")

    if "deepseek" in wanted:
        try:
            summary["deepseek_v4_1_flash_1214"] = bench_deepseek_gguf(
                "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                args.deepseek_quant,
                "deepseek_v4_1_flash_1214",
                eval_items,
                validator,
                polarity_rules,
            )
        except Exception as e:
            summary["deepseek_v4_1_flash_1214"] = {"error": str(e)}
            print(f"[deepseek_v4_1_flash_1214] ERROR: {e}", flush=True)
        save_progress()
        if cleanup_each:
            clear_hf_model_cache("unsloth/DeepSeek-V4.1-Flash-1214-GGUF")

    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    for k, v in summary.items():
        if "safe_s2t_post" in v:
            m = v["safe_s2t_post"]
            print(
                f"  {k:28s} | exact={m['pos_exact_variant_pct']:5.1f}% | chrF++={m['pos_chrf2']:5.2f} "
                f"| neg={m['neg_preservation_pct']:5.1f}% | simp_raw={m['simp_leak_raw_count']} "
                f"| g2p_fail={m['g2p_fail_count']} | p50={m['p50_latency_ms']}ms",
                flush=True,
            )
        else:
            print(f"  {k:28s} | {v}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
