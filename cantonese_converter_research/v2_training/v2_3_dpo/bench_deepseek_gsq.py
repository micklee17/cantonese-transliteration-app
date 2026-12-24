#!/usr/bin/env python3
"""Benchmark ISTA-DASLab DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF (IQ1_M) via llama-server --ple.

Total download: ~231.6 GB (121.0 GB backbone + 110.6 GB shared Engram IQ4_NL table),
~103 GB smaller than Unsloth UD-Q2_K_XL (334.8 GB).

By default keeps downloaded GGUF weights cached so Phase 5 DPO curation can reuse
them immediately without re-downloading. Pass `--cleanup` to remove HF cache afterward.
"""

from __future__ import annotations

import argparse
import json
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
import benchmark_cantonese_teachers as bct  # noqa: E402
from g2p_validator import G2PValidator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant", default="IQ1_M", choices=["IQ1_S", "IQ1_M", "IQ2_XXS"])
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--serve-only", action="store_true", help="Print paths and exit without running eval")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    repo_id = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    tag = f"deepseek_v4_1_gsq_rco_{args.quant.lower()}"
    server_bin = HERE / "llama.cpp" / "build" / "bin" / "llama-server"
    if not server_bin.exists():
        raise SystemExit(f"Missing llama-server at {server_bin}")

    print(f"=== Downloading {repo_id} ({args.quant} + Engram-IQ4_NL) ===", flush=True)
    t_dl = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"*GSQ-RCO-{args.quant}*.gguf", "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"],
        cache_dir=str(HF_CACHE),
    )
    shards = sorted(Path(local_dir).glob(f"*GSQ-RCO-{args.quant}*.gguf"))
    engram_files = sorted(Path(local_dir).glob("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"))
    if not shards or not engram_files:
        raise RuntimeError(f"Missing shards/engram under {local_dir}: shards={len(shards)}, engram={len(engram_files)}")
    first_gguf = shards[0]
    engram_gguf = engram_files[0]
    dl_sec = round(time.perf_counter() - t_dl, 1)
    print(f"Downloaded {len(shards)} backbone shards + Engram in {dl_sec}s", flush=True)
    print(f"  FIRST_GGUF={first_gguf}", flush=True)
    print(f"  ENGRAM_GGUF={engram_gguf}", flush=True)
    if args.serve_only:
        return 0

    eval_items = bct.load_eval_mini(DATA_DIR / "eval_mini.jsonl")
    polarity_rules = bct.load_polarity_rules(DATA_DIR / "l1_l2_deterministic_rules.json")
    validator = G2PValidator(
        trie_path=DATA_DIR / "trie.txt",
        overrides_path=DATA_DIR / "phrase_overrides.json",
        syllable_map_path=DATA_DIR / "jyutping_to_mandarin_pinyin.json",
    )

    proc = subprocess.Popen(
        [
            str(server_bin),
            "-m",
            str(first_gguf),
            "--ple",
            str(engram_gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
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
    out_path = RESULTS_DIR / "teacher_benchmark_results.json"
    summary: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    try:
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {out[-2500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            raise RuntimeError("llama-server health timeout")

        preds_raw: list[str] = []
        latencies: list[float] = []
        for idx, it in enumerate(eval_items):
            payload = {
                "model": "local",
                "messages": bct.make_messages(it["input"]),
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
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
                print(
                    f"  [{tag}] {idx + 1}/{len(eval_items)} ({ms:.0f}ms): {it['input']} -> {bct.clean_model_output(gen_text)}",
                    flush=True,
                )

        raw_m = bct.score_predictions(eval_items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=False)
        post_m = bct.score_predictions(eval_items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=True)
        summary[tag] = {
            "model_id": f"{repo_id}:{args.quant}",
            "tag": tag,
            "backend": "llama_cpp_cuda_ple",
            "download_sec": dl_sec,
            "first_gguf": str(first_gguf),
            "engram_gguf": str(engram_gguf),
            "raw": {k: v for k, v in raw_m.items() if k != "records"},
            "safe_s2t_post": {k: v for k, v in post_m.items() if k != "records"},
            "records": post_m["records"],
        }
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"SAVED {tag}:", summary[tag]["safe_s2t_post"], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        if args.cleanup:
            bct.clear_hf_model_cache(repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
