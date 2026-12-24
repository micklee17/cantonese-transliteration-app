#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B-GGUF (Q8_0) via the compiled llama-server on sctsvr1.

Appends results to `results/teacher_benchmark_results.json` and cleans up the
GGUF cache immediately after finishing.
"""

from __future__ import annotations

import json
import os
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
import benchmark_cantonese_teachers as bct  # noqa: E402
from g2p_validator import G2PValidator  # noqa: E402


def main() -> int:
    from huggingface_hub import snapshot_download

    repo_id = "unsloth/Qwen4-35B-A3B-GGUF"
    quant = "Q8_0"
    server_bin = HERE / "llama.cpp" / "build" / "bin" / "llama-server"
    if not server_bin.exists():
        raise SystemExit(f"Missing llama-server at {server_bin}")

    eval_items = bct.load_eval_mini(DATA_DIR / "eval_mini.jsonl")
    polarity_rules = bct.load_polarity_rules(DATA_DIR / "l1_l2_deterministic_rules.json")
    validator = G2PValidator(
        trie_path=DATA_DIR / "trie.txt",
        overrides_path=DATA_DIR / "phrase_overrides.json",
        syllable_map_path=DATA_DIR / "jyutping_to_mandarin_pinyin.json",
    )

    print(f"=== Downloading {repo_id} ({quant}) ===", flush=True)
    t_dl = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{quant}/*"],
        cache_dir=str(HF_CACHE),
    )
    shards = sorted((Path(local_dir) / quant).glob("*.gguf"))
    if not shards:
        raise RuntimeError(f"No GGUF shards found under {local_dir}/{quant}")
    first_gguf = shards[0]
    dl_sec = round(time.perf_counter() - t_dl, 1)
    print(f"Downloaded {len(shards)} shards in {dl_sec}s -> {first_gguf}", flush=True)

    port = 18090
    proc = subprocess.Popen(
        [
            str(server_bin),
            "-m",
            str(first_gguf),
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
    out_path = RESULTS_DIR / "teacher_benchmark_results.json"
    summary: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    try:
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {out[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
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
                print(f"  [qwen4_35b_a3b] {idx + 1}/{len(eval_items)} ({ms:.0f}ms): {it['input']} -> {bct.clean_model_output(gen_text)}", flush=True)

        raw_m = bct.score_predictions(eval_items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=False)
        post_m = bct.score_predictions(eval_items, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=True)
        summary["qwen4_35b_a3b"] = {
            "model_id": f"{repo_id}:{quant}",
            "tag": "qwen4_35b_a3b",
            "backend": "llama_cpp_cuda",
            "download_sec": dl_sec,
            "raw": {k: v for k, v in raw_m.items() if k != "records"},
            "safe_s2t_post": {k: v for k, v in post_m.items() if k != "records"},
            "records": post_m["records"],
        }
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("SAVED qwen4_35b_a3b:", summary["qwen4_35b_a3b"]["safe_s2t_post"], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        bct.clear_hf_model_cache(repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
