#!/usr/bin/env python3
"""Stage 2A Export: Convert fine-tuned Gemma-3-270M-it to BF16 GGUF and Q4_K_M GGUF (with imatrix)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
DATA_DIR = V2_DIR / "data"
CKPT_DIR = V2_DIR / "checkpoints" / "gemma3_270m_sft_best"
EXPORT_DIR = V2_DIR / "exports" / "gemma3_270m"
CONVERT_SCRIPT = V2_DIR / "tools" / "convert_hf_to_gguf.py"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

LLAMA_BIN_DIR = Path("/home/mick/ai/src/llama.cpp-b8407/llama-b8407-ubuntu-24.04-rocm-7.2.1-gfx110X-gfx115X-gfx120X-x64")


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not CKPT_DIR.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CKPT_DIR}")

    py_env = os.environ.copy()
    py_env["HSA_ENABLE_DXG_DETECTION"] = "1"

    llama_env = py_env.copy()
    llama_env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{llama_env.get('LD_LIBRARY_PATH', '')}"

    bf16_gguf = EXPORT_DIR / "gemma3_270m_sft_bf16.gguf"
    q4_gguf = EXPORT_DIR / "gemma3_270m_sft_q4_k_m.gguf"
    imatrix_txt = EXPORT_DIR / "imatrix_calib_500.txt"
    imatrix_dat = EXPORT_DIR / "gemma3_270m_imatrix.dat"

    # 1. Convert HF -> BF16 GGUF (clean env without llama.cpp LD_LIBRARY_PATH)
    run_cmd([
        sys.executable,
        str(CONVERT_SCRIPT),
        str(CKPT_DIR),
        "--outfile", str(bf16_gguf),
        "--outtype", "bf16",
    ], py_env)

    # 2. Build 500-sample Val calibration file matching exact SFT prompt template
    val_lines = [json.loads(l) for l in (DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    calib_blocks = []
    for r in val_lines[:500]:
        calib_blocks.append(f"<start_of_turn>user\n粵：{r['src']}<end_of_turn>\n<start_of_turn>model\n{r['tgt']}<end_of_turn>")
    imatrix_txt.write_text("\n".join(calib_blocks) + "\n", encoding="utf-8")

    # 3. Attempt imatrix + Q4_K_M quantization (fallback to standard Q4_K_M if imatrix fails)
    use_imatrix = False
    llama_imatrix = LLAMA_BIN_DIR / "llama-imatrix"
    llama_quantize = LLAMA_BIN_DIR / "llama-quantize"
    if llama_imatrix.exists():
        try:
            t0 = time.perf_counter()
            run_cmd([
                str(llama_imatrix),
                "-m", str(bf16_gguf),
                "-f", str(imatrix_txt),
                "-o", str(imatrix_dat),
                "-c", "512",
                "-b", "256",
                "-ngl", "99",
                "--chunks", "64",
            ], llama_env)
            if imatrix_dat.exists() and imatrix_dat.stat().st_size > 0:
                use_imatrix = True
                print(f"[imatrix] Generated in {time.perf_counter() - t0:.1f}s ({imatrix_dat.stat().st_size} bytes)")
        except Exception as exc:
            print(f"[warn] llama-imatrix failed ({exc}); falling back to standard Q4_K_M quantize")

    q_cmd = [str(llama_quantize)]
    if use_imatrix:
        q_cmd += ["--imatrix", str(imatrix_dat)]
    q_cmd += [str(bf16_gguf), str(q4_gguf), "Q4_K_M"]
    run_cmd(q_cmd, llama_env)

    bf16_mb = round(bf16_gguf.stat().st_size / (1024 * 1024), 2)
    q4_mb = round(q4_gguf.stat().st_size / (1024 * 1024), 2)
    print(f"\n[GGUF Sizes] BF16={bf16_mb} MB | Q4_K_M={q4_mb} MB (imatrix={use_imatrix})")

    # 4. Quick smoke test on 5 eval_mini items via llama-completion / llama-cli
    llama_comp = LLAMA_BIN_DIR / "llama-completion"
    if not llama_comp.exists():
        llama_comp = LLAMA_BIN_DIR / "llama-cli"

    eval_items = [json.loads(l) for l in EVAL_MINI_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    smoke_items = [eval_items[0], eval_items[1], eval_items[17], eval_items[50], eval_items[62]]
    print("\n=== GGUF Q4_K_M SMOKE TEST ===")
    for it in smoke_items:
        prompt = f"<start_of_turn>user\n粵：{it['input']}<end_of_turn>\n<start_of_turn>model\n"
        cmd = [
            str(llama_comp),
            "-m", str(q4_gguf),
            "-p", prompt,
            "-n", "48",
            "--temp", "0",
            "--top-k", "1",
            "-ngl", "99",
            "--no-display-prompt",
            "-no-cnv",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=llama_env)
        out = res.stdout.strip().split("<end_of_turn>")[0].strip()
        print(f"  {it['id']}: {it['input']} -> {out!r} (ref={it['reference']!r})")

    meta = {
        "bf16_gguf": str(bf16_gguf),
        "bf16_mb": bf16_mb,
        "q4_k_m_gguf": str(q4_gguf),
        "q4_k_m_mb": q4_mb,
        "imatrix_used": use_imatrix,
    }
    (EXPORT_DIR / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
