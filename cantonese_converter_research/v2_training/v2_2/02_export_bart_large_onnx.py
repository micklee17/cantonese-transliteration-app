#!/usr/bin/env python3
"""Stage 1 / Track 1 (V2.2): Export `checkpoints/bart_large_{arch}_v2_2_sft_best` to
KV-cache ONNX FP32 and Dynamic INT8 (`quant_pre_process` + `per_channel=True` +
`QuantType.QUInt8` over split decoders FIRST, then `merge_decoders(..., strict=False)`).

Evaluates FP32 vs Dynamic INT8 on `eval_mini.jsonl` (+ `safe_s2t`) with `BartOnnxRunnerV22`
(`no_repeat_ngram_size=3`) and measures CPU 4-thread & 1-thread P50/P95 latency.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from optimum.onnx.graph_transformations import merge_decoders
from transformers import BertTokenizer

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
RESEARCH_DIR = V2_DIR.parent
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_2_DIR))

from evaluate_ab_comparison import bench_summary, norm_text
from export_bart_onnx_int8 import dir_onnx_size_mb
from g2p_validator import safe_s2t
from v2_2_utils import BartOnnxRunnerV22


def eval_runner_eval_mini(runner: BartOnnxRunnerV22, items_s2t: list[dict[str, Any]]) -> dict[str, Any]:
    pos_ok = pos_tot = neg_ok = neg_tot = 0
    samples = []
    recs = []
    for i, it in enumerate(items_s2t):
        pred, ttft, tot = runner.infer(it["input"])
        recs.append((ttft, tot))
        p_norm = norm_text(pred)
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {norm_text(v) for v in it.get("acceptable_variants", [])}
            variants.add(norm_text(it["reference"]))
            if p_norm in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if p_norm == norm_text(it["input"]):
                neg_ok += 1
        if len(samples) < 4:
            samples.append({"id": it["id"], "in": it["input"], "pred": pred})
    return {
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_exact_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "samples": samples,
    }


def bench_latency(onnx_dir: Path, tok_dir: Path, items_s2t: list[dict[str, Any]], threads: int) -> dict[str, float]:
    runner = BartOnnxRunnerV22(onnx_dir, tok_dir, threads=threads, no_repeat_ngram_size=3)
    queries = [it["input"] for it in items_s2t]
    for q in queries[:10]:
        runner.infer(q)
    records = [runner.infer(q)[1:] for q in queries]
    return bench_summary(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["8e4d", "12e4d"], required=True)
    args = parser.parse_args()

    ckpt_dir = V2_DIR / "checkpoints" / f"bart_large_{args.arch}_v2_2_sft_best"
    export_root = V2_DIR / "exports" / f"bart_large_{args.arch}_v2_2"
    fp32_dir = export_root / "onnx_fp32"
    dyn_dir = export_root / "onnx_int8_dynamic"
    pre_dir = export_root / "_tmp_pre"

    for d in (fp32_dir, dyn_dir, pre_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export FP32 KV-cache ONNX via optimum-cli
    if (fp32_dir / "encoder_model.onnx").exists() and (fp32_dir / "decoder_model_merged.onnx").exists():
        print(f"Reusing existing FP32 ONNX export in {fp32_dir}", flush=True)
    else:
        optimum_cli = str(Path(sys.executable).parent / "optimum-cli")
        cmd = [
            optimum_cli,
            "export",
            "onnx",
            "--model", str(ckpt_dir),
            "--task", "text2text-generation-with-past",
            "--opset", "17",
            str(fp32_dir),
        ]
        print("RUN:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    eval_items_s2t = []
    for l in EVAL_MINI_PATH.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        it = json.loads(l)
        it["input"] = safe_s2t(it["input"])
        eval_items_s2t.append(it)

    fp32_runner = BartOnnxRunnerV22(fp32_dir, ckpt_dir, threads=4, no_repeat_ngram_size=3)
    fp32_eval = eval_runner_eval_mini(fp32_runner, eval_items_s2t)
    print(f"[FP32 ONNX ({args.arch}, +s2t, ng3)] eval_mini pos={fp32_eval['pos_exact_variant_pct']}% neg={fp32_eval['neg_exact_pct']}%", flush=True)
    del fp32_runner

    # 2. Pre-process & Dynamic INT8 quantize split decoders FIRST (per_channel + QUInt8)
    split_targets = ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]
    for f in fp32_dir.iterdir():
        if f.suffix != ".onnx" and not f.name.endswith(".onnx_data"):
            shutil.copy2(f, dyn_dir / f.name)

    for fname in split_targets:
        src_fp32 = fp32_dir / fname
        if not src_fp32.exists():
            continue
        pre_out = pre_dir / fname
        quant_pre_process(str(src_fp32), str(pre_out), skip_optimization=False)
        quantize_dynamic(
            model_input=str(pre_out),
            model_output=str(dyn_dir / fname),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        )

    merge_decoders(
        dyn_dir / "decoder_model.onnx",
        dyn_dir / "decoder_with_past_model.onnx",
        save_path=dyn_dir / "decoder_model_merged.onnx",
        strict=False,
    )
    dyn_runner = BartOnnxRunnerV22(dyn_dir, ckpt_dir, threads=4, no_repeat_ngram_size=3)
    dyn_eval = eval_runner_eval_mini(dyn_runner, eval_items_s2t)
    del dyn_runner

    (dyn_dir / "decoder_model.onnx").unlink(missing_ok=True)
    (dyn_dir / "decoder_with_past_model.onnx").unlink(missing_ok=True)
    shutil.rmtree(pre_dir, ignore_errors=True)

    dyn_size = dir_onnx_size_mb(dyn_dir, ["encoder_model.onnx", "decoder_model_merged.onnx"])
    lat_4t = bench_latency(dyn_dir, ckpt_dir, eval_items_s2t, threads=4)
    lat_1t = bench_latency(dyn_dir, ckpt_dir, eval_items_s2t, threads=1)

    breakdown = {
        "fp32": {p.name: round(p.stat().st_size / 1024**2, 2) for p in fp32_dir.glob("*.onnx*")},
        "dynamic_int8": {p.name: round(p.stat().st_size / 1024**2, 2) for p in dyn_dir.glob("*.onnx*")},
    }
    meta = {
        "arch": f"bart_large_{args.arch}_v2_2",
        "fp32_eval": fp32_eval,
        "dynamic_int8_mb": dyn_size,
        "dynamic_int8_eval": dyn_eval,
        "latency_cpu_4t_eval_mini": lat_4t,
        "latency_cpu_1t_eval_mini": lat_1t,
        "file_breakdown_mb": breakdown,
    }
    (export_root / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Dynamic INT8 ({args.arch})] size={dyn_size} MB | eval_mini={dyn_eval['pos_exact_variant_pct']}%/{dyn_eval['neg_exact_pct']}% | CPU4T P50={lat_4t['total_p50_ms']} ms", flush=True)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
