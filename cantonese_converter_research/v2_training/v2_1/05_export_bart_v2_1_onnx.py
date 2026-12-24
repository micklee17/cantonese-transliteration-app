#!/usr/bin/env python3
"""Stage 2.2 (V2.1): Export `checkpoints/bart_6e3d_v2_1_sft_best` to KV-cache ONNX
and produce + benchmark two quantized bundles:
1. `onnx_int8_dynamic`: `quant_pre_process` + `per_channel=True` + `QuantType.QUInt8`
   over `["MatMul", "Gemm", "Gather"]` on split decoders, then `merge_decoders(..., strict=False)`.
2. `onnx_fp16embed_int8`: `quant_pre_process` + `per_channel=True` + `QuantType.QUInt8`
   over `["MatMul", "Gemm"]` only, then convert float32 `Gather` embedding initializers to
   `FLOAT16` with downstream `Cast(to=FLOAT)` before merging decoders (lossless embeddings).

Evaluates both on `eval_mini.jsonl` (with `safe_s2t` input normalization) and records
sizes, exact/variant match, negative preservation, and 4-thread CPU P50 latency.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from optimum.onnx.graph_transformations import merge_decoders
from transformers import BertTokenizer

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
RESEARCH_DIR = V2_DIR.parent
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

sys.path.insert(0, str(V2_DIR))
from export_bart_onnx_int8 import clean_bart_decode, dir_onnx_size_mb, run_onnx_greedy_eval
from g2p_validator import safe_s2t


def cast_gather_embeddings_to_fp16(onnx_in: Path, onnx_out: Path, min_elems: int = 100_000) -> int:
    """Converts large FLOAT initializers consumed by `Gather` (word/position embeddings)
    to FLOAT16 and inserts `Cast(to=FLOAT)` after those `Gather` nodes (and before any
    remaining non-Gather float32 consumers if present).
    """
    model = onnx.load(str(onnx_in))
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    # Find initializers consumed by Gather vs non-Gather nodes
    gather_inits: set[str] = set()
    non_gather_consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in init_map:
            init = init_map[node.input[0]]
            if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
                gather_inits.add(node.input[0])
        else:
            for inp in node.input:
                if inp in init_map:
                    non_gather_consumers.setdefault(inp, []).append(node)

    converted_count = 0
    new_cast_nodes: list[onnx.NodeProto] = []
    # 1. Convert eligible initializers to FLOAT16
    for init_name in sorted(gather_inits):
        init = init_map[init_name]
        arr_fp32 = numpy_helper.to_array(init).astype(np.float32)
        arr_fp16 = arr_fp32.astype(np.float16)
        new_init = numpy_helper.from_array(arr_fp16, name=init_name)
        init.CopyFrom(new_init)
        converted_count += 1

        # If any non-Gather node still consumes this initializer, cast it back to FLOAT once
        if init_name in non_gather_consumers:
            fp32_alias = f"{init_name}__fp32_cast"
            cast_node = helper.make_node(
                "Cast",
                inputs=[init_name],
                outputs=[fp32_alias],
                to=TensorProto.FLOAT,
                name=f"Cast_{init_name}_to_fp32",
            )
            new_cast_nodes.append(cast_node)
            for consumer in non_gather_consumers[init_name]:
                for k, inp in enumerate(consumer.input):
                    if inp == init_name:
                        consumer.input[k] = fp32_alias

    # 2. Wrap Gather outputs so downstream Add/Mul/MatMul nodes continue receiving FLOAT
    rebuilt_nodes: list[onnx.NodeProto] = list(new_cast_nodes)
    # Remove value_info entries for converted initializers if present so checker re-infers cleanly
    vi_names_to_drop = set(gather_inits)
    for node in graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in gather_inits:
            orig_out = node.output[0]
            fp16_out = f"{orig_out}__fp16"
            node.output[0] = fp16_out
            cast_back = helper.make_node(
                "Cast",
                inputs=[fp16_out],
                outputs=[orig_out],
                to=TensorProto.FLOAT,
                name=f"Cast_{orig_out}_to_fp32",
            )
            rebuilt_nodes.append(node)
            rebuilt_nodes.append(cast_back)
        else:
            rebuilt_nodes.append(node)

    del graph.node[:]
    graph.node.extend(rebuilt_nodes)
    kept_vi = [vi for vi in graph.value_info if vi.name not in vi_names_to_drop]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)

    # Set IR/opset cleanly & validate
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_out))
    return converted_count


def bench_eval_mini_latency(onnx_dir: Path, tok: BertTokenizer, eval_items_s2t: list[dict[str, Any]]) -> dict[str, float]:
    """Quick CPU 4-thread eval_mini latency + prediction verification."""
    # Import here to reuse verified BartOnnxRunner
    from evaluate_ab_comparison import BartOnnxRunner, bench_summary

    runner = BartOnnxRunner(onnx_dir, onnx_dir, threads=4)
    queries = [it["input"] for it in eval_items_s2t[:50]]
    for q in queries[:10]:
        runner.infer(q)
    records = [runner.infer(q)[1:] for q in queries]
    return bench_summary(records)


def main() -> None:
    ckpt_dir = V2_DIR / "checkpoints" / "bart_6e3d_v2_1_sft_best"
    export_root = V2_DIR / "exports" / "bart_6e3d_v2_1"
    fp32_dir = export_root / "onnx_fp32"
    dyn_dir = export_root / "onnx_int8_dynamic"
    fp16emb_dir = export_root / "onnx_fp16embed_int8"
    pre_dir = export_root / "_tmp_pre"

    for d in (fp32_dir, dyn_dir, fp16emb_dir, pre_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export FP32 ONNX via optimum-cli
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

    tok = BertTokenizer.from_pretrained(ckpt_dir)
    eval_items_s2t = []
    for l in EVAL_MINI_PATH.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        it = json.loads(l)
        it["input"] = safe_s2t(it["input"])
        eval_items_s2t.append(it)

    fp32_eval = run_onnx_greedy_eval(fp32_dir, tok, eval_items_s2t)
    print(f"[FP32 ONNX (+s2t)] eval_mini pos={fp32_eval['pos_exact_variant_pct']}% neg={fp32_eval['neg_exact_pct']}%", flush=True)

    # 2. Quantization pre-processing once
    split_targets = ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]
    for fname in split_targets:
        if (fp32_dir / fname).exists():
            quant_pre_process(str(fp32_dir / fname), str(pre_dir / fname), skip_optimization=False)

    for target_dir in (dyn_dir, fp16emb_dir):
        for f in fp32_dir.iterdir():
            if f.suffix != ".onnx" and not f.name.endswith(".onnx_data"):
                shutil.copy2(f, target_dir / f.name)

    # 3. Variant 1: Full Dynamic INT8 (MatMul + Gemm + Gather)
    for fname in split_targets:
        quantize_dynamic(
            model_input=str(pre_dir / fname),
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
    dyn_eval = run_onnx_greedy_eval(dyn_dir, tok, eval_items_s2t)
    (dyn_dir / "decoder_model.onnx").unlink(missing_ok=True)
    (dyn_dir / "decoder_with_past_model.onnx").unlink(missing_ok=True)
    dyn_size = dir_onnx_size_mb(dyn_dir, ["encoder_model.onnx", "decoder_model_merged.onnx"])
    dyn_lat = bench_eval_mini_latency(dyn_dir, tok, eval_items_s2t)
    print(f"[Dynamic INT8] size={dyn_size} MB | eval_mini={dyn_eval['pos_exact_variant_pct']}%/{dyn_eval['neg_exact_pct']}% | P50={dyn_lat['total_p50_ms']} ms", flush=True)

    # 4. Variant 2: FP16 Gather Embeddings + INT8 Linear/MatMul/Gemm
    fp16_ok = False
    fp16_size = -1.0
    fp16_eval: dict[str, Any] = {}
    fp16_lat: dict[str, Any] = {}
    fp16_err: str | None = None
    try:
        for fname in split_targets:
            tmp_lin = pre_dir / f"lin_{fname}"
            quantize_dynamic(
                model_input=str(pre_dir / fname),
                model_output=str(tmp_lin),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            n_cast = cast_gather_embeddings_to_fp16(tmp_lin, fp16emb_dir / fname)
            print(f"  [FP16-Embed] {fname}: converted {n_cast} Gather embedding initializers to FP16", flush=True)

        merge_decoders(
            fp16emb_dir / "decoder_model.onnx",
            fp16emb_dir / "decoder_with_past_model.onnx",
            save_path=fp16emb_dir / "decoder_model_merged.onnx",
            strict=False,
        )
        fp16_eval = run_onnx_greedy_eval(fp16emb_dir, tok, eval_items_s2t)
        (fp16emb_dir / "decoder_model.onnx").unlink(missing_ok=True)
        (fp16emb_dir / "decoder_with_past_model.onnx").unlink(missing_ok=True)
        fp16_size = dir_onnx_size_mb(fp16emb_dir, ["encoder_model.onnx", "decoder_model_merged.onnx"])
        fp16_lat = bench_eval_mini_latency(fp16emb_dir, tok, eval_items_s2t)
        fp16_ok = True
        print(f"[FP16-Embed INT8] size={fp16_size} MB | eval_mini={fp16_eval['pos_exact_variant_pct']}%/{fp16_eval['neg_exact_pct']}% | P50={fp16_lat['total_p50_ms']} ms", flush=True)
    except Exception as exc:
        fp16_err = str(exc)
        print(f"[warn] FP16-Embed INT8 build/check failed: {exc}", flush=True)

    shutil.rmtree(pre_dir, ignore_errors=True)

    breakdown = {
        "fp32": {p.name: round(p.stat().st_size / 1024**2, 2) for p in fp32_dir.glob("*.onnx*")},
        "dynamic_int8": {p.name: round(p.stat().st_size / 1024**2, 2) for p in dyn_dir.glob("*.onnx*")},
        "fp16embed_int8": {p.name: round(p.stat().st_size / 1024**2, 2) for p in fp16emb_dir.glob("*.onnx*")} if fp16_ok else {},
    }
    meta = {
        "fp32_eval": fp32_eval,
        "dynamic_int8_mb": dyn_size,
        "dynamic_int8_eval": dyn_eval,
        "dynamic_int8_cpu4t_lat": dyn_lat,
        "fp16embed_int8_ok": fp16_ok,
        "fp16embed_int8_mb": fp16_size,
        "fp16embed_int8_eval": fp16_eval,
        "fp16embed_int8_cpu4t_lat": fp16_lat,
        "fp16embed_err": fp16_err,
        "file_breakdown_mb": breakdown,
    }
    (export_root / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
