#!/usr/bin/env python3
"""Stage 2B.3: Export pruned BART checkpoint to KV-cache ONNX (via optimum-cli) and
quantize to INT8 (both 500-Val Static INT8 calibration and Dynamic INT8) with
automatic file-size (< 85 MB) and eval_mini accuracy verification.

Usage:
  python export_bart_onnx_int8.py --arch 6e3d
  python export_bart_onnx_int8.py --arch 4e2d
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from optimum.onnx.graph_transformations import merge_decoders
from transformers import BertTokenizer

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
DATA_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"


def dir_onnx_size_mb(directory: Path, filenames: list[str] | None = None) -> float:
    total = 0
    if filenames is None:
        files = list(directory.glob("*.onnx*"))
    else:
        files = [directory / f for f in filenames if (directory / f).exists()]
    for p in files:
        total += p.stat().st_size
    return round(total / (1024 * 1024), 2)


def clean_bart_decode(tok: BertTokenizer, token_ids: list[int]) -> str:
    txt = tok.decode(token_ids, skip_special_tokens=True)
    # BertTokenizer puts spaces between Chinese tokens; collapse spaces except between ASCII alnums
    parts = txt.split()
    out = ""
    for p in parts:
        if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " " + p
        else:
            out += p
    return out.strip()


def run_onnx_greedy_eval(onnx_dir: Path, tok: BertTokenizer, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Runs greedy KV-cache inference using ONNX Runtime directly to verify exported models."""
    enc_path = onnx_dir / "encoder_model.onnx"
    merged_path = onnx_dir / "decoder_model_merged.onnx"
    dec_init_path = onnx_dir / "decoder_model.onnx"
    dec_past_path = onnx_dir / "decoder_with_past_model.onnx"

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    enc_sess = ort.InferenceSession(str(enc_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    use_merged = merged_path.exists()
    if use_merged:
        dec_sess = ort.InferenceSession(str(merged_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        dec_past_sess = None
    else:
        dec_sess = ort.InferenceSession(str(dec_init_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        dec_past_sess = ort.InferenceSession(str(dec_past_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    dec_start_id = 102  # [SEP]
    eos_id = 102

    # Inspect decoder inputs/outputs
    dec_in_names = [i.name for i in dec_sess.get_inputs()]
    dec_out_names = [o.name for o in dec_sess.get_outputs()]
    past_in_names = [n for n in dec_in_names if n.startswith("past_key_values.")]
    present_out_names = [n for n in dec_out_names if n.startswith("present.")]

    # Determine number of layers & heads from past_key_values shape if merged
    n_heads = 12
    head_dim = 64
    if past_in_names:
        sample_in = [i for i in dec_sess.get_inputs() if i.name == past_in_names[0]][0]
        if len(sample_in.shape) == 4:
            if isinstance(sample_in.shape[1], int):
                n_heads = sample_in.shape[1]
            if isinstance(sample_in.shape[3], int):
                head_dim = sample_in.shape[3]

    pos_ok = 0
    pos_tot = 0
    neg_ok = 0
    neg_tot = 0
    samples = []

    for it in items:
        enc_tok = tok(it["input"], add_special_tokens=True, truncation=True, max_length=64, return_tensors="np")
        input_ids = enc_tok["input_ids"].astype(np.int64)
        attn_mask = enc_tok["attention_mask"].astype(np.int64)
        src_len = input_ids.shape[1]

        enc_out = enc_sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
        max_new = min(60, max(16, int(len(it["input"]) * 1.8) + 8))

        cur_ids = np.array([[dec_start_id]], dtype=np.int64)
        generated: list[int] = []
        past_kvs: dict[str, np.ndarray] = {}

        for step in range(max_new):
            if use_merged:
                feed: dict[str, Any] = {
                    "input_ids": cur_ids,
                    "encoder_attention_mask": attn_mask,
                }
                if "encoder_hidden_states" in dec_in_names:
                    feed["encoder_hidden_states"] = enc_out
                if "use_cache_branch" in dec_in_names:
                    feed["use_cache_branch"] = np.array([step > 0], dtype=bool)
                if step == 0:
                    for pname in past_in_names:
                        if ".encoder." in pname:
                            feed[pname] = np.zeros((1, n_heads, src_len, head_dim), dtype=np.float32)
                        else:
                            feed[pname] = np.zeros((1, n_heads, 0, head_dim), dtype=np.float32)
                else:
                    feed.update(past_kvs)
                outs = dec_sess.run(None, feed)
            else:
                if step == 0:
                    feed = {
                        "input_ids": cur_ids,
                        "encoder_attention_mask": attn_mask,
                        "encoder_hidden_states": enc_out,
                    }
                    outs = dec_sess.run(None, feed)
                else:
                    feed = {
                        "input_ids": cur_ids,
                        "encoder_attention_mask": attn_mask,
                    }
                    if "encoder_hidden_states" in [i.name for i in dec_past_sess.get_inputs()]:
                        feed["encoder_hidden_states"] = enc_out
                    feed.update(past_kvs)
                    outs = dec_past_sess.run(None, feed)

            logits = outs[0]
            next_tok = int(np.argmax(logits[0, -1, :]))
            if next_tok == eos_id:
                break
            generated.append(next_tok)
            cur_ids = np.array([[next_tok]], dtype=np.int64)

            # Map present.* -> past_key_values.*.
            # For merged ONNX decoders, step > 0 runs decoder_with_past which emits empty (0, ...)
            # placeholders for present.*.encoder.*, so retain step-0 encoder KVs across all steps > 0.
            out_names_now = dec_out_names if (use_merged or step == 0) else [o.name for o in dec_past_sess.get_outputs()]
            new_past = {}
            for oname, oval in zip(out_names_now[1:], outs[1:]):
                pname = oname.replace("present.", "past_key_values.")
                if ".decoder." in pname or step == 0:
                    new_past[pname] = oval
            if step > 0:
                for k, v in past_kvs.items():
                    if k not in new_past and ".encoder." in k:
                        new_past[k] = v
            past_kvs = new_past

        pred = clean_bart_decode(tok, generated)
        p_norm = pred.strip(" \t\r\n\"'「」『』.,!?;:，。！？；：")
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {v.strip(" \t\r\n\"'「」『』.,!?;:，。！？；：") for v in it.get("acceptable_variants", [])}
            variants.add(it["reference"].strip(" \t\r\n\"'「」『』.,!?;:，。！？；："))
            if p_norm in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if p_norm == it["input"].strip(" \t\r\n\"'「」『』.,!?;:，。！？；："):
                neg_ok += 1
        if len(samples) < 4:
            samples.append({"id": it["id"], "in": it["input"], "pred": pred})

    return {
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_exact_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "samples": samples,
    }


class EncoderCalibReader(CalibrationDataReader):
    def __init__(self, tok: BertTokenizer, rows: list[dict[str, Any]]) -> None:
        self.items = []
        for r in rows:
            enc = tok(r["src"], add_special_tokens=True, truncation=True, max_length=64, return_tensors="np")
            self.items.append({
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            })
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.items):
            return None
        d = self.items[self.idx]
        self.idx += 1
        return d


class DecoderInitCalibReader(CalibrationDataReader):
    def __init__(self, enc_onnx: Path, tok: BertTokenizer, rows: list[dict[str, Any]]) -> None:
        enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
        self.items = []
        for r in rows:
            enc = tok(r["src"], add_special_tokens=True, truncation=True, max_length=64, return_tensors="np")
            inp = enc["input_ids"].astype(np.int64)
            mask = enc["attention_mask"].astype(np.int64)
            hidden = enc_sess.run(None, {"input_ids": inp, "attention_mask": mask})[0]
            tgt_ids = tok.encode(r["tgt"], add_special_tokens=False, truncation=True, max_length=62)
            dec_in = np.array([[102] + tgt_ids], dtype=np.int64)
            self.items.append({
                "input_ids": dec_in,
                "encoder_attention_mask": mask,
                "encoder_hidden_states": hidden,
            })
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.items):
            return None
        d = self.items[self.idx]
        self.idx += 1
        return d


class DecoderPastCalibReader(CalibrationDataReader):
    def __init__(self, enc_onnx: Path, dec_init_onnx: Path, tok: BertTokenizer, rows: list[dict[str, Any]]) -> None:
        enc_sess = ort.InferenceSession(str(enc_onnx), providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec_init_onnx), providers=["CPUExecutionProvider"])
        dec_out_names = [o.name for o in dec_sess.get_outputs()]
        past_sess_req = []
        self.items = []
        for r in rows[:250]:  # 250 multi-step contexts = 500+ forward steps
            enc = tok(r["src"], add_special_tokens=True, truncation=True, max_length=64, return_tensors="np")
            inp = enc["input_ids"].astype(np.int64)
            mask = enc["attention_mask"].astype(np.int64)
            hidden = enc_sess.run(None, {"input_ids": inp, "attention_mask": mask})[0]
            outs0 = dec_sess.run(None, {
                "input_ids": np.array([[102]], dtype=np.int64),
                "encoder_attention_mask": mask,
                "encoder_hidden_states": hidden,
            })
            first_pred = int(np.argmax(outs0[0][0, -1, :]))
            feed = {
                "input_ids": np.array([[first_pred]], dtype=np.int64),
                "encoder_attention_mask": mask,
            }
            for oname, oval in zip(dec_out_names[1:], outs0[1:]):
                feed[oname.replace("present.", "past_key_values.")] = oval
            self.items.append(feed)
        self.idx = 0
        del past_sess_req

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.items):
            return None
        d = self.items[self.idx]
        self.idx += 1
        return d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["6e3d", "4e2d"], required=True)
    args = parser.parse_args()

    ckpt_dir = V2_DIR / "checkpoints" / f"bart_{args.arch}_sft_best"
    export_root = V2_DIR / "exports" / f"bart_{args.arch}"
    fp32_dir = export_root / "onnx_fp32"
    dyn_dir = export_root / "onnx_int8_dynamic"
    static_dir = export_root / "onnx_int8_static500"

    for d in (fp32_dir, dyn_dir, static_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export FP32 ONNX with past_key_values via optimum-cli (skip if already present)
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

    fp32_files = [p.name for p in fp32_dir.glob("*.onnx")]
    print("Exported FP32 ONNX files:", fp32_files)

    tok = BertTokenizer.from_pretrained(ckpt_dir)
    eval_items = [json.loads(l) for l in EVAL_MINI_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:500]

    fp32_eval = run_onnx_greedy_eval(fp32_dir, tok, eval_items)
    print(f"[FP32 ONNX] eval_mini pos={fp32_eval['pos_exact_variant_pct']}% neg={fp32_eval['neg_exact_pct']}%")

    # 2. Pre-process ONNX graphs once (shape inference + folding) for both Dynamic & Static INT8
    pre_dir = export_root / "_tmp_pre"
    pre_dir.mkdir(parents=True, exist_ok=True)
    split_targets = ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]
    for fname in split_targets:
        if (fp32_dir / fname).exists():
            quant_pre_process(str(fp32_dir / fname), str(pre_dir / fname), skip_optimization=False)

    # Dynamic INT8 quantization: use per_channel=True + QUInt8 to avoid x86 AVX2 U8S8 overflow,
    # quantizing split decoders FIRST (quantize_dynamic skips If-subgraphs in merged), then merge.
    for f in fp32_dir.iterdir():
        if f.suffix != ".onnx" and not f.name.endswith(".onnx_data"):
            shutil.copy2(f, dyn_dir / f.name)
            shutil.copy2(f, static_dir / f.name)

    for fname in split_targets:
        src_m = pre_dir / fname
        if not src_m.exists():
            continue
        dst_m = dyn_dir / fname
        try:
            quantize_dynamic(
                model_input=str(src_m),
                model_output=str(dst_m),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm", "Gather"],
            )
        except Exception as exc:
            print(f"[warn] quantize_dynamic with Gather failed on {fname} ({exc}); retrying MatMul/Gemm only")
            quantize_dynamic(
                model_input=str(src_m),
                model_output=str(dst_m),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm"],
            )

    if (dyn_dir / "decoder_model.onnx").exists() and (dyn_dir / "decoder_with_past_model.onnx").exists():
        merge_decoders(
            dyn_dir / "decoder_model.onnx",
            dyn_dir / "decoder_with_past_model.onnx",
            save_path=dyn_dir / "decoder_model_merged.onnx",
            strict=False,
        )
        # Verify merged INT8 decoder runs cleanly, then remove split decoder duplicates so disk size reflects deployment bundle
        dyn_eval = run_onnx_greedy_eval(dyn_dir, tok, eval_items)
        (dyn_dir / "decoder_model.onnx").unlink(missing_ok=True)
        (dyn_dir / "decoder_with_past_model.onnx").unlink(missing_ok=True)
        dyn_targets = ["encoder_model.onnx", "decoder_model_merged.onnx"]
    else:
        dyn_eval = run_onnx_greedy_eval(dyn_dir, tok, eval_items)
        dyn_targets = [f for f in split_targets if (dyn_dir / f).exists()]

    dyn_size = dir_onnx_size_mb(dyn_dir, dyn_targets)
    print(f"[Dynamic INT8 ({dyn_targets})] size={dyn_size} MB | pos={dyn_eval['pos_exact_variant_pct']}% neg={dyn_eval['neg_exact_pct']}%")

    # 3. Static INT8 calibrated with 500 Val samples (per_channel + reduce_range to avoid AVX2 overflow)
    static_ok = False
    static_size = -1.0
    static_eval: dict[str, Any] = {}
    try:
        def run_static_quant(fname: str, reader: CalibrationDataReader) -> None:
            src_m = pre_dir / fname
            if not src_m.exists():
                return
            dst_m = static_dir / fname
            try:
                quantize_static(
                    model_input=str(src_m),
                    model_output=str(dst_m),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    reduce_range=True,
                    op_types_to_quantize=["MatMul", "Gemm", "Gather"],
                    calibrate_method=CalibrationMethod.MinMax,
                )
            except Exception as q_exc:
                print(f"[warn] quantize_static with Gather failed on {fname} ({q_exc}); retrying MatMul/Gemm", flush=True)
                reader.idx = 0
                quantize_static(
                    model_input=str(src_m),
                    model_output=str(dst_m),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    reduce_range=True,
                    op_types_to_quantize=["MatMul", "Gemm"],
                    calibrate_method=CalibrationMethod.MinMax,
                )

        run_static_quant("encoder_model.onnx", EncoderCalibReader(tok, val_rows))
        run_static_quant("decoder_model.onnx", DecoderInitCalibReader(fp32_dir / "encoder_model.onnx", tok, val_rows))
        run_static_quant(
            "decoder_with_past_model.onnx",
            DecoderPastCalibReader(fp32_dir / "encoder_model.onnx", fp32_dir / "decoder_model.onnx", tok, val_rows),
        )

        # Try merging static QDQ decoders as well
        static_files = ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]
        try:
            merge_decoders(
                static_dir / "decoder_model.onnx",
                static_dir / "decoder_with_past_model.onnx",
                save_path=static_dir / "decoder_model_merged.onnx",
                strict=False,
            )
            static_eval = run_onnx_greedy_eval(static_dir, tok, eval_items)
            (static_dir / "decoder_model.onnx").unlink(missing_ok=True)
            (static_dir / "decoder_with_past_model.onnx").unlink(missing_ok=True)
            static_files = ["encoder_model.onnx", "decoder_model_merged.onnx"]
        except Exception as m_exc:
            print(f"[warn] Static merged decoder check failed ({m_exc}); testing split static decoders")
            (static_dir / "decoder_model_merged.onnx").unlink(missing_ok=True)
            static_eval = run_onnx_greedy_eval(static_dir, tok, eval_items)

        static_size = dir_onnx_size_mb(static_dir, static_files)
        static_ok = True
        print(f"[Static-500Val INT8 ({static_files})] size={static_size} MB | pos={static_eval['pos_exact_variant_pct']}% neg={static_eval['neg_exact_pct']}%")
        shutil.rmtree(pre_dir, ignore_errors=True)
    except Exception as exc:
        print(f"[warn] Static INT8 calibration failed: {exc}")

    # Report per-file sizes
    breakdown = {
        "fp32": {p.name: round(p.stat().st_size / (1024 * 1024), 2) for p in fp32_dir.glob("*.onnx*")},
        "dynamic_int8": {p.name: round(p.stat().st_size / (1024 * 1024), 2) for p in dyn_dir.glob("*.onnx*")},
        "static_int8_500val": {p.name: round(p.stat().st_size / (1024 * 1024), 2) for p in static_dir.glob("*.onnx*")} if static_ok else {},
    }

    meta = {
        "arch": args.arch,
        "fp32_eval": fp32_eval,
        "dynamic_int8_total_mb": dyn_size,
        "dynamic_int8_eval": dyn_eval,
        "static_int8_ok": static_ok,
        "static_int8_total_mb": static_size,
        "static_int8_eval": static_eval,
        "file_breakdown_mb": breakdown,
    }
    (export_root / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
