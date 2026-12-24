#!/usr/bin/env python3
"""Stage 2b / Track 2 (V2.2): Custom KV-Cache ONNX Export & INT8 / INT4 Quantization
for vocab-pruned text-only `T5Gemma-2-270m-270m` (`18,048` vocab).

Exports a clean 2-file architecture with zero redundant 100M decoder body duplication:
  1. `encoder_model.onnx`: runs 18-layer bidirectional text encoder + precomputes all
     18 layers of decoder `cross_k_i`, `cross_v_i` (`[B, 1, S_enc, 256]`) ONCE per query.
  2. `decoder_model.onnx`: single unified autoregressive step accepting both empty
     `[B, 1, 0, 256]` self-KV at step=0 and cached `[B, 1, P, 256]` self-KV at step>0,
     outputting logits `[B, 1, 18048]` and updated `present_self_{k,v}_0..17`.

Quantizes and compares:
  - `onnx_int8_dynamic`: `quant_pre_process` + `per_channel=True` `QUInt8` (`MatMul/Gemm/Gather`)
  - `onnx_int4_rtn`: `MatMulNBitsQuantizer` (4-bit `block_size=32`, symmetric, `accuracy_level=4`)
                     + `QUInt8` dynamic `Gather` quantization

Usage:
  PYTHONPATH=/home/mick/ai/t5gemma2_site:/mnt/d/cantonese_transliteration_app/cantonese_converter_research/v2_training:/mnt/d/cantonese_transliteration_app/cantonese_converter_research/v2_training/v2_2 \
    HF_HOME=/home/mick/ai/caches/huggingface /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/06_export_t5gemma2_onnx.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration
from transformers.models.t5gemma2.modeling_t5gemma2 import apply_rotary_pos_emb

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
RESEARCH_DIR = V2_DIR.parent
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_2_DIR))

from evaluate_ab_comparison import bench_summary, load_jsonl, norm_text
from export_bart_onnx_int8 import dir_onnx_size_mb
from g2p_validator import safe_s2t
from t5gemma2_onnx_runner import T5Gemma2OnnxRunner

_t5_train_spec = importlib.util.spec_from_file_location("t5train_mod", V2_2_DIR / "03_train_t5gemma2_textonly.py")
_t5_train_mod = importlib.util.module_from_spec(_t5_train_spec)
_t5_train_spec.loader.exec_module(_t5_train_mod)
strip_vision_and_count = _t5_train_mod.strip_vision_and_count


def compute_rope(inv_freq: torch.Tensor, attn_scale: float, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.to(torch.float32)
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * attn_scale).to(dtype), (emb.sin() * attn_scale).to(dtype)


class T5Gemma2OnnxEncoderWrapper(nn.Module):
    """Runs bidirectional 18-layer text encoder AND projects cross-K/V for all 18 decoder layers."""

    def __init__(self, model: T5Gemma2ForConditionalGeneration) -> None:
        super().__init__()
        enc = model.model.encoder.text_model
        dec = model.model.decoder
        cfg_enc = enc.config

        self.embed_tokens = enc.embed_tokens
        self.embed_scale = float(enc.embed_tokens.embed_scale.item())
        self.layers = enc.layers
        self.norm = enc.norm
        self.layer_types = list(cfg_enc.layer_types)
        self.sliding_window = int(cfg_enc.sliding_window)

        self.register_buffer("full_inv_freq", enc.rotary_emb.full_attention_inv_freq.detach().clone())
        self.register_buffer("sliding_inv_freq", enc.rotary_emb.sliding_attention_inv_freq.detach().clone())
        self.full_scale = float(enc.rotary_emb.full_attention_attention_scaling)
        self.sliding_scale = float(enc.rotary_emb.sliding_attention_attention_scaling)

        self.dec_layers = dec.layers
        self.num_dec_layers = len(dec.layers)
        self.num_kv_heads = int(cfg_enc.num_key_value_heads)
        self.head_dim = int(cfg_enc.head_dim)

    def forward(self, input_ids: torch.LongTensor, attention_mask: torch.LongTensor) -> tuple[torch.Tensor, ...]:
        bsz, seq_len = input_ids.shape
        hidden = F.embedding(input_ids, self.embed_tokens.weight) * self.embed_scale

        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        pad_mask = ((1.0 - attention_mask.to(torch.float32)) * (-1e4)).unsqueeze(1).unsqueeze(1)
        full_mask = pad_mask.expand(bsz, 1, seq_len, seq_len)
        dist = (pos.transpose(0, 1) - pos).abs()
        sw_band = torch.where(dist < self.sliding_window, 0.0, -1e4).to(torch.float32)
        sliding_mask = sw_band.unsqueeze(0).unsqueeze(0) + pad_mask

        rope = {
            "full_attention": compute_rope(self.full_inv_freq, self.full_scale, pos, hidden.dtype),
            "sliding_attention": compute_rope(self.sliding_inv_freq, self.sliding_scale, pos, hidden.dtype),
        }
        masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}

        for i, layer in enumerate(self.layers):
            lt = self.layer_types[i]
            attn = layer.self_attn
            residual = hidden
            h = layer.pre_self_attn_layernorm(hidden)

            q = attn.q_norm(attn.q_proj(h).view(bsz, seq_len, -1, self.head_dim).transpose(1, 2))
            k = attn.k_norm(attn.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
            v = attn.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = rope[lt]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            scores = torch.matmul(q, k.transpose(2, 3)) * float(attn.scaling) + masks[lt]
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, -1)
            hidden = residual + layer.post_self_attn_layernorm(attn.o_proj(out))

            residual = hidden
            h2 = layer.pre_feedforward_layernorm(hidden)
            hidden = residual + layer.post_feedforward_layernorm(layer.mlp(h2))

        enc_hidden = self.norm(hidden)

        # Precompute cross-attention K/V for all decoder layers ONCE per query
        cross_ks: list[torch.Tensor] = []
        cross_vs: list[torch.Tensor] = []
        for dlayer in self.dec_layers:
            dattn = dlayer.self_attn
            ck = dattn.k_norm(dattn.k_proj(enc_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2))
            cv = dattn.v_proj(enc_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cross_ks.append(ck)
            cross_vs.append(cv)

        return tuple(cross_ks + cross_vs)


class T5Gemma2OnnxDecoderWrapper(nn.Module):
    """Single-step autoregressive decoder accepting arbitrary past_len >= 0 and precomputed cross-KV."""

    def __init__(self, model: T5Gemma2ForConditionalGeneration) -> None:
        super().__init__()
        dec = model.model.decoder
        cfg_dec = dec.config

        self.embed_weight = nn.Parameter(dec.embed_tokens.weight.detach().clone())
        self.embed_scale = float(dec.embed_tokens.embed_scale.item())
        self.register_buffer("lm_head_weight_t", model.lm_head.out_proj.weight.detach().t().contiguous().clone())

        self.layers = dec.layers
        self.norm = dec.norm
        self.layer_types = list(cfg_dec.layer_types)
        self.num_layers = len(dec.layers)
        self.num_kv_heads = int(cfg_dec.num_key_value_heads)
        self.head_dim = int(cfg_dec.head_dim)

        self.register_buffer("full_inv_freq", dec.rotary_emb.full_attention_inv_freq.detach().clone())
        self.register_buffer("sliding_inv_freq", dec.rotary_emb.sliding_attention_inv_freq.detach().clone())
        self.full_scale = float(dec.rotary_emb.full_attention_attention_scaling)
        self.sliding_scale = float(dec.rotary_emb.sliding_attention_attention_scaling)

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        encoder_attention_mask: torch.LongTensor,
        *kv_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        n = self.num_layers
        past_self_ks = kv_tensors[0:n]
        past_self_vs = kv_tensors[n : 2 * n]
        cross_ks = kv_tensors[2 * n : 3 * n]
        cross_vs = kv_tensors[3 * n : 4 * n]

        bsz = input_ids.shape[0]
        hidden = F.embedding(input_ids, self.embed_weight) * self.embed_scale

        rope = {
            "full_attention": compute_rope(self.full_inv_freq, self.full_scale, position_ids, hidden.dtype),
            "sliding_attention": compute_rope(self.sliding_inv_freq, self.sliding_scale, position_ids, hidden.dtype),
        }
        cross_mask = ((1.0 - encoder_attention_mask.to(torch.float32)) * (-1e4)).unsqueeze(1).unsqueeze(1)

        present_ks: list[torch.Tensor] = []
        present_vs: list[torch.Tensor] = []

        for i, layer in enumerate(self.layers):
            lt = self.layer_types[i]
            attn = layer.self_attn
            residual = hidden
            h = layer.pre_self_attn_layernorm(hidden)

            q = attn.q_norm(attn.q_proj(h).view(bsz, 1, -1, self.head_dim).transpose(1, 2))
            k_cur = attn.k_norm(attn.k_proj(h).view(bsz, 1, self.num_kv_heads, self.head_dim).transpose(1, 2))
            v_cur = attn.v_proj(h).view(bsz, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = rope[lt]
            q, k_cur = apply_rotary_pos_emb(q, k_cur, cos, sin)

            k_self = torch.cat([past_self_ks[i], k_cur], dim=2)
            v_self = torch.cat([past_self_vs[i], v_cur], dim=2)
            present_ks.append(k_self)
            present_vs.append(v_self)

            k_all = torch.cat([k_self, cross_ks[i]], dim=2)
            v_all = torch.cat([v_self, cross_vs[i]], dim=2)
            # Single-token query sees all causal self positions (<512 sliding window) + valid encoder tokens
            self_mask = k_self[:, :, :, :1].transpose(2, 3) * 0.0
            merged_mask = torch.cat([self_mask, cross_mask], dim=-1)

            scores = torch.matmul(q, k_all.transpose(2, 3)) * float(attn.scaling) + merged_mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            out = torch.matmul(probs, v_all).transpose(1, 2).reshape(bsz, 1, -1)
            hidden = residual + layer.post_self_attn_layernorm(attn.o_proj(out))

            residual = hidden
            h2 = layer.pre_feedforward_layernorm(hidden)
            hidden = residual + layer.post_feedforward_layernorm(layer.mlp(h2))

        hidden = self.norm(hidden)
        logits = torch.matmul(hidden, self.lm_head_weight_t)
        return (logits, *present_ks, *present_vs)


def verify_pytorch_vs_wrapper(
    pt_model: T5Gemma2ForConditionalGeneration,
    tok: Any,
    enc_wrap: T5Gemma2OnnxEncoderWrapper,
    dec_wrap: T5Gemma2OnnxDecoderWrapper,
) -> float:
    """Checks exact logit parity between PyTorch T5Gemma2ForConditionalGeneration and our wrappers across steps 0..3."""
    test_sents = ["這個多少錢", "不要辣，幫我打包", "昨晚睡得不好，今天很累"]
    max_diff = 0.0
    bos_id = int(tok.bos_token_id)
    n_layers = enc_wrap.num_dec_layers

    with torch.no_grad():
        for sent in test_sents:
            enc = tok(sent, add_special_tokens=True, return_tensors="pt")
            pt_enc = pt_model.model.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            dec_seq = [bos_id]
            cross_kvs = enc_wrap(enc["input_ids"], enc["attention_mask"])
            past_ks = [torch.zeros((1, 1, 0, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)]
            past_vs = [torch.zeros((1, 1, 0, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)]

            for step in range(4):
                pt_out = pt_model(
                    encoder_outputs=pt_enc,
                    attention_mask=enc["attention_mask"],
                    decoder_input_ids=torch.tensor([dec_seq], dtype=torch.long),
                    use_cache=False,
                )
                pt_logits = pt_out.logits[0, -1, :]

                dec_outs = dec_wrap(
                    torch.tensor([[dec_seq[-1]]], dtype=torch.long),
                    torch.tensor([[step]], dtype=torch.long),
                    enc["attention_mask"],
                    *past_ks,
                    *past_vs,
                    *cross_kvs[:n_layers],
                    *cross_kvs[n_layers:],
                )
                w_logits = dec_outs[0][0, -1, :]
                past_ks = list(dec_outs[1 : 1 + n_layers])
                past_vs = list(dec_outs[1 + n_layers :])

                diff = float((pt_logits - w_logits).abs().max().item())
                max_diff = max(max_diff, diff)
                next_tok = int(torch.argmax(w_logits).item())
                dec_seq.append(next_tok)

    print(f"[Wrapper vs PyTorch Logit Parity] max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-3, f"Logit divergence too large: {max_diff}"
    return max_diff


def save_single_file_onnx(path: Path) -> None:
    """Re-packs external data (if any) back into a single standalone .onnx file (<2GB)."""
    data_file = Path(str(path) + ".data")
    onnx_data_file = Path(str(path) + "_data")
    has_ext = data_file.exists() or onnx_data_file.exists() or any(p.name.startswith(path.name) and p != path for p in path.parent.iterdir())
    if has_ext:
        m = onnx.load(str(path), load_external_data=True)
        for p in list(path.parent.iterdir()):
            if p != path and (p.name.startswith(path.name) or p.suffix in (".data", ".onnx_data")):
                p.unlink(missing_ok=True)
        onnx.save(m, str(path), save_as_external_data=False)


def eval_runner(onnx_dir: Path, tok_dir: Path, items_s2t: list[dict[str, Any]], ref_bare: list[str], threads: int = 4) -> dict[str, Any]:
    runner = T5Gemma2OnnxRunner(onnx_dir, tok_dir, threads=threads, no_repeat_ngram_size=3)
    pos_ok = pos_tot = neg_ok = neg_tot = parity_ok = 0
    recs = []
    samples = []
    for i, it in enumerate(items_s2t):
        pred, ttft, tot = runner.infer(it["input"])
        p_s2t = safe_s2t(pred)
        if p_s2t == ref_bare[i]:
            parity_ok += 1
        p_norm = norm_text(p_s2t)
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
            samples.append({"id": it["id"], "in": it["input"], "pred": p_s2t})
    # Dedicated warmup + timing pass
    queries = [it["input"] for it in items_s2t]
    for q in queries[:10]:
        runner.infer(q)
    recs = [runner.infer(q)[1:] for q in queries]
    return {
        "parity_vs_bf16_eval_mini": f"{parity_ok}/{len(items_s2t)}",
        "parity_vs_bf16_pct": round(100.0 * parity_ok / max(1, len(items_s2t)), 2),
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_exact_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "latency": bench_summary(recs),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fp32-export", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt_dir = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_pruned"
    export_root = V2_DIR / "exports" / "t5gemma2_270m_v2_2"
    fp32_dir = export_root / "onnx_fp32"
    int8_dir = export_root / "onnx_int8_dynamic"
    int4_dir = export_root / "onnx_int4_rtn"
    tmp_dir = export_root / "_tmp"

    for d in (fp32_dir, int8_dir, int4_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    eval_items_s2t = []
    for it in load_jsonl(EVAL_MINI_PATH):
        cit = dict(it)
        cit["input"] = safe_s2t(it["input"])
        eval_items_s2t.append(cit)
    bf16_ref = json.loads((V2_2_DIR / "t5gemma2_bf16_preds.json").read_text(encoding="utf-8"))
    ref_bare = bf16_ref["eval_mini"]["bare_preds"]

    max_diff = None
    if not (args.skip_fp32_export and (fp32_dir / "encoder_model.onnx").exists() and (fp32_dir / "decoder_model.onnx").exists()):
        print(f"Loading pruned FP32 T5Gemma-2 from {ckpt_dir}...", flush=True)
        pt_model = T5Gemma2ForConditionalGeneration.from_pretrained(ckpt_dir, dtype=torch.float32, attn_implementation="eager")
        strip_vision_and_count(pt_model)
        pt_model = pt_model.float()
        pt_model.eval()

        enc_wrap = T5Gemma2OnnxEncoderWrapper(pt_model).float().eval()
        dec_wrap = T5Gemma2OnnxDecoderWrapper(pt_model).float().eval()
        max_diff = verify_pytorch_vs_wrapper(pt_model, tok, enc_wrap, dec_wrap)

        n_layers = enc_wrap.num_dec_layers
        enc_out_names = [f"cross_k_{i}" for i in range(n_layers)] + [f"cross_v_{i}" for i in range(n_layers)]
        enc_dyn = {
            "input_ids": {0: "batch", 1: "enc_seq"},
            "attention_mask": {0: "batch", 1: "enc_seq"},
            **{name: {0: "batch", 2: "enc_seq"} for name in enc_out_names},
        }
        dummy_ids = torch.tensor([[2, 100, 200, 300, 400]], dtype=torch.long)
        dummy_mask = torch.ones_like(dummy_ids)

        print("Exporting encoder_model.onnx (FP32)...", flush=True)
        torch.onnx.export(
            enc_wrap,
            (dummy_ids, dummy_mask),
            str(fp32_dir / "encoder_model.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=enc_out_names,
            dynamic_axes=enc_dyn,
            opset_version=18,
            dynamo=False,
        )
        save_single_file_onnx(fp32_dir / "encoder_model.onnx")

        dec_in_names = (
            ["input_ids", "position_ids", "encoder_attention_mask"]
            + [f"past_self_k_{i}" for i in range(n_layers)]
            + [f"past_self_v_{i}" for i in range(n_layers)]
            + [f"cross_k_{i}" for i in range(n_layers)]
            + [f"cross_v_{i}" for i in range(n_layers)]
        )
        dec_out_names = (
            ["logits"]
            + [f"present_self_k_{i}" for i in range(n_layers)]
            + [f"present_self_v_{i}" for i in range(n_layers)]
        )
        dec_dyn: dict[str, dict[int, str]] = {
            "input_ids": {0: "batch"},
            "position_ids": {0: "batch"},
            "encoder_attention_mask": {0: "batch", 1: "enc_seq"},
            "logits": {0: "batch"},
        }
        for i in range(n_layers):
            dec_dyn[f"past_self_k_{i}"] = {0: "batch", 2: "past_len"}
            dec_dyn[f"past_self_v_{i}"] = {0: "batch", 2: "past_len"}
            dec_dyn[f"cross_k_{i}"] = {0: "batch", 2: "enc_seq"}
            dec_dyn[f"cross_v_{i}"] = {0: "batch", 2: "enc_seq"}
            dec_dyn[f"present_self_k_{i}"] = {0: "batch", 2: "total_len"}
            dec_dyn[f"present_self_v_{i}"] = {0: "batch", 2: "total_len"}

        dummy_dec_in = (
            torch.tensor([[2]], dtype=torch.long),
            torch.tensor([[2]], dtype=torch.long),
            dummy_mask,
            *[torch.zeros((1, 1, 2, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)],
            *[torch.zeros((1, 1, 2, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)],
            *[torch.zeros((1, 1, 5, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)],
            *[torch.zeros((1, 1, 5, enc_wrap.head_dim), dtype=torch.float32) for _ in range(n_layers)],
        )
        print("Exporting decoder_model.onnx (FP32)...", flush=True)
        torch.onnx.export(
            dec_wrap,
            dummy_dec_in,
            str(fp32_dir / "decoder_model.onnx"),
            input_names=dec_in_names,
            output_names=dec_out_names,
            dynamic_axes=dec_dyn,
            opset_version=18,
            dynamo=False,
        )
        save_single_file_onnx(fp32_dir / "decoder_model.onnx")

        for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "config.json"):
            fp = ckpt_dir / fn
            if fp.exists():
                shutil.copy2(fp, fp32_dir / fn)

    # Evaluate FP32 ONNX baseline on eval_mini (CPU 4T)
    print("Evaluating FP32 ONNX on eval_mini (CPU 4T)...", flush=True)
    fp32_eval = eval_runner(fp32_dir, ckpt_dir, eval_items_s2t, ref_bare, threads=4)
    fp32_mb = dir_onnx_size_mb(fp32_dir, ["encoder_model.onnx", "decoder_model.onnx"])
    print(f"[FP32 ONNX] size={fp32_mb} MB | parity={fp32_eval['parity_vs_bf16_eval_mini']} | exact={fp32_eval['pos_exact_variant_pct']}%/{fp32_eval['neg_exact_pct']}% | P50={fp32_eval['latency']['total_p50_ms']} ms", flush=True)

    # Pre-process FP32 ONNX graphs
    pre_paths: dict[str, Path] = {}
    for fname in ("encoder_model.onnx", "decoder_model.onnx"):
        pre_p = tmp_dir / fname
        print(f"Pre-processing {fname}...", flush=True)
        quant_pre_process(str(fp32_dir / fname), str(pre_p), skip_optimization=False)
        pre_paths[fname] = pre_p

    # Variant 1: Dynamic INT8
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "config.json"):
        fp = ckpt_dir / fn
        if fp.exists():
            shutil.copy2(fp, int8_dir / fn)
            shutil.copy2(fp, int4_dir / fn)

    for fname, pre_p in pre_paths.items():
        print(f"Quantizing {fname} -> Dynamic INT8...", flush=True)
        quantize_dynamic(
            model_input=str(pre_p),
            model_output=str(int8_dir / fname),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        )
    int8_mb = dir_onnx_size_mb(int8_dir, ["encoder_model.onnx", "decoder_model.onnx"])
    int8_4t = eval_runner(int8_dir, ckpt_dir, eval_items_s2t, ref_bare, threads=4)
    int8_1t = eval_runner(int8_dir, ckpt_dir, eval_items_s2t, ref_bare, threads=1)
    print(f"[Dynamic INT8] size={int8_mb} MB | parity={int8_4t['parity_vs_bf16_eval_mini']} | exact={int8_4t['pos_exact_variant_pct']}%/{int8_4t['neg_exact_pct']}% | CPU4T P50={int8_4t['latency']['total_p50_ms']} ms | CPU1T P50={int8_1t['latency']['total_p50_ms']} ms", flush=True)

    # Variant 2: Weight-Only INT4 (MatMulNBits block_size=32, sym, acc=4) + INT8 Gather
    for fname, pre_p in pre_paths.items():
        print(f"Quantizing {fname} -> INT4 MatMulNBits + INT8 Gather...", flush=True)
        mid_p = tmp_dir / f"int4_{fname}"
        quantizer = MatMulNBitsQuantizer(
            str(pre_p),
            bits=4,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            op_types_to_quantize=("MatMul",),
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(mid_p))
        quantize_dynamic(
            model_input=str(mid_p),
            model_output=str(int4_dir / fname),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["Gather"],
        )
    int4_mb = dir_onnx_size_mb(int4_dir, ["encoder_model.onnx", "decoder_model.onnx"])
    int4_4t = eval_runner(int4_dir, ckpt_dir, eval_items_s2t, ref_bare, threads=4)
    int4_1t = eval_runner(int4_dir, ckpt_dir, eval_items_s2t, ref_bare, threads=1)
    print(f"[INT4 RTN + INT8 Gather] size={int4_mb} MB | parity={int4_4t['parity_vs_bf16_eval_mini']} | exact={int4_4t['pos_exact_variant_pct']}%/{int4_4t['neg_exact_pct']}% | CPU4T P50={int4_4t['latency']['total_p50_ms']} ms | CPU1T P50={int4_1t['latency']['total_p50_ms']} ms", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        "arch": "t5gemma2_270m_textonly_18k_v2_2",
        "wrapper_max_logit_diff": max_diff,
        "fp32_mb": fp32_mb,
        "fp32_eval_4t": fp32_eval,
        "dynamic_int8_mb": int8_mb,
        "dynamic_int8_eval_4t": int8_4t,
        "dynamic_int8_lat_1t": int8_1t["latency"],
        "int4_rtn_mb": int4_mb,
        "int4_rtn_eval_4t": int4_4t,
        "int4_rtn_lat_1t": int4_1t["latency"],
        "file_breakdown_mb": {
            "fp32": {p.name: round(p.stat().st_size / 1024**2, 2) for p in fp32_dir.glob("*.onnx*")},
            "dynamic_int8": {p.name: round(p.stat().st_size / 1024**2, 2) for p in int8_dir.glob("*.onnx*")},
            "int4_rtn": {p.name: round(p.stat().st_size / 1024**2, 2) for p in int4_dir.glob("*.onnx*")},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (export_root / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== T5Gemma-2 ONNX Export & Quantization Complete in {meta['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
