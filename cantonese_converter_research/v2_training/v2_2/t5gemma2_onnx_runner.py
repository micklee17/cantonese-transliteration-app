#!/usr/bin/env python3
"""Lightweight ONNX Runtime inference runner for pruned text-only T5Gemma-2.

Uses ONLY `tokenizers.Tokenizer`, `numpy`, and `onnxruntime` (zero PyTorch or
transformers dependency at runtime) with 18-layer GQA (`kv_heads=1, head_dim=256`)
precomputed encoder cross-KV (`cross_k_0..17`, `cross_v_0..17`), sliding-step self-KV
cache (`past_self_k_0..17`, `past_self_v_0..17`), and `no_repeat_ngram_size=3`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from v2_2_utils import apply_no_repeat_ngram_mask


class T5Gemma2OnnxRunner:
    def __init__(
        self,
        onnx_dir: Path,
        tok_dir: Path,
        threads: int = 4,
        no_repeat_ngram_size: int = 3,
        num_layers: int = 18,
        head_dim: int = 256,
    ) -> None:
        self.tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        self.bos_id = self.tok.token_to_id("<bos>")
        self.eos_id = self.tok.token_to_id("<eos>")
        assert self.bos_id is not None and self.eos_id is not None
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.num_layers = num_layers
        self.head_dim = head_dim

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(str(onnx_dir / "encoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(onnx_dir / "decoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

        self.enc_out_names = [o.name for o in self.enc_sess.get_outputs()]
        self.dec_out_names = [o.name for o in self.dec_sess.get_outputs()]

    def infer(self, src: str) -> tuple[str, float, float]:
        enc = self.tok.encode(src, add_special_tokens=True)
        ids = enc.ids[:64]
        mask = enc.attention_mask[:64]
        input_ids = np.array([ids], dtype=np.int64)
        attn_mask = np.array([mask], dtype=np.int64)
        max_new = min(60, max(16, int(len(src) * 1.8) + 8))

        t0 = time.perf_counter()
        enc_outs = self.enc_sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})
        cross_kvs: dict[str, np.ndarray] = dict(zip(self.enc_out_names, enc_outs))

        past_self_kvs: dict[str, np.ndarray] = {}
        empty_kv = np.zeros((1, 1, 0, self.head_dim), dtype=np.float32)
        for i in range(self.num_layers):
            past_self_kvs[f"past_self_k_{i}"] = empty_kv
            past_self_kvs[f"past_self_v_{i}"] = empty_kv

        cur_ids = np.array([[self.bos_id]], dtype=np.int64)
        full_seq: list[int] = [self.bos_id]
        generated: list[int] = []
        ttft_ms: float | None = None

        for step in range(max_new):
            feed: dict[str, Any] = {
                "input_ids": cur_ids,
                "position_ids": np.array([[step]], dtype=np.int64),
                "encoder_attention_mask": attn_mask,
                **cross_kvs,
                **past_self_kvs,
            }
            outs = self.dec_sess.run(None, feed)
            step_logits = outs[0][0, -1, :].copy()
            apply_no_repeat_ngram_mask(step_logits, full_seq, self.no_repeat_ngram_size)
            next_tok = int(np.argmax(step_logits))
            if step == 0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if next_tok == self.eos_id:
                break
            generated.append(next_tok)
            full_seq.append(next_tok)
            cur_ids = np.array([[next_tok]], dtype=np.int64)

            for oname, oval in zip(self.dec_out_names[1:], outs[1:]):
                if oname.startswith("present_self_k_"):
                    past_self_kvs[oname.replace("present_self_k_", "past_self_k_")] = oval
                elif oname.startswith("present_self_v_"):
                    past_self_kvs[oname.replace("present_self_v_", "past_self_v_")] = oval

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms
        pred = self.tok.decode(generated, skip_special_tokens=True).strip()
        return pred, ttft_ms, total_ms
