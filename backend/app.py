#!/usr/bin/env python3
"""Optional FastAPI backend for Cantonese rewrite (T5Gemma-2 INT4 ONNX) + OCR (RapidOCR).

Designed for Hugging Face Spaces (Docker), Modal, or Google Cloud Run.
Auto-downloads `micklee17/t5gemma-2-270m-hk-cantonese` ONNX weights from HF Hub.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL_REPO = os.environ.get("MODEL_REPO", "micklee17/t5gemma-2-270m-hk-cantonese")
ORT_THREADS = int(os.environ.get("ORT_THREADS", "2"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "https://micklee17.github.io,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]

app = FastAPI(title="Cantonese Transliteration API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _apply_no_repeat_ngram(logits: np.ndarray, seq: list[int], n: int = 3) -> None:
    if n <= 1 or len(seq) < n - 1:
        return
    prefix = seq[-(n - 1) :]
    for i in range(len(seq) - n + 1):
        if seq[i : i + n - 1] == prefix:
            logits[seq[i + n - 1]] = -1e9


class OnnxCantoneseRewriter:
    def __init__(self, repo_id: str, threads: int = 2) -> None:
        enc_path = hf_hub_download(repo_id=repo_id, filename="onnx/encoder_model_quantized.onnx")
        dec_path = hf_hub_download(repo_id=repo_id, filename="onnx/decoder_model_quantized.onnx")
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")

        self.tok = Tokenizer.from_file(tok_path)
        self.bos_id = self.tok.token_to_id("<bos>") or 2
        self.eos_id = self.tok.token_to_id("<eos>") or 1
        self.num_layers = 18
        self.head_dim = 256

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(enc_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(dec_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.enc_out_names = [o.name for o in self.enc_sess.get_outputs()]
        self.dec_out_names = [o.name for o in self.dec_sess.get_outputs()]

    def rewrite(self, text: str) -> str:
        enc = self.tok.encode(text, add_special_tokens=True)
        ids = enc.ids[:64]
        mask = enc.attention_mask[:64]
        input_ids = np.array([ids], dtype=np.int64)
        attn_mask = np.array([mask], dtype=np.int64)
        max_new = min(64, max(8, int(len(text) * 1.5) + 6))

        enc_outs = self.enc_sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})
        cross_kvs = dict(zip(self.enc_out_names, enc_outs))
        empty_kv = np.zeros((1, 1, 0, self.head_dim), dtype=np.float32)
        past_self_kvs = {
            **{f"past_self_k_{i}": empty_kv for i in range(self.num_layers)},
            **{f"past_self_v_{i}": empty_kv for i in range(self.num_layers)},
        }

        cur_ids = np.array([[self.bos_id]], dtype=np.int64)
        full_seq = [self.bos_id]
        generated: list[int] = []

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
            _apply_no_repeat_ngram(step_logits, full_seq, 3)
            next_tok = int(np.argmax(step_logits))
            if next_tok == self.eos_id:
                break
            generated.append(next_tok)
            full_seq.append(next_tok)
            cur_ids = np.array([[next_tok]], dtype=np.int64)
            for name, val in zip(self.dec_out_names[1:], outs[1:]):
                if name.startswith("present_self_k_"):
                    past_self_kvs[name.replace("present_self_k_", "past_self_k_")] = val
                elif name.startswith("present_self_v_"):
                    past_self_kvs[name.replace("present_self_v_", "past_self_v_")] = val

        return self.tok.decode(generated, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_rewriter() -> OnnxCantoneseRewriter:
    return OnnxCantoneseRewriter(MODEL_REPO, threads=ORT_THREADS)


@lru_cache(maxsize=1)
def get_ocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


class RewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "model_repo": MODEL_REPO}


@app.post("/api/rewrite")
def api_rewrite(req: RewriteRequest) -> dict[str, str]:
    cleaned = req.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="empty text")
    output = get_rewriter().rewrite(cleaned)
    return {"input": cleaned, "output": output}


@app.post("/api/ocr")
async def api_ocr(file: UploadFile = File(...)) -> dict[str, Any]:
    import cv2

    raw = await file.read()
    if not raw or len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="invalid image size")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="invalid image")

    h, w = img.shape[:2]
    result, _ = get_ocr()(img)
    lines: list[dict[str, Any]] = []
    for item in result or []:
        pts, text, score = item
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = float(min(xs)), float(min(ys))
        x1, y1 = float(max(xs)), float(max(ys))
        lines.append(
            {
                "text": str(text),
                "score": float(score),
                "box": {"x": x0, "y": y0, "width": max(1.0, x1 - x0), "height": max(1.0, y1 - y0)},
            }
        )
    return {"width": w, "height": h, "lines": lines}
