#!/usr/bin/env python3
"""Stage 3: Unified Quantized A/B Evaluation & Report Generator.

Compares:
- Candidate A: Gemma-3-270M-it Full-SFT -> GGUF Q4_K_M (plus unquantized BF16 delta on eval_mini)
- Candidate B: Pruned BART-base-chinese (16k vocab, 4E+2D / 6E+3D) -> KV-Cache INT8 ONNX (< 85MB)

Evaluates on:
1. cantonese_converter_research/eval_mini.jsonl (50 pos + 15 neg = 65)
2. v2_training/data/test.jsonl (800 pos + 200 neg = 1,000)

Checks all 5 mandatory acceptance gates:
1. Positive acceptable Cantonese rewrite accuracy >= 92% (qwen3.8-max judge + exact/variant + chrF2)
2. Negative exact preservation rate >= 98%
3. Simplified Chinese leakage rate == 0%
4. assets/data/trie.txt unpronounceable Hanzi rate == 0%
5. Local inference latency (TTFT & total latency on CPU 4-thread & GPU), model file sizes,
   and 18+ complex word-order inversion long sentence case studies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from openai import AsyncOpenAI
from transformers import AutoTokenizer, BartForConditionalGeneration, BertTokenizer, Gemma3ForCausalLM

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from g2p_validator import G2PValidator, detect_simplified_chars

DATA_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
LLAMA_BIN_DIR = Path("/home/mick/ai/src/llama.cpp-b8407/llama-b8407-ubuntu-24.04-rocm-7.2.1-gfx110X-gfx115X-gfx120X-x64")

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
JUDGE_MODELS = ["qwen3.8-max", "deepseek-v4-pro"]
JUDGE_MODEL = JUDGE_MODELS[0]
PUNCT_STRIP = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；：、·"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", s).strip(PUNCT_STRIP)


def clean_bart_decode(tok: BertTokenizer, ids: list[int]) -> str:
    txt = tok.decode(ids, skip_special_tokens=True)
    parts = txt.split()
    out = ""
    for p in parts:
        if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " " + p
        else:
            out += p
    return out.strip()


def chrf2_sentence(pred: str, ref: str, n_max: int = 4, beta: float = 2.0) -> float:
    p = re.sub(r"\s+", "", pred)
    r = re.sub(r"\s+", "", ref)
    if not p or not r:
        return 0.0
    if p == r:
        return 100.0
    precisions = []
    recalls = []
    for n in range(1, n_max + 1):
        p_ng = Counter(p[i : i + n] for i in range(max(0, len(p) - n + 1)))
        r_ng = Counter(r[i : i + n] for i in range(max(0, len(r) - n + 1)))
        p_tot = sum(p_ng.values())
        r_tot = sum(r_ng.values())
        if p_tot == 0 or r_tot == 0:
            continue
        overlap = sum(min(p_ng[k], r_ng[k]) for k in p_ng)
        precisions.append(overlap / p_tot)
        recalls.append(overlap / r_tot)
    if not precisions:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0
    b2 = beta ** 2
    return 100.0 * (1 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


# ---------------------------------------------------------------------------
# Candidate A: Gemma-3-270M (BF16 unquantized check + llama-server GGUF Q4_K_M)
# ---------------------------------------------------------------------------

def start_llama_server(gguf_path: Path, port: int, ngl: int, threads: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["HSA_ENABLE_DXG_DETECTION"] = "1"
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(LLAMA_BIN_DIR / "llama-server"),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "512",
        "-ngl", str(ngl),
        "-t", str(threads),
        "--parallel", "1",
        "--log-disable",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 45.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    raise RuntimeError(f"llama-server failed to become healthy on port {port}")


def llama_complete(port: int, src: str, stream: bool = False) -> tuple[str, float, float]:
    prompt = f"<start_of_turn>user\n粵：{src}<end_of_turn>\n<start_of_turn>model\n"
    n_predict = min(64, max(16, int(len(src) * 1.8) + 8))
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "stop": ["<end_of_turn>", "<eos>"],
        "cache_prompt": False,
        "stream": stream,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        if not stream:
            obj = json.loads(resp.read().decode("utf-8"))
            total_ms = (time.perf_counter() - t0) * 1000.0
            timings = obj.get("timings", {})
            ttft = float(timings.get("prompt_ms", total_ms))
            out = str(obj.get("content", "")).split("<end_of_turn>")[0].strip()
            return out, ttft, total_ms
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            c = chunk.get("content", "")
            if c and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if c:
                chunks.append(c)
            if chunk.get("stop"):
                break
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    out = "".join(chunks).split("<end_of_turn>")[0].strip()
    return out, ttft_ms, total_ms


@torch.no_grad()
def eval_gemma_bf16_eval_mini(ckpt_dir: Path, eval_items: list[dict[str, Any]]) -> list[str]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = Gemma3ForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16, attn_implementation="eager").to(device)
    model.eval()
    bos_tok = tok.bos_token or "<bos>"
    eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = [i for i in {tok.eos_token_id, eot_id} if i is not None]
    preds = []
    for it in eval_items:
        prompt = f"{bos_tok}<start_of_turn>user\n粵：{it['input']}<end_of_turn>\n<start_of_turn>model\n"
        enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        max_new = min(64, max(16, int(len(it["input"]) * 1.8) + 8))
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        out = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        preds.append(out)
    del model
    torch.cuda.empty_cache()
    return preds


# ---------------------------------------------------------------------------
# Candidate B: Pruned BART (FP32 check + KV-cache ONNX INT8 CPU session)
# ---------------------------------------------------------------------------

class BartOnnxRunner:
    def __init__(self, onnx_dir: Path, tok_dir: Path, threads: int = 4) -> None:
        self.tok = BertTokenizer.from_pretrained(tok_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(str(onnx_dir / "encoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        merged = onnx_dir / "decoder_model_merged.onnx"
        self.use_merged = merged.exists()
        if self.use_merged:
            self.dec_sess = ort.InferenceSession(str(merged), sess_options=opts, providers=["CPUExecutionProvider"])
            self.dec_past_sess = None
        else:
            self.dec_sess = ort.InferenceSession(str(onnx_dir / "decoder_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
            self.dec_past_sess = ort.InferenceSession(str(onnx_dir / "decoder_with_past_model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

        self.dec_in_names = [i.name for i in self.dec_sess.get_inputs()]
        self.dec_out_names = [o.name for o in self.dec_sess.get_outputs()]
        self.past_in_names = [n for n in self.dec_in_names if n.startswith("past_key_values.")]
        self.n_heads = 12
        self.head_dim = 64
        if self.past_in_names:
            s_in = [i for i in self.dec_sess.get_inputs() if i.name == self.past_in_names[0]][0]
            if len(s_in.shape) == 4 and isinstance(s_in.shape[1], int):
                self.n_heads = s_in.shape[1]
            if len(s_in.shape) == 4 and isinstance(s_in.shape[3], int):
                self.head_dim = s_in.shape[3]

    def infer(self, src: str) -> tuple[str, float, float]:
        enc_tok = self.tok(src, add_special_tokens=True, truncation=True, max_length=64, return_tensors="np")
        input_ids = enc_tok["input_ids"].astype(np.int64)
        attn_mask = enc_tok["attention_mask"].astype(np.int64)
        src_len = input_ids.shape[1]
        max_new = min(60, max(16, int(len(src) * 1.8) + 8))

        t0 = time.perf_counter()
        enc_out = self.enc_sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
        cur_ids = np.array([[102]], dtype=np.int64)
        generated: list[int] = []
        past_kvs: dict[str, np.ndarray] = {}
        ttft_ms = None

        for step in range(max_new):
            if self.use_merged:
                feed: dict[str, Any] = {"input_ids": cur_ids, "encoder_attention_mask": attn_mask}
                if "encoder_hidden_states" in self.dec_in_names:
                    feed["encoder_hidden_states"] = enc_out
                if "use_cache_branch" in self.dec_in_names:
                    feed["use_cache_branch"] = np.array([step > 0], dtype=bool)
                if step == 0:
                    for pname in self.past_in_names:
                        if ".encoder." in pname:
                            feed[pname] = np.zeros((1, self.n_heads, src_len, self.head_dim), dtype=np.float32)
                        else:
                            feed[pname] = np.zeros((1, self.n_heads, 0, self.head_dim), dtype=np.float32)
                else:
                    feed.update(past_kvs)
                outs = self.dec_sess.run(None, feed)
                out_names_now = self.dec_out_names
            else:
                if step == 0:
                    feed = {"input_ids": cur_ids, "encoder_attention_mask": attn_mask, "encoder_hidden_states": enc_out}
                    outs = self.dec_sess.run(None, feed)
                    out_names_now = self.dec_out_names
                else:
                    feed = {"input_ids": cur_ids, "encoder_attention_mask": attn_mask}
                    if "encoder_hidden_states" in [i.name for i in self.dec_past_sess.get_inputs()]:
                        feed["encoder_hidden_states"] = enc_out
                    feed.update(past_kvs)
                    outs = self.dec_past_sess.run(None, feed)
                    out_names_now = [o.name for o in self.dec_past_sess.get_outputs()]

            next_tok = int(np.argmax(outs[0][0, -1, :]))
            if step == 0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if next_tok == 102:
                break
            generated.append(next_tok)
            cur_ids = np.array([[next_tok]], dtype=np.int64)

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

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms
        return clean_bart_decode(self.tok, generated), ttft_ms, total_ms


@torch.no_grad()
def eval_bart_fp32_eval_mini(ckpt_dir: Path, eval_items: list[dict[str, Any]]) -> list[str]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizer.from_pretrained(ckpt_dir)
    model = BartForConditionalGeneration.from_pretrained(ckpt_dir).to(device)
    model.eval()
    preds = []
    for it in eval_items:
        enc = tok(
            it["input"],
            add_special_tokens=True,
            truncation=True,
            max_length=64,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(device)
        max_new = min(60, max(16, int(len(it["input"]) * 1.8) + 8))
        gen = model.generate(**enc, max_new_tokens=max_new, num_beams=1, do_sample=False, no_repeat_ngram_size=0)
        preds.append(clean_bart_decode(tok, gen[0].tolist()))
    del model
    torch.cuda.empty_cache()
    return preds


# ---------------------------------------------------------------------------
# qwen3.8-max LLM-as-Judge for Positive Rewrite Acceptability
# ---------------------------------------------------------------------------

EVAL_JUDGE_SYS = """你是香港粵語母語語言學家，負責評審「書面語/普通話 → 香港粵語口語」模型輸出品質。
請對每個樣本的預測輸出 (pred) 判斷是否屬於「可接受的地道香港粵語口語改寫」：
判斷標準（acceptable=true 必須同時滿足）：
1. 完整保留原句 (src) 的核心語義，無遺漏關鍵訊息、無亂編或回答問題式聊天廢話。
2. 符合地道香港粵語口語表達（用詞自然貼近 reference 或合理等價說法，如 嘅/咗/喺/唔/冇/畀/嚟/邊度/幾多 等），可容許合理的語氣詞變化（如 呀/啦/喎/㗎 增減）。
3. 不可殘留簡體字，不可出現明顯未轉換的普通話/書面語代詞或助詞（如「的、了、沒有、什麼、這個多少錢」）。

只輸出合法 JSON Array：[{"idx": int, "acceptable": bool, "naturalness": int, "note": str}]。"""


async def judge_predictions(
    client: AsyncOpenAI,
    items: list[dict[str, Any]],
    preds: list[str],
    label: str,
    sem: asyncio.Semaphore | None = None,
) -> list[dict[str, Any]]:
    sem = sem or asyncio.Semaphore(8)
    batches = []
    for i in range(0, len(items), 20):
        batches.append((i, items[i : i + 20], preds[i : i + 20]))

    async def run_b(start_i: int, sub_items: list[dict[str, Any]], sub_preds: list[str]) -> list[tuple[int, dict[str, Any]]]:
        lines = []
        for j, (it, p) in enumerate(zip(sub_items, sub_preds)):
            src = it.get("input") or it.get("src")
            ref = it.get("reference") or it.get("tgt")
            lines.append(f"{j}. src=「{src}」 | ref=「{ref}」 | pred=「{p}」")
        u_prompt = "請評審以下模型預測：\n" + "\n".join(lines)
        m_idx = 0
        for attempt in range(6):
            cur_model = JUDGE_MODELS[min(m_idx, len(JUDGE_MODELS) - 1)]
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=cur_model,
                        messages=[{"role": "system", "content": EVAL_JUDGE_SYS}, {"role": "user", "content": u_prompt}],
                        temperature=0.0,
                        max_tokens=2000,
                        extra_body={"enable_thinking": False},
                    )
                    txt = (resp.choices[0].message.content or "").strip()
                    a, b = txt.find("["), txt.rfind("]")
                    if a == -1 or b <= a:
                        raise ValueError(f"Missing JSON array in judge output: {txt[:120]}")
                    arr = json.loads(txt[a : b + 1])
                    by_j = {int(x["idx"]): x for x in arr if isinstance(x, dict) and "idx" in x}
                    res = []
                    for j in range(len(sub_items)):
                        v = by_j.get(j, {})
                        res.append((start_i + j, {
                            "acceptable": bool(v.get("acceptable", False)),
                            "naturalness": int(v.get("naturalness", 3)),
                            "note": str(v.get("note", "")),
                        }))
                    return res
                except Exception as exc:
                    if getattr(exc, "status_code", None) == 403 or "free quota" in str(exc).lower():
                        m_idx = min(m_idx + 1, len(JUDGE_MODELS) - 1)
                        continue
                    if attempt == 5:
                        raise RuntimeError(f"Judge failed for {label} batch {start_i}: {exc}") from exc
                    await asyncio.sleep(1.5 * (attempt + 1))
        return []

    nested = await asyncio.gather(*(run_b(si, bi, bp) for si, bi, bp in batches))
    flat = sorted((pair for sub in nested for pair in sub), key=lambda x: x[0])
    return [x[1] for x in flat]


def compute_metrics(
    items: list[dict[str, Any]],
    preds: list[str],
    validator: G2PValidator,
    judge_verdicts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pos_indices = [i for i, it in enumerate(items) if it["should_rewrite"]]
    neg_indices = [i for i, it in enumerate(items) if not it["should_rewrite"]]

    pos_exact = 0
    pos_chrf = []
    pos_judge_ok = 0
    pos_nat = []

    j_map = {}
    if judge_verdicts is not None:
        assert len(judge_verdicts) == len(pos_indices)
        j_map = {idx: judge_verdicts[k] for k, idx in enumerate(pos_indices)}

    for idx in pos_indices:
        it = items[idx]
        p = preds[idx]
        ref = it.get("reference") or it.get("tgt")
        variants = {norm_text(v) for v in it.get("acceptable_variants", [])}
        variants.add(norm_text(ref))
        if norm_text(p) in variants:
            pos_exact += 1
        pos_chrf.append(chrf2_sentence(p, ref))
        if idx in j_map:
            if j_map[idx]["acceptable"]:
                pos_judge_ok += 1
            pos_nat.append(j_map[idx]["naturalness"])

    neg_exact = 0
    neg_by_cat: dict[str, list[bool]] = {}
    for idx in neg_indices:
        it = items[idx]
        inp = it.get("input") or it.get("src")
        ok = norm_text(preds[idx]) == norm_text(inp)
        if ok:
            neg_exact += 1
        neg_by_cat.setdefault(it.get("category", "negative"), []).append(ok)

    simp_leaks = []
    g2p_failures = []
    for idx, (it, p) in enumerate(zip(items, preds)):
        sc = detect_simplified_chars(p)
        if sc:
            simp_leaks.append({"id": it["id"], "pred": p, "chars": sc})
        ok_g2p, miss, unm = validator.check_text(p)
        if not ok_g2p:
            g2p_failures.append({"id": it["id"], "pred": p, "missing": miss, "unmapped": unm})

    return {
        "n_total": len(items),
        "n_pos": len(pos_indices),
        "n_neg": len(neg_indices),
        "pos_exact_variant_pct": round(100.0 * pos_exact / max(1, len(pos_indices)), 2),
        "pos_chrf2": round(statistics.mean(pos_chrf), 2) if pos_chrf else 0.0,
        "pos_judge_acceptable_pct": round(100.0 * pos_judge_ok / max(1, len(pos_indices)), 2) if j_map else None,
        "pos_judge_mean_nat": round(statistics.mean(pos_nat), 3) if pos_nat else None,
        "neg_preservation_pct": round(100.0 * neg_exact / max(1, len(neg_indices)), 2),
        "neg_breakdown_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in neg_by_cat.items()},
        "simplified_leak_count": len(simp_leaks),
        "simplified_leak_pct": round(100.0 * len(simp_leaks) / max(1, len(items)), 2),
        "simplified_leak_examples": simp_leaks[:10],
        "g2p_fail_count": len(g2p_failures),
        "g2p_fail_pct": round(100.0 * len(g2p_failures) / max(1, len(items)), 2),
        "g2p_fail_examples": g2p_failures[:10],
    }


def bench_summary(records: list[tuple[float, float]]) -> dict[str, float]:
    ttfts = sorted(x[0] for x in records)
    totals = sorted(x[1] for x in records)
    p95_idx = min(len(ttfts) - 1, int(0.95 * len(ttfts)))
    return {
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_p95_ms": round(ttfts[p95_idx], 2),
        "total_p50_ms": round(statistics.median(totals), 2),
        "total_mean_ms": round(statistics.mean(totals), 2),
        "total_p95_ms": round(totals[p95_idx], 2),
    }


async def async_main(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY missing!")

    validator = G2PValidator()
    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_set = load_jsonl(DATA_DIR / "test.jsonl")

    gemma_ckpt = V2_DIR / "checkpoints" / "gemma3_270m_sft_best"
    gemma_gguf = V2_DIR / "exports" / "gemma3_270m" / "gemma3_270m_sft_q4_k_m.gguf"
    bart_ckpt = V2_DIR / "checkpoints" / f"bart_{args.bart_arch}_sft_best"
    bart_onnx_dir = V2_DIR / "exports" / f"bart_{args.bart_arch}" / args.bart_quant_dir

    print(f"Candidate A GGUF: {gemma_gguf} ({gemma_gguf.stat().st_size / 1024**2:.2f} MB)")
    bart_onnx_bytes = sum(p.stat().st_size for p in bart_onnx_dir.glob("*.onnx*"))
    print(f"Candidate B ONNX: {bart_onnx_dir} ({bart_onnx_bytes / 1024**2:.2f} MB)")

    # 1. Unquantized baseline sanity check on eval_mini
    print("\n[1/5] Unquantized BF16/FP32 check on eval_mini...")
    gemma_bf16_em = eval_gemma_bf16_eval_mini(gemma_ckpt, eval_mini)
    bart_fp32_em = eval_bart_fp32_eval_mini(bart_ckpt, eval_mini)

    # 2. Quantized Candidate A (Gemma Q4_K_M) on eval_mini + test_set via GPU llama-server
    print("\n[2/5] Running Candidate A (Gemma-3-270M Q4_K_M) on eval_mini (65) + test (1,000)...")
    proc_gpu = start_llama_server(gemma_gguf, port=18081, ngl=99, threads=8)
    try:
        gemma_em_preds = [llama_complete(18081, it["input"])[0] for it in eval_mini]
        gemma_test_preds = [llama_complete(18081, it["src"])[0] for it in test_set]
        # Latency benchmark (GPU)
        bench_queries = [it["input"] for it in eval_mini[:50]]
        for q in bench_queries[:10]:
            llama_complete(18081, q, stream=True)
        gemma_gpu_lat = [llama_complete(18081, q, stream=True)[1:] for q in bench_queries]
    finally:
        proc_gpu.terminate()
        proc_gpu.wait(timeout=10)

    # Latency benchmark (CPU 4-thread to simulate mobile CPU)
    print("[2b/5] Benchmarking Candidate A CPU 4-thread streaming latency...")
    proc_cpu = start_llama_server(gemma_gguf, port=18082, ngl=0, threads=4)
    try:
        for q in bench_queries[:10]:
            llama_complete(18082, q, stream=True)
        gemma_cpu4_lat = [llama_complete(18082, q, stream=True)[1:] for q in bench_queries]
    finally:
        proc_cpu.terminate()
        proc_cpu.wait(timeout=10)

    # 3. Quantized Candidate B (BART Pruned INT8 ONNX) on eval_mini + test_set
    print("\n[3/5] Running Candidate B (BART Pruned INT8 ONNX) on eval_mini (65) + test (1,000)...")
    bart_runner_4t = BartOnnxRunner(bart_onnx_dir, bart_ckpt, threads=4)
    bart_em_preds = [bart_runner_4t.infer(it["input"])[0] for it in eval_mini]
    bart_test_preds = [bart_runner_4t.infer(it["src"])[0] for it in test_set]

    for q in bench_queries[:10]:
        bart_runner_4t.infer(q)
    bart_cpu4_lat = [bart_runner_4t.infer(q)[1:] for q in bench_queries]

    bart_runner_1t = BartOnnxRunner(bart_onnx_dir, bart_ckpt, threads=1)
    for q in bench_queries[:10]:
        bart_runner_1t.infer(q)
    bart_cpu1_lat = [bart_runner_1t.infer(q)[1:] for q in bench_queries]

    # 4. qwen3.8-max LLM-as-Judge on all positive predictions
    print("\n[4/5] Running qwen3.8-max LLM-as-Judge on eval_mini (50 pos) + test (800 pos)...")
    client = AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)

    em_pos_items = [it for it in eval_mini if it["should_rewrite"]]
    em_pos_idx = [i for i, it in enumerate(eval_mini) if it["should_rewrite"]]
    test_pos_items = [it for it in test_set if it["should_rewrite"]]
    test_pos_idx = [i for i, it in enumerate(test_set) if it["should_rewrite"]]

    sem = asyncio.Semaphore(8)
    gemma_em_j, bart_em_j, gemma_test_j, bart_test_j = await asyncio.gather(
        judge_predictions(client, em_pos_items, [gemma_em_preds[i] for i in em_pos_idx], "gemma_em", sem=sem),
        judge_predictions(client, em_pos_items, [bart_em_preds[i] for i in em_pos_idx], "bart_em", sem=sem),
        judge_predictions(client, test_pos_items, [gemma_test_preds[i] for i in test_pos_idx], "gemma_test", sem=sem),
        judge_predictions(client, test_pos_items, [bart_test_preds[i] for i in test_pos_idx], "bart_test", sem=sem),
    )

    # Also judge unquantized eval_mini baselines for clean comparison
    gemma_bf16_j, bart_fp32_j = await asyncio.gather(
        judge_predictions(client, em_pos_items, [gemma_bf16_em[i] for i in em_pos_idx], "gemma_bf16_em", sem=sem),
        judge_predictions(client, em_pos_items, [bart_fp32_em[i] for i in em_pos_idx], "bart_fp32_em", sem=sem),
    )

    # 5. Aggregate Metrics & Case Studies
    print("\n[5/5] Aggregating metrics & building complex inversion case studies...")
    metrics = {
        "gemma_q4km": {
            "disk_mb": round(gemma_gguf.stat().st_size / 1024**2, 2),
            "eval_mini": compute_metrics(eval_mini, gemma_em_preds, validator, gemma_em_j),
            "test_1000": compute_metrics(test_set, gemma_test_preds, validator, gemma_test_j),
            "eval_mini_bf16_ref": compute_metrics(eval_mini, gemma_bf16_em, validator, gemma_bf16_j),
            "latency_gpu": bench_summary(gemma_gpu_lat),
            "latency_cpu_4t": bench_summary(gemma_cpu4_lat),
        },
        f"bart_{args.bart_arch}_int8": {
            "disk_mb": round(bart_onnx_bytes / 1024**2, 2),
            "eval_mini": compute_metrics(eval_mini, bart_em_preds, validator, bart_em_j),
            "test_1000": compute_metrics(test_set, bart_test_preds, validator, bart_test_j),
            "eval_mini_fp32_ref": compute_metrics(eval_mini, bart_fp32_em, validator, bart_fp32_j),
            "latency_cpu_4t": bench_summary(bart_cpu4_lat),
            "latency_cpu_1t": bench_summary(bart_cpu1_lat),
        },
    }

    # Build 18 complex word-order inversion long sentence case studies
    inv_cases = []
    # Pick tagged inversions from test_set (length >= 15) + tricky eval_mini long sentences
    test_pos_j_map_g = {test_pos_idx[k]: gemma_test_j[k] for k in range(len(test_pos_idx))}
    test_pos_j_map_b = {test_pos_idx[k]: bart_test_j[k] for k in range(len(test_pos_idx))}
    for i, it in enumerate(test_set):
        if it.get("is_inversion") and it["should_rewrite"] and len(it["src"]) >= 15:
            inv_cases.append({
                "id": it["id"],
                "category": it["category"],
                "src": it["src"],
                "ref": it["tgt"],
                "gemma_pred": gemma_test_preds[i],
                "gemma_ok": test_pos_j_map_g[i]["acceptable"],
                "bart_pred": bart_test_preds[i],
                "bart_ok": test_pos_j_map_b[i]["acceptable"],
            })
            if len(inv_cases) >= 18:
                break

    # Collect error diagnostics for report
    em_pos_j_map_g = {em_pos_idx[k]: gemma_em_j[k] for k in range(len(em_pos_idx))}
    em_pos_j_map_b = {em_pos_idx[k]: bart_em_j[k] for k in range(len(em_pos_idx))}
    eval_mini_details = []
    for i, it in enumerate(eval_mini):
        eval_mini_details.append({
            "id": it["id"],
            "should_rewrite": it["should_rewrite"],
            "input": it["input"],
            "reference": it["reference"],
            "gemma_q4km": gemma_em_preds[i],
            "gemma_ok": em_pos_j_map_g[i]["acceptable"] if it["should_rewrite"] else (norm_text(gemma_em_preds[i]) == norm_text(it["input"])),
            "bart_int8": bart_em_preds[i],
            "bart_ok": em_pos_j_map_b[i]["acceptable"] if it["should_rewrite"] else (norm_text(bart_em_preds[i]) == norm_text(it["input"])),
        })

    full_out = {
        "bart_arch": args.bart_arch,
        "bart_quant_dir": args.bart_quant_dir,
        "metrics": metrics,
        "inversion_case_studies": inv_cases,
        "eval_mini_details": eval_mini_details,
    }
    (V2_DIR / "ab_eval_results.json").write_text(json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write comprehensive ab_comparison_report.md
    ga = metrics["gemma_q4km"]
    gb = metrics[f"bart_{args.bart_arch}_int8"]
    g_em, g_ts = ga["eval_mini"], ga["test_1000"]
    b_em, b_ts = gb["eval_mini"], gb["test_1000"]

    def gate_icon(val: float | None, thresh: float, op: str = ">=") -> str:
        if val is None:
            return "N/A"
        ok = (val >= thresh) if op == ">=" else (val <= thresh)
        return f"{'✅' if ok else '❌'} {val}%"

    # Determine recommendation strictly from measured gates
    g_pass_all = (
        (g_em["pos_judge_acceptable_pct"] or 0) >= 92.0
        and (g_ts["pos_judge_acceptable_pct"] or 0) >= 92.0
        and g_em["neg_preservation_pct"] >= 98.0
        and g_ts["neg_preservation_pct"] >= 98.0
        and g_em["simplified_leak_pct"] == 0.0
        and g_ts["simplified_leak_pct"] == 0.0
        and g_em["g2p_fail_pct"] == 0.0
        and g_ts["g2p_fail_pct"] == 0.0
    )
    b_pass_all = (
        (b_em["pos_judge_acceptable_pct"] or 0) >= 92.0
        and (b_ts["pos_judge_acceptable_pct"] or 0) >= 92.0
        and b_em["neg_preservation_pct"] >= 98.0
        and b_ts["neg_preservation_pct"] >= 98.0
        and b_em["simplified_leak_pct"] == 0.0
        and b_ts["simplified_leak_pct"] == 0.0
        and b_em["g2p_fail_pct"] == 0.0
        and b_ts["g2p_fail_pct"] == 0.0
        and gb["disk_mb"] < 85.0
    )

    lines = [
        "# V2 端側粵語口語轉換模型 A/B 基準驗收與選型決策報告",
        "",
        f"> **評測對象**：候選 A `google/gemma-3-270m-it`（Full-SFT → GGUF `Q4_K_M`, **{ga['disk_mb']} MB**） vs 候選 B `fnlp/bart-base-chinese`（16k 裁詞表 + `{args.bart_arch.upper()}` → KV-Cache ONNX INT8, **{gb['disk_mb']} MB**）",
        "",
        "---",
        "",
        "## 1. 上線驗收門檻總覽（Acceptance Gate Scorecard）",
        "",
        "| 驗收指標 | 上線門檻 | 候選 A (`Gemma-3-270M Q4_K_M`)<br>`eval_mini` (65) / `Test` (1,000) | 候選 B (`BART-" + args.bart_arch.upper() + " INT8`)<br>`eval_mini` (65) / `Test` (1,000) |",
        "| :--- | :--- | :--- | :--- |",
        f"| **1. 正樣本可接受地道粵語改寫率** *(qwen3.8-max 裁判)* | **≥ 92.0%** | {gate_icon(g_em['pos_judge_acceptable_pct'], 92.0)} / {gate_icon(g_ts['pos_judge_acceptable_pct'], 92.0)} | {gate_icon(b_em['pos_judge_acceptable_pct'], 92.0)} / {gate_icon(b_ts['pos_judge_acceptable_pct'], 92.0)} |",
        f"| ↳ 嚴格參考/變體完全匹配率 *(chrF2)* | 參考指標 | {g_em['pos_exact_variant_pct']}% ({g_em['pos_chrf2']}) / {g_ts['pos_exact_variant_pct']}% ({g_ts['pos_chrf2']}) | {b_em['pos_exact_variant_pct']}% ({b_em['pos_chrf2']}) / {b_ts['pos_exact_variant_pct']}% ({b_ts['pos_chrf2']}) |",
        f"| **2. 負樣本原樣保留率** *(菜名/地名/純粵語)* | **≥ 98.0%** | {gate_icon(g_em['neg_preservation_pct'], 98.0)} / {gate_icon(g_ts['neg_preservation_pct'], 98.0)} | {gate_icon(b_em['neg_preservation_pct'], 98.0)} / {gate_icon(b_ts['neg_preservation_pct'], 98.0)} |",
        f"| **3. 簡體字漏出率** | **0.0%** | {gate_icon(g_em['simplified_leak_pct'], 0.0, '<=')} / {gate_icon(g_ts['simplified_leak_pct'], 0.0, '<=')} | {gate_icon(b_em['simplified_leak_pct'], 0.0, '<=')} / {gate_icon(b_ts['simplified_leak_pct'], 0.0, '<=')} |",
        f"| **4. `trie.txt` 無法發音字元率** | **0.0%** | {gate_icon(g_em['g2p_fail_pct'], 0.0, '<=')} / {gate_icon(g_ts['g2p_fail_pct'], 0.0, '<=')} | {gate_icon(b_em['g2p_fail_pct'], 0.0, '<=')} / {gate_icon(b_ts['g2p_fail_pct'], 0.0, '<=')} |",
        f"| **5. 最終量化檔案體積** | B: **< 85 MB** | **{ga['disk_mb']} MB** | **{'✅' if gb['disk_mb'] < 85 else '❌'} {gb['disk_mb']} MB** |",
        f"| **6. CPU (4 執行緒) TTFT P50 / 總延遲 P50** | 參考實機效能 | **{ga['latency_cpu_4t']['ttft_p50_ms']} ms / {ga['latency_cpu_4t']['total_p50_ms']} ms** | **{gb['latency_cpu_4t']['ttft_p50_ms']} ms / {gb['latency_cpu_4t']['total_p50_ms']} ms** |",
        "",
        "---",
        "",
        "## 2. 量化前後精度損失與延遲實測明細",
        "",
        "### 2.1 量化對比（Unquantized BF16/FP32 vs Quantized 在 `eval_mini.jsonl`）",
        "",
        f"- **Gemma-3-270M BF16** → pos={ga['eval_mini_bf16_ref']['pos_judge_acceptable_pct']}% / neg={ga['eval_mini_bf16_ref']['neg_preservation_pct']}% ｜ **`Q4_K_M`** → pos={g_em['pos_judge_acceptable_pct']}% / neg={g_em['neg_preservation_pct']}%",
        f"- **BART-{args.bart_arch.upper()} FP32** → pos={gb['eval_mini_fp32_ref']['pos_judge_acceptable_pct']}% / neg={gb['eval_mini_fp32_ref']['neg_preservation_pct']}% ｜ **INT8 ONNX** → pos={b_em['pos_judge_acceptable_pct']}% / neg={b_em['neg_preservation_pct']}%",
        "",
        "### 2.2 本機推論延遲實測（10 次熱身 + 50 條 `eval_mini` 句子）",
        "",
        "| 引擎與硬體配置 | TTFT P50 (ms) | TTFT Mean (ms) | TTFT P95 (ms) | 總延遲 P50 (ms) | 總延遲 Mean (ms) | 總延遲 P95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| 候選 A (`llama-server` CPU 4-thread) | {ga['latency_cpu_4t']['ttft_p50_ms']} | {ga['latency_cpu_4t']['ttft_mean_ms']} | {ga['latency_cpu_4t']['ttft_p95_ms']} | {ga['latency_cpu_4t']['total_p50_ms']} | {ga['latency_cpu_4t']['total_mean_ms']} | {ga['latency_cpu_4t']['total_p95_ms']} |",
        f"| 候選 A (`llama-server` RX 9060 XT GPU) | {ga['latency_gpu']['ttft_p50_ms']} | {ga['latency_gpu']['ttft_mean_ms']} | {ga['latency_gpu']['ttft_p95_ms']} | {ga['latency_gpu']['total_p50_ms']} | {ga['latency_gpu']['total_mean_ms']} | {ga['latency_gpu']['total_p95_ms']} |",
        f"| 候選 B (`ONNX Runtime` CPU 4-thread) | {gb['latency_cpu_4t']['ttft_p50_ms']} | {gb['latency_cpu_4t']['ttft_mean_ms']} | {gb['latency_cpu_4t']['ttft_p95_ms']} | {gb['latency_cpu_4t']['total_p50_ms']} | {gb['latency_cpu_4t']['total_mean_ms']} | {gb['latency_cpu_4t']['total_p95_ms']} |",
        f"| 候選 B (`ONNX Runtime` CPU 1-thread) | {gb['latency_cpu_1t']['ttft_p50_ms']} | {gb['latency_cpu_1t']['ttft_mean_ms']} | {gb['latency_cpu_1t']['ttft_p95_ms']} | {gb['latency_cpu_1t']['total_p50_ms']} | {gb['latency_cpu_1t']['total_mean_ms']} | {gb['latency_cpu_1t']['total_p95_ms']} |",
        "",
        "---",
        "",
        "## 3. 複雜語序倒裝長句雙模型案例對比（15–25 字 Test 樣本）",
        "",
        "| ID | 輸入書面語 | 參考粵語 | Gemma-3-270M (`Q4_K_M`) | BART-" + args.bart_arch.upper() + " (INT8) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in inv_cases:
        gi = "✅" if c["gemma_ok"] else "❌"
        bi = "✅" if c["bart_ok"] else "❌"
        lines.append(f"| `{c['id']}` | {c['src']} | {c['ref']} | {gi} {c['gemma_pred']} | {bi} {c['bart_pred']} |")

    # Append failures on eval_mini if any
    g_em_fails = [d for d in eval_mini_details if not d["gemma_ok"]]
    b_em_fails = [d for d in eval_mini_details if not d["bart_ok"]]
    lines += ["", "## 4. `eval_mini.jsonl` 失誤明細分析", ""]
    lines.append(f"- **Gemma-3-270M `Q4_K_M` 失誤題數**：{len(g_em_fails)}/65")
    for d in g_em_fails[:12]:
        lines.append(f"  - `{d['id']}`: `{d['input']}` → `{d['gemma_q4km']}`（期望：`{d['reference']}`）")
    lines.append(f"- **BART-{args.bart_arch.upper()} INT8 失誤題數**：{len(b_em_fails)}/65")
    for d in b_em_fails[:12]:
        lines.append(f"  - `{d['id']}`: `{d['input']}` → `{d['bart_int8']}`（期望：`{d['reference']}`）")

    lines += [
        "",
        "---",
        "",
        "## 5. V2 最終選型決策結論",
        "",
        f"- **候選 A 全項達標狀態**：`{'ALL GATES PASSED' if g_pass_all else 'SEE GATES ABOVE'}`",
        f"- **候選 B 全項達標狀態**：`{'ALL GATES PASSED' if b_pass_all else 'SEE GATES ABOVE'}`",
        "",
    ]

    if b_pass_all and g_pass_all:
        lines.append(
            f"**推薦決策**：兩款模型皆通過全部上線驗收門檻！"
            f"由於 App 端側對體積與延遲極為敏感，**Track B (`fnlp/bart-base-chinese` {args.bart_arch.upper()} 16k 裁詞表 INT8 ONNX)** "
            f"僅重 **{gb['disk_mb']} MB**（< 85 MB，可隨 App Bundle 內建或超輕量下載），且 CPU 4-thread 總延遲僅 **{gb['latency_cpu_4t']['total_p50_ms']} ms**"
            f"（對比 Gemma-3-270M 的 **{ga['disk_mb']} MB** / **{ga['latency_cpu_4t']['total_p50_ms']} ms**），**建議作為 V2 首選端側 L2 引擎**；"
            f"而 Gemma-3-270M `Q4_K_M` 可保留為桌面/高階旗艦機可選高品質套件。"
        )
    elif g_pass_all and not b_pass_all:
        lines.append(
            f"**推薦決策**：**Track A (`Gemma-3-270M Q4_K_M`, {ga['disk_mb']} MB)** 通過全部嚴格驗收門檻；"
            f"Track B 在體積或長句泛化上有指標未達門檻，故 V2 首發建議採用 **Gemma-3-270M `Q4_K_M`** 搭配 L0/L1 Hybrid 快取架構。"
        )
    elif b_pass_all and not g_pass_all:
        lines.append(
            f"**推薦決策**：**Track B (`BART-{args.bart_arch.upper()} INT8 ONNX`, {gb['disk_mb']} MB)** 通過全部嚴格驗收門檻，"
            f"體積與延遲亦大幅領先，明確選用 **Track B** 作為 V2 正式版 L2 模型。"
        )
    else:
        lines.append("**結論**：請依上方門檻表格排查未達標項目後進行針對性微調迭代。")

    (V2_DIR / "ab_comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n=== EVALUATION COMPLETE ===")
    print(f"Report saved to {V2_DIR / 'ab_comparison_report.md'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bart-arch", choices=["6e3d", "4e2d"], required=True)
    parser.add_argument("--bart-quant-dir", default="onnx_int8_dynamic")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
