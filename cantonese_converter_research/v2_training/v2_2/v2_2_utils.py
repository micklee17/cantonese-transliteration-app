#!/usr/bin/env python3
"""Shared V2.2 Anti-Hallucination Utilities:
1. `BartOnnxRunnerV22`: KV-cache ONNX runner supporting `bart-base` (12 heads) and
   `bart-large` (16 heads) with step-0 encoder KV retention AND `no_repeat_ngram_size=3`.
2. `check_polarity_flip`: Deterministic Polarity / Antonym Guard catching open/close,
   temporal, up/down, left/right, buy/sell, and negation flips.
3. `l1_deterministic_fallback`: Safe fallback rewrite when L2 triggers polarity or length guards.
4. `HybridCantonesePipelineV22`: Mirrors Flutter `HybridCantonesePreprocessor` + L1 `safe_s2t`
   + L1 HK lexical post-guard + L2 length & polarity guards.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
from transformers import BertTokenizer

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
V2_1_DIR = V2_DIR / "v2_1"
RESEARCH_DIR = V2_DIR.parent

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))

from evaluate_ab_comparison import clean_bart_decode
from g2p_validator import canonicalize_hk_orthography, safe_s2t
import importlib

_v21_pipe_mod = importlib.import_module("06_hybrid_pipeline_and_eval_v2_1")
HybridCantonesePipeline = _v21_pipe_mod.HybridCantonesePipeline
L1_HK_LEXICAL_POSTGUARD = _v21_pipe_mod.L1_HK_LEXICAL_POSTGUARD
_TRAILING_PUNCT_RE = _v21_pipe_mod._TRAILING_PUNCT_RE

# Rules serialized into release metadata when GO
POLARITY_RULES_SPEC: dict[str, Any] = {
    "close_strict": ["關門", "關機", "關燈", "關閉", "關掉", "關上", "關窗", "關掣", "關冷氣", "關空調", "關暖氣", "關火", "關水", "關電視", "關電腦", "關起來"],
    "close_allow": ["關", "閂", "熄", "收工", "收舖", "收檔", "停"],
    "open_strict": ["開門", "開機", "開燈", "打開", "開啟", "開窗", "開冷氣", "開空調", "開暖氣", "開火", "開水", "開電視", "開電腦", "開掣", "著燈"],
    "open_allow": ["開", "打", "著"],
    "past_time": ["昨晚", "昨天", "昨日", "昨早", "昨午", "尋晚", "尋日", "琴晚", "琴日"],
    "past_bad_pred": ["朝晚", "聽日", "聽朝", "聽晚", "明天", "明日", "明早", "明晚", "明朝", "今朝", "今晚"],
    "future_time": ["明天", "明日", "明早", "明晚", "聽日", "聽朝", "聽晚"],
    "morning_time": ["早上", "早晨", "清早", "明早", "今早"],
    "night_time": ["夜晚", "晚上", "今晚", "尋晚", "昨晚"],
    "up_anchors": ["上車", "上樓", "上去", "上來", "上嚟", "上街"],
    "down_anchors": ["落車", "落樓", "落去", "落來", "落嚟", "下車", "下樓", "下去", "下來"],
    "buy_sell_neutral": ["買賣", "外賣", "燒賣", "賣點", "賣相", "賣力", "非賣"],
}


def apply_no_repeat_ngram_mask(logits: np.ndarray, seq: list[int], ngram_size: int) -> None:
    """In-place masks tokens in 1D `logits` that would create a repeated n-gram in `seq`."""
    if ngram_size <= 1 or len(seq) < ngram_size - 1:
        return
    prefix_len = ngram_size - 1
    tail = tuple(seq[-prefix_len:])
    banned: list[int] = []
    limit = len(seq) - ngram_size + 1
    for i in range(limit):
        if tuple(seq[i : i + prefix_len]) == tail:
            banned.append(seq[i + prefix_len])
    if banned:
        logits[banned] = -1e9


class BartOnnxRunnerV22:
    """CPU/ORT KV-cache BART runner with auto-detected head count and 3-gram repeat blocking."""

    def __init__(self, onnx_dir: Path, tok_dir: Path, threads: int = 4, no_repeat_ngram_size: int = 3) -> None:
        self.tok = BertTokenizer.from_pretrained(tok_dir)
        self.no_repeat_ngram_size = no_repeat_ngram_size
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
        self.n_heads = 16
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
        dec_start_id = int(self.tok.sep_token_id or 102)
        eos_id = dec_start_id

        cur_ids = np.array([[dec_start_id]], dtype=np.int64)
        full_seq = [dec_start_id]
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

            step_logits = outs[0][0, -1, :].copy()
            apply_no_repeat_ngram_mask(step_logits, full_seq, self.no_repeat_ngram_size)
            next_tok = int(np.argmax(step_logits))
            if step == 0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if next_tok == eos_id:
                break
            generated.append(next_tok)
            full_seq.append(next_tok)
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


def _mask_tokens(text: str, words: tuple[str, ...] | list[str]) -> str:
    out = text
    for w in words:
        out = out.replace(w, "")
    return out


def check_polarity_flip(src: str, pred: str) -> str | None:
    """Detects unacceptable polarity/antonym/directional/temporal flips in L2 output."""
    if not src or not pred:
        return None
    s_norm = safe_s2t(src)
    p_norm = safe_s2t(pred)

    # 1. Open / Close (ignoring neutral idioms like 關係/關鍵/關於/海關)
    close_s = POLARITY_RULES_SPEC["close_strict"]
    open_s = POLARITY_RULES_SPEC["open_strict"]
    if any(c in s_norm for c in close_s) and not any(o in s_norm for o in open_s):
        if any(o in p_norm for o in open_s) and not any(c in p_norm for c in POLARITY_RULES_SPEC["close_allow"]):
            return "open_close_flip(close->open)"
    if any(o in s_norm for o in open_s) and not any(c in s_norm for c in close_s):
        close_pred_strict = [c for c in close_s] + ["閂門", "閂燈", "閂窗", "閂掣", "閂機", "熄燈", "熄機"]
        if any(c in p_norm for c in close_pred_strict) and not any(o in p_norm for o in POLARITY_RULES_SPEC["open_allow"]):
            return "open_close_flip(open->close)"

    # 2. Temporal (Yesterday vs Tomorrow/Morning vs Night)
    past_s = POLARITY_RULES_SPEC["past_time"]
    fut_s = POLARITY_RULES_SPEC["future_time"]
    morn_s = POLARITY_RULES_SPEC["morning_time"]
    night_s = POLARITY_RULES_SPEC["night_time"]
    if any(t in s_norm for t in past_s) and not any(t in s_norm for t in ("明天", "明早", "明晚", "明日", "聽日", "聽朝", "今朝", "朝早")):
        if any(b in p_norm for b in POLARITY_RULES_SPEC["past_bad_pred"]) and not any(k in p_norm for k in ("昨", "尋", "琴")):
            return "temporal_flip(past->future_or_morning)"
    if any(t in s_norm for t in fut_s) and not any(k in s_norm for k in ("昨", "尋", "琴")):
        if any(t in p_norm for t in past_s) and not any(k in p_norm for k in ("明", "聽")):
            return "temporal_flip(future->past)"
    if any(t in s_norm for t in morn_s) and not any(k in s_norm for k in ("晚", "夜")):
        if any(t in p_norm for t in night_s) and not any(k in p_norm for k in ("早", "朝")):
            return "temporal_flip(morning->night)"

    # 3. Up / Down anchors
    up_a = POLARITY_RULES_SPEC["up_anchors"]
    dn_a = POLARITY_RULES_SPEC["down_anchors"]
    if any(u in s_norm for u in up_a) and not any(d in s_norm for d in dn_a):
        if any(d in p_norm for d in dn_a) and not any(u in p_norm for u in ("上", "搭", "坐")):
            return "direction_flip(up->down)"
    if any(d in s_norm for d in dn_a) and not any(u in s_norm for u in up_a):
        if any(u in p_norm for u in up_a) and not any(d in p_norm for d in ("落", "下", "出")):
            return "direction_flip(down->up)"

    # 4. Left / Right (mask 左右)
    s_lr = s_norm.replace("左右", "")
    p_lr = p_norm.replace("左右", "")
    if "左" in s_lr and "右" not in s_lr and "右" in p_lr and "左" not in p_lr:
        return "side_flip(left->right)"
    if "右" in s_lr and "左" not in s_lr and "左" in p_lr and "右" not in p_lr:
        return "side_flip(right->left)"

    # 5. Buy / Sell (mask 買賣/外賣/燒賣/賣點/賣相/賣力/非賣)
    bs_mask = POLARITY_RULES_SPEC["buy_sell_neutral"]
    s_bs = _mask_tokens(s_norm, bs_mask)
    p_bs = _mask_tokens(p_norm, bs_mask)
    if "買" in s_bs and "賣" not in s_bs and "賣" in p_bs and "買" not in p_bs:
        return "trade_flip(buy->sell)"
    if "賣" in s_bs and "買" not in s_bs and "買" in p_bs and "賣" not in p_bs:
        return "trade_flip(sell->buy)"

    # 6. Existence negation dropped (only clear declarative negation)
    q_markers = ("嗎", "呢", "？", "?", "有沒有", "還有沒有", "有冇", "是不是", "係咪", "會不會", "會唔會", "可不可以", "能不能", "好不好")
    neg_markers = ("冇", "唔", "未", "無", "非", "別", "沒", "休", "莫", "莫須", "咪", "切勿", "禁止", "不能")
    if ("沒有" in s_norm or "沒" in s_norm) and not any(q in s_norm for q in q_markers):
        if not any(n in p_norm for n in neg_markers) and "有" in p_norm:
            return "existence_flip(neg_dropped)"
    if any(a in s_norm for a in ("都有", "已有", "已經有")) and not any(n in s_norm for n in neg_markers) and not any(q in s_norm for q in q_markers):
        if "冇" in p_norm and "有" not in p_norm:
            return "existence_flip(pos_negated)"

    return None


def l1_deterministic_fallback(src_s2t: str) -> str:
    """Conservative HK Cantonese fallback preserving all polarity anchors intact."""
    out = canonicalize_hk_orthography(src_s2t, is_positive_target=True)
    for old, new in L1_HK_LEXICAL_POSTGUARD:
        if old in out:
            out = out.replace(old, new)
    return safe_s2t(out)


class HybridCantonesePipelineV22(HybridCantonesePipeline):
    """V2.2 Full Hybrid Pipeline adding `check_polarity_flip` and deterministic fallback."""

    def __init__(self, l2_infer_fn: Callable[[str], tuple[str, float, float]] | None = None, runner: Any = None) -> None:
        super().__init__(runner)
        self.l2_infer_fn = l2_infer_fn if l2_infer_fn is not None else (runner.infer if runner is not None else None)
        self.polarity_triggers: list[dict[str, str]] = []

    def run_single(self, raw_input: str) -> tuple[str, str, float, float]:
        t0 = time.perf_counter()
        normalized = self._normalize_base(raw_input)
        if not normalized:
            ms = (time.perf_counter() - t0) * 1000.0
            return "", "empty", ms, ms

        # L0-1: Whitelist
        if self.is_whitelisted(normalized):
            ms = (time.perf_counter() - t0) * 1000.0
            return safe_s2t(normalized), "whitelist", ms, ms

        # L0-2: Pure Cantonese
        if self.is_pure_cantonese(normalized):
            ms = (time.perf_counter() - t0) * 1000.0
            return safe_s2t(normalized), "pureCantonese", ms, ms

        # L1-1: Colloquial Cache
        exact_key = self._normalize_for_lookup(normalized)
        if exact_key in self.colloquial_cache:
            hit = safe_s2t(self.colloquial_cache[exact_key])
            ms = (time.perf_counter() - t0) * 1000.0
            return hit, "colloquialCache", ms, ms

        core, trailing = self._split_trailing_punct(normalized)
        if trailing and core:
            core_key = self._normalize_for_lookup(core)
            if core_key in self.colloquial_cache:
                hit = safe_s2t(self.colloquial_cache[core_key])
                out_txt = hit if _TRAILING_PUNCT_RE.search(hit) else f"{hit}{trailing}"
                ms = (time.perf_counter() - t0) * 1000.0
                return out_txt, "colloquialCache", ms, ms

        # L1-2: Safe s2t pre-norm -> L2
        src_s2t = safe_s2t(normalized)
        if self.l2_infer_fn is None:
            ms = (time.perf_counter() - t0) * 1000.0
            return src_s2t, "passthrough", ms, ms

        pred, l2_ttft, _ = self.l2_infer_fn(src_s2t)
        cleaned = self._normalize_base(pred)

        # Length & empty safety guard (0.5x <= out/in <= 1.8x)
        if not cleaned or len(cleaned) > len(src_s2t) * 1.8 or len(cleaned) < max(1, len(src_s2t) * 0.5):
            fb = l1_deterministic_fallback(src_s2t)
            ms = (time.perf_counter() - t0) * 1000.0
            return fb, "l2_length_fallback", ms, ms

        final_txt = safe_s2t(cleaned)
        # Apply L1 HK lexical post-guard when L2 actually rewrote input
        if final_txt != src_s2t:
            for old, new in L1_HK_LEXICAL_POSTGUARD:
                if old in final_txt:
                    final_txt = final_txt.replace(old, new)
            final_txt = final_txt.replace("拎走外賣", "拎走").replace("埋單埋單", "埋單")

        # L2 Polarity / Antonym Guard
        flip_reason = check_polarity_flip(src_s2t, final_txt)
        if flip_reason is not None:
            fb = l1_deterministic_fallback(src_s2t)
            self.polarity_triggers.append({
                "src": raw_input,
                "blocked_pred": final_txt,
                "fallback": fb,
                "reason": flip_reason,
            })
            total_ms = (time.perf_counter() - t0) * 1000.0
            return fb, "l2_polarity_fallback", min(l2_ttft or total_ms, total_ms), total_ms

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = total_ms if l2_ttft is None else min(max(l2_ttft, 0.1), total_ms)
        return final_txt, "localModel", ttft_ms, total_ms


if __name__ == "__main__":
    # 1. Synthetic Polarity Flip unit assertions
    cases = [
        ("你們這裡什麼時候關門", "你哋呢度幾時開門", True),
        ("你們這裡什麼時候關門", "你哋呢度幾點收工", False),
        ("昨晚睡得不好，今天很累", "朝晚瞓得唔好，今日好累", True),
        ("昨晚睡得不好，今天很累", "尋晚瞓得唔好，今日好攰", False),
        ("前面車站上車吧", "前面車站落車啦", True),
        ("從左邊過去", "從右邊過去", True),
        ("我要買這本書", "我要賣呢本書", True),
        ("外賣到了", "外賣到咗", False),
        ("請問有關係嗎", "請問有關呀", False),
    ]
    for s, p, expect_flip in cases:
        res = check_polarity_flip(s, p)
        assert bool(res) == expect_flip, f"Polarity assertion failed for ({s} -> {p}): got {res}, expected={expect_flip}"

    # 2. Zero false-positive audit on ALL 50 eval_mini positive refs & 800 Test positive refs
    em = [json.loads(l) for l in (RESEARCH_DIR / "eval_mini.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_v21 = [json.loads(l) for l in (V2_DIR / "data_v2_1/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    em_fps = []
    for it in em:
        if it["should_rewrite"]:
            r = check_polarity_flip(it["input"], it["reference"])
            if r:
                em_fps.append((it["id"], it["input"], it["reference"], r))
            for var in it.get("acceptable_variants", []):
                r2 = check_polarity_flip(it["input"], var)
                if r2:
                    em_fps.append((it["id"], it["input"], var, r2))
    te_fps = []
    for it in test_v21:
        if it["should_rewrite"]:
            r = check_polarity_flip(it["src"], it["tgt"])
            if r:
                te_fps.append((it["id"], it["src"], it["tgt"], r))
    print(f"Synthetic polarity tests PASSED (9/9). eval_mini ref FPs={len(em_fps)}, test ref FPs={len(te_fps)}")
    if em_fps or te_fps:
        print("FP samples:", em_fps[:5], te_fps[:5])
        sys.exit(1)
