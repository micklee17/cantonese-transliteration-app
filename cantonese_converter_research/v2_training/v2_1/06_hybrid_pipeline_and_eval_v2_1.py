#!/usr/bin/env python3
"""Stage 3 (V2.1): Full Flutter-aligned Hybrid Pipeline (L0 + L1 + L2) &
Three-Way Benchmark Evaluation (`eval_mini.jsonl` + `data_v2_1/test.jsonl`):
  1. V2.0 Bare (`BART-6E3D INT8`) baseline loaded from `ab_supplement_results.json`
  2. V2.1 Bare (`BART-6E3D INT8 + safe_s2t`) — also compares `onnx_int8_dynamic` vs
     `onnx_fp16embed_int8` on `eval_mini` and selects the best deployment artifact
  3. V2.1 Full Hybrid (`L0 whitelist/pureCantonese` + `L1 cache/safe_s2t/lexicon` + `L2 BART-6E3D`)

Evaluates all 6 acceptance gates using `qwen3.8-max` Judge + `G2PValidator` + fixed `detect_simplified_chars`,
plus CPU 4T & 1T latency (L2-only and Hybrid end-to-end) and 18 complex inversion comparisons.
Saves results to `v2_1/v2_1_eval_results.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
PHRASE_OVERRIDES_PATH = REPO_ROOT / "assets" / "data" / "phrase_overrides.json"
COLLOQUIAL_CACHE_PATH = REPO_ROOT / "assets" / "data" / "colloquial_cache.json"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))

from evaluate_ab_comparison import (
    BartOnnxRunner,
    bench_summary,
    compute_metrics,
    judge_predictions,
    load_jsonl,
    norm_text,
)
from g2p_validator import G2PValidator, detect_simplified_chars, safe_s2t
from llm_client import JUDGE_MODELS, FailoverCaller

# ---------------------------------------------------------------------------
# L0 & L1 constants ported verbatim from lib/core/engine/hybrid_cantonese_preprocessor.dart
# ---------------------------------------------------------------------------

CANTONESE_MARKER_CHARS: set[str] = set("嘅咗喺啲佢睇畀嚟唔冇嘢邊點乜咁仲緊晒㗎喎咩啱攞搵")

WRITTEN_SINGLE_CHAR_MARKERS: tuple[str, ...] = (
    "的", "了", "在", "這", "这", "嗎", "吗", "沒", "没",
    "給", "给", "很", "怎", "哪", "誰", "谁", "啥", "咱", "您",
)

WRITTEN_COMPOUND_MARKERS: tuple[str, ...] = (
    "什麼", "什么", "這裡", "这里", "我們", "我们", "哪裡", "哪里", "那裡", "那里",
    "這兒", "这儿", "那兒", "那儿", "哪兒", "哪儿", "你們", "你们", "他們", "他们",
    "她們", "她们", "多少", "為什麼", "为什么", "怎麼樣", "怎么样", "現在", "现在",
    "一點", "一点", "有點", "有点", "慢點", "慢点", "快點", "快点", "多點", "多点",
    "少點", "少点", "早點", "早点", "幾點", "几点", "點餐", "点餐", "點菜", "点菜",
    "點單", "点单", "點一個", "点一个", "加點", "加点", "點鐘", "点钟", "景點", "景点",
    "甜點", "甜点", "這邊", "这边", "那邊", "那边", "哪邊", "哪边", "旁邊", "旁边",
    "左邊", "左边", "右邊", "右边", "前邊", "前边", "後邊", "后边", "裡邊", "里边",
    "外邊", "外边", "不要緊", "不要紧", "要緊", "要紧", "緊急", "紧急", "趕緊", "赶紧",
    "緊張", "紧张", "防晒", "防曬", "不是", "不要", "沒有", "没有", "不能", "不會",
    "不会", "不用", "結賬", "结账", "買單", "买单", "服務員", "服务员", "幫我拿",
    "帮我拿", "幫我打包", "帮我打包", "打包帶走", "打包带走", "讓我", "让我", "讓一讓", "让一让",
)

_HORIZONTAL_SPACES = re.compile(r"[ \t]+")
_TRAILING_PUNCT_RE = re.compile(r"([。？！，、；：.,!?;:~～…]+)$")
_PUNCT_SPACE_RE = re.compile(r"\s*([,.;:!?])\s*")
_LEADING_MENU_CODE_RE = re.compile(r"^\s*(?:[A-Za-z]?\d+[.)、:：\-\s]+)")
_MENU_PAREN_RE = re.compile(r"\([^)]{1,12}\)|（[^）]{1,12}）")
_PRICE_RE = re.compile(
    r"(?:HK\$|MOP\$|RMB|CNY|\$|￥|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|蚊|港幣|港币|塊|块)",
    flags=re.IGNORECASE,
)
_NON_CJK_NOISE_RE = re.compile(r"[A-Za-z0-9\s.,!?;:()\[\]{}/\\+\-*$￥¥。？！，、；：「」『』（）【】—–\-·•]+")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")

# High-precision deterministic HK lexical post-guard (applied ONLY when L2 actually rewrites a sentence)
L1_HK_LEXICAL_POSTGUARD: list[tuple[str, str]] = [
    ("服務員，買單", "唔該，埋單"),
    ("服務員,買單", "唔該，埋單"),
    ("侍應，買單", "唔該，埋單"),
    ("幫我打包", "幫我拎走"),
    ("打包盒", "外賣盒"),
    ("打包", "拎走"),
    ("買單", "埋單"),
    ("少糖", "少甜"),
    ("後備箱", "車尾箱"),
    ("充值", "增值"),
    ("勺子", "匙羹"),
    ("兩勺", "兩羹"),
    ("一勺", "一羹"),
    ("拼桌", "搭枱"),
    ("冰檸檬茶", "凍檸茶"),
    ("冰檸茶", "凍檸茶"),
    ("逛商場", "行商場"),
    ("刷信用卡", "碌信用卡"),
    ("洗髮水", "洗頭水"),
    ("小一碼", "細一個碼"),
    ("米飯", "白飯"),
    ("菜單", "餐牌"),
    ("寬敞", "闊落"),
    ("生氣", "嬲"),
    ("小偷", "賊仔"),
    ("背包", "背囊"),
    ("修照片", "執相"),
    ("修圖", "執相"),
    ("服務員", "侍應"),
]


class HybridCantonesePipeline:
    """Exact Python mirror of Flutter `HybridCantonesePreprocessor` + L1 `safe_s2t` + L2 BART ONNX."""

    def __init__(self, bart_runner: BartOnnxRunner | None = None) -> None:
        self.runner = bart_runner
        raw_po = json.loads(PHRASE_OVERRIDES_PATH.read_text(encoding="utf-8"))
        self.whitelist: set[str] = {
            k_norm
            for k in raw_po.keys()
            if (k_norm := self._normalize_for_lookup(k))
        }
        raw_cc = json.loads(COLLOQUIAL_CACHE_PATH.read_text(encoding="utf-8"))
        self.colloquial_cache: dict[str, str] = {
            k_norm: v.strip()
            for k, v in raw_cc.items()
            if isinstance(v, str) and (k_norm := self._normalize_for_lookup(k)) and v.strip()
        }

    @staticmethod
    def _to_halfwidth_ascii_symbols(text: str) -> str:
        out = []
        for ch in text:
            cp = ord(ch)
            if (
                (0xFF10 <= cp <= 0xFF19)
                or (0xFF21 <= cp <= 0xFF3A)
                or (0xFF41 <= cp <= 0xFF5A)
                or cp in (0xFF04, 0xFF05, 0xFF08, 0xFF09, 0xFF0B, 0xFF0D, 0xFF0E, 0xFF0F)
            ):
                out.append(chr(cp - 0xFEE0))
            else:
                out.append(ch)
        return "".join(out)

    @classmethod
    def _normalize_base(cls, text: str) -> str:
        s = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
        s = _HORIZONTAL_SPACES.sub(" ", s)
        s = cls._to_halfwidth_ascii_symbols(s)
        if "\n" in s:
            s = "\n".join(line.strip() for line in s.split("\n"))
        return s.strip()

    @classmethod
    def _normalize_for_lookup(cls, text: str) -> str:
        base = cls._normalize_base(text)
        if not base:
            return ""
        out = []
        for ch in base:
            cp = ord(ch)
            if 0xFF01 <= cp <= 0xFF5E:
                out.append(chr(cp - 0xFEE0))
            elif cp == 0x3002:
                out.append(".")
            elif cp == 0x3001:
                out.append(",")
            else:
                out.append(ch)
        return _PUNCT_SPACE_RE.sub(r"\1", "".join(out)).lower().strip()

    @staticmethod
    def _split_trailing_punct(text: str) -> tuple[str, str]:
        m = _TRAILING_PUNCT_RE.search(text)
        if not m:
            return text, ""
        return text[: m.start()].rstrip(), m.group(1)

    @staticmethod
    def _strip_menu_noise(text: str) -> str:
        s = _LEADING_MENU_CODE_RE.sub("", text, count=1)
        s = _MENU_PAREN_RE.sub("", s)
        s = _PRICE_RE.sub("", s)
        s = _NON_CJK_NOISE_RE.sub("", s)
        return s.strip()

    def is_whitelisted(self, normalized: str) -> bool:
        if not normalized:
            return False
        if self._normalize_for_lookup(normalized) in self.whitelist:
            return True
        core, _ = self._split_trailing_punct(normalized)
        if core and self._normalize_for_lookup(core) in self.whitelist:
            return True
        stripped = self._strip_menu_noise(normalized)
        if stripped and _CJK_CHAR_RE.search(stripped) and self._normalize_for_lookup(stripped) in self.whitelist:
            return True
        return False

    @staticmethod
    def is_pure_cantonese(normalized: str) -> bool:
        if not normalized:
            return False
        if not any(ch in CANTONESE_MARKER_CHARS for ch in normalized):
            return False
        masked = normalized.replace("的士", "")
        if any(m in masked for m in WRITTEN_SINGLE_CHAR_MARKERS):
            return False
        if any(m in masked for m in WRITTEN_COMPOUND_MARKERS):
            return False
        return True

    def run_single(self, raw_input: str) -> tuple[str, str, float, float]:
        """Returns (output_text, stage_name, ttft_ms, total_ms)."""
        t0 = time.perf_counter()
        normalized = self._normalize_base(raw_input)
        if not normalized:
            ms = (time.perf_counter() - t0) * 1000.0
            return "", "empty", ms, ms

        # L0-1: Whitelist
        if self.is_whitelisted(normalized):
            ms = (time.perf_counter() - t0) * 1000.0
            return safe_s2t(normalized), "whitelist", ms, ms

        # L0-2: Pure Cantonese guard
        if self.is_pure_cantonese(normalized):
            ms = (time.perf_counter() - t0) * 1000.0
            return safe_s2t(normalized), "pureCantonese", ms, ms

        # L1-1: Colloquial Cache exact + trailing punct preserved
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

        # L1-2: Unified Safe s2t pre-normalization -> L2 BART-6E3D V2.1 INT8 ONNX
        src_s2t = safe_s2t(normalized)
        if self.runner is None:
            ms = (time.perf_counter() - t0) * 1000.0
            return src_s2t, "passthrough", ms, ms

        pred, l2_ttft, _ = self.runner.infer(src_s2t)
        cleaned = self._normalize_base(pred)

        # Length & empty safety guard (0.5x <= out/in <= 1.8x)
        if not cleaned or len(cleaned) > len(src_s2t) * 1.8 or len(cleaned) < max(1, len(src_s2t) * 0.5):
            ms = (time.perf_counter() - t0) * 1000.0
            return src_s2t, "l2_length_fallback", ms, ms

        final_txt = safe_s2t(cleaned)
        # Apply L1 HK lexical post-guard ONLY when L2 actually modified the input (protects unknown entities)
        if final_txt != src_s2t:
            for old, new in L1_HK_LEXICAL_POSTGUARD:
                if old in final_txt:
                    final_txt = final_txt.replace(old, new)
            final_txt = final_txt.replace("拎走外賣", "拎走").replace("埋單埋單", "埋單")

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = (time.perf_counter() - t0) * 1000.0 if l2_ttft is None else max(l2_ttft, 0.1)
        return final_txt, "localModel", total_ms if ttft_ms > total_ms else ttft_ms, total_ms


def bucket_metrics_with_judge(
    test_set: list[dict[str, Any]],
    preds: list[str],
    pos_judge: list[dict[str, Any]],
    validator: G2PValidator,
) -> dict[str, Any]:
    pos_indices = [i for i, it in enumerate(test_set) if it["should_rewrite"]]
    j_map = {pos_indices[k]: pos_judge[k] for k in range(len(pos_indices))}

    buckets = {
        "pos_all": pos_indices,
        "pos_short_le12": [i for i in pos_indices if len(test_set[i].get("orig_src", test_set[i]["src"])) <= 12],
        "pos_long_ge15": [i for i in pos_indices if len(test_set[i].get("orig_src", test_set[i]["src"])) >= 15],
        "pos_scenarios": [i for i in pos_indices if test_set[i].get("category") in {"dining", "transport", "daily", "shopping"}],
        "pos_backtrans": [i for i in pos_indices if str(test_set[i].get("category", "")).startswith("backtrans_") or test_set[i].get("category") == "tatoeba_pair"],
        "pos_inversion": [i for i in pos_indices if test_set[i].get("is_inversion")],
    }
    out = {}
    for bname, idxs in buckets.items():
        acc = sum(1 for i in idxs if j_map[i]["acceptable"])
        exact = sum(1 for i in idxs if norm_text(preds[i]) == norm_text(test_set[i]["tgt"]))
        simp = sum(1 for i in idxs if detect_simplified_chars(preds[i]))
        out[bname] = {
            "count": len(idxs),
            "judge_acceptable_pct": round(100.0 * acc / max(1, len(idxs)), 2),
            "exact_pct": round(100.0 * exact / max(1, len(idxs)), 2),
            "simp_leak_pct": round(100.0 * simp / max(1, len(idxs)), 2),
        }
    return out


async def judge_via_failover(
    caller: FailoverCaller,
    items: list[dict[str, Any]],
    preds: list[str],
    label: str,
) -> list[dict[str, Any]]:
    """Uses `judge_predictions` via AsyncOpenAI inside FailoverCaller cleanly."""
    return await judge_predictions(caller.client, items, preds, label, sem=caller.sem)


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant-variant", choices=["auto", "onnx_int8_dynamic", "onnx_fp16embed_int8"], default="auto")
    args = parser.parse_args()

    assert HybridCantonesePipeline.is_pure_cantonese("佢食咗飯未呀")
    assert not HybridCantonesePipeline.is_pure_cantonese("這個多少錢")
    assert not HybridCantonesePipeline.is_pure_cantonese("我的飯仲未嚟")

    validator = G2PValidator()
    caller = FailoverCaller(JUDGE_MODELS, max_concurrency=8)

    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_v21 = load_jsonl(DATA_V21_DIR / "test.jsonl")
    ckpt_dir = V2_DIR / "checkpoints" / "bart_6e3d_v2_1_sft_best"
    export_root = V2_DIR / "exports" / "bart_6e3d_v2_1"
    export_meta = json.loads((export_root / "export_meta.json").read_text(encoding="utf-8"))

    # 1. Compare Dynamic INT8 vs FP16-Embed INT8 on eval_mini with qwen3.8-max Judge if both exist
    candidates = ["onnx_int8_dynamic"]
    if export_meta.get("fp16embed_int8_ok"):
        candidates.append("onnx_fp16embed_int8")

    em_pos_items = [it for it in eval_mini if it["should_rewrite"]]
    em_pos_idx = [i for i, it in enumerate(eval_mini) if it["should_rewrite"]]
    test_pos_items = [it for it in test_v21 if it["should_rewrite"]]
    test_pos_idx = [i for i, it in enumerate(test_v21) if it["should_rewrite"]]

    variant_eval_mini: dict[str, Any] = {}
    runners_4t: dict[str, BartOnnxRunner] = {}
    for var_name in candidates:
        odir = export_root / var_name
        runner = BartOnnxRunner(odir, ckpt_dir, threads=4)
        runners_4t[var_name] = runner
        preds = [safe_s2t(runner.infer(safe_s2t(it["input"]))[0]) for it in eval_mini]
        verdicts = await judge_via_failover(caller, em_pos_items, [preds[i] for i in em_pos_idx], f"v21_{var_name}_em")
        m = compute_metrics(eval_mini, preds, validator, verdicts)
        mb = export_meta["dynamic_int8_mb"] if var_name == "onnx_int8_dynamic" else export_meta["fp16embed_int8_mb"]
        variant_eval_mini[var_name] = {"disk_mb": mb, "eval_mini": m, "preds": preds, "verdicts": verdicts}
        print(
            f"[Variant {var_name} ({mb} MB)] eval_mini pos={m['pos_judge_acceptable_pct']}% "
            f"| neg={m['neg_preservation_pct']}% | simp={m['simplified_leak_pct']}% | g2p={m['g2p_fail_pct']}%",
            flush=True,
        )

    if args.quant_variant == "auto":
        # Pick highest eval_mini Judge accuracy, breaking ties by smaller size
        chosen_var = max(
            candidates,
            key=lambda vn: (
                variant_eval_mini[vn]["eval_mini"]["pos_judge_acceptable_pct"],
                variant_eval_mini[vn]["eval_mini"]["neg_preservation_pct"],
                -variant_eval_mini[vn]["disk_mb"],
            ),
        )
    else:
        chosen_var = args.quant_variant
    print(f"\n>>> Selected V2.1 deployment variant: {chosen_var} ({variant_eval_mini[chosen_var]['disk_mb']} MB)", flush=True)

    # 2. Evaluate V2.1 Bare (`safe_s2t` input/output guard, no L0/cache) on test_v21
    runner_4t = runners_4t[chosen_var]
    runner_1t = BartOnnxRunner(export_root / chosen_var, ckpt_dir, threads=1)

    bare_em_preds = variant_eval_mini[chosen_var]["preds"]
    bare_em_verdicts = variant_eval_mini[chosen_var]["verdicts"]
    bare_test_preds = [safe_s2t(runner_4t.infer(it["src"])[0]) for it in test_v21]

    # 3. Evaluate V2.1 Full Hybrid (L0 + L1 + L2) on eval_mini (raw `input`) and test_v21 (raw `orig_src`)
    hybrid_4t = HybridCantonesePipeline(runner_4t)
    hybrid_1t = HybridCantonesePipeline(runner_1t)

    hyb_em_res = [hybrid_4t.run_single(it["input"]) for it in eval_mini]
    hyb_em_preds = [x[0] for x in hyb_em_res]
    hyb_em_stages = dict(Counter(x[1] for x in hyb_em_res))

    hyb_test_res = [hybrid_4t.run_single(it.get("orig_src", it["src"])) for it in test_v21]
    hyb_test_preds = [x[0] for x in hyb_test_res]
    hyb_test_stages = dict(Counter(x[1] for x in hyb_test_res))

    # 4. Judge V2.1 Bare test + Full Hybrid eval_mini + Full Hybrid test
    print("\nRunning qwen3.8-max LLM-as-Judge on V2.1 Bare test + Full Hybrid eval_mini & test...", flush=True)
    bare_test_v, hyb_em_v, hyb_test_v = await asyncio.gather(
        judge_via_failover(caller, test_pos_items, [bare_test_preds[i] for i in test_pos_idx], "v21_bare_test"),
        judge_via_failover(caller, em_pos_items, [hyb_em_preds[i] for i in em_pos_idx], "v21_hyb_em"),
        judge_via_failover(caller, test_pos_items, [hyb_test_preds[i] for i in test_pos_idx], "v21_hyb_test"),
    )

    # 5. Latency benchmarks (10 warmup + full eval_mini 65 + 200 Test subset)
    bench_em_inputs = [it["input"] for it in eval_mini]
    bench_test_inputs = [it.get("orig_src", it["src"]) for it in test_v21[:200]]

    for q in bench_em_inputs[:10]:
        runner_4t.infer(safe_s2t(q))
        hybrid_4t.run_single(q)
        runner_1t.infer(safe_s2t(q))
        hybrid_1t.run_single(q)

    l2_em_4t = [runner_4t.infer(safe_s2t(q))[1:] for q in bench_em_inputs]
    l2_em_1t = [runner_1t.infer(safe_s2t(q))[1:] for q in bench_em_inputs]
    hyb_em_4t = [hybrid_4t.run_single(q)[2:] for q in bench_em_inputs]
    hyb_test_4t = [hybrid_4t.run_single(q)[2:] for q in bench_test_inputs]

    # Realistic 50% L0/L1 cache hit projection using measured stage timings
    l01_ms = [r[3] for r in hyb_test_res if r[1] != "localModel"]
    l2_ms_measured = [r[1] for r in l2_em_4t]
    p50_l01 = round(statistics.median(l01_ms), 3) if l01_ms else 0.05

    # 6. Load V2.0 baseline from ab_supplement_results.json + ab_eval_results.json for exact 18 inversion table
    v20_supp = json.loads((V2_DIR / "ab_supplement_results.json").read_text(encoding="utf-8"))
    v20_b6 = v20_supp["bart_6e3d_int8"]

    test_id_to_idx = {it["id"]: idx for idx, it in enumerate(test_v21)}
    bare_t_jmap = {test_pos_idx[k]: bare_test_v[k] for k in range(len(test_pos_idx))}
    hyb_t_jmap = {test_pos_idx[k]: hyb_test_v[k] for k in range(len(test_pos_idx))}
    inv18_table = []
    for c in v20_supp["inversion_case_studies_3models"]:
        ti = test_id_to_idx[c["id"]]
        inv18_table.append({
            "id": c["id"],
            "src": c["src"],
            "ref": c["ref"],
            "v20_bart_6e3d_pred": c["bart_6e3d_pred"],
            "v20_bart_6e3d_ok": c["bart_6e3d_ok"],
            "v21_bare_pred": bare_test_preds[ti],
            "v21_bare_ok": bare_t_jmap[ti]["acceptable"],
            "v21_hybrid_pred": hyb_test_preds[ti],
            "v21_hybrid_ok": hyb_t_jmap[ti]["acceptable"],
            "hybrid_stage": hyb_test_res[ti][1],
        })

    # Collect eval_mini failure details for V2.1 Bare & Full Hybrid
    bare_em_jmap = {em_pos_idx[k]: bare_em_verdicts[k] for k in range(len(em_pos_idx))}
    hyb_em_jmap = {em_pos_idx[k]: hyb_em_v[k] for k in range(len(em_pos_idx))}
    hyb_em_fails = []
    bare_em_fails = []
    for i, it in enumerate(eval_mini):
        bok = bare_em_jmap[i]["acceptable"] if it["should_rewrite"] else (norm_text(bare_em_preds[i]) == norm_text(it["input"]))
        if not bok:
            bare_em_fails.append({"id": it["id"], "in": it["input"], "pred": bare_em_preds[i], "ref": it["reference"]})
        hok = hyb_em_jmap[i]["acceptable"] if it["should_rewrite"] else (norm_text(hyb_em_preds[i]) == norm_text(it["input"]))
        if not hok:
            hyb_em_fails.append({"id": it["id"], "in": it["input"], "pred": hyb_em_preds[i], "ref": it["reference"], "stage": hyb_em_res[i][1]})

    results = {
        "chosen_quant_variant": chosen_var,
        "quant_ablation_eval_mini": {
            vn: {
                "disk_mb": v["disk_mb"],
                "pos_judge_acceptable_pct": v["eval_mini"]["pos_judge_acceptable_pct"],
                "pos_exact_variant_pct": v["eval_mini"]["pos_exact_variant_pct"],
                "neg_preservation_pct": v["eval_mini"]["neg_preservation_pct"],
                "cpu4t_p50_ms": (export_meta["dynamic_int8_cpu4t_lat"]["total_p50_ms"] if vn == "onnx_int8_dynamic" else export_meta.get("fp16embed_int8_cpu4t_lat", {}).get("total_p50_ms")),
            }
            for vn, v in variant_eval_mini.items()
        },
        "v20_baseline_bart_6e3d_int8": {
            "disk_mb": v20_b6["disk_mb"],
            "eval_mini": v20_b6["eval_mini"],
            "test_1000": v20_b6["test_1000"],
            "test_buckets": v20_supp["test1000_bucket_stratification"]["bart_6e3d_int8"],
            "latency_cpu_4t": v20_b6["latency_cpu_4t"],
            "latency_cpu_1t": v20_b6["latency_cpu_1t"],
        },
        "v21_bare_bart_6e3d": {
            "disk_mb": variant_eval_mini[chosen_var]["disk_mb"],
            "eval_mini": variant_eval_mini[chosen_var]["eval_mini"],
            "test_1000": compute_metrics(test_v21, bare_test_preds, validator, bare_test_v),
            "test_buckets": bucket_metrics_with_judge(test_v21, bare_test_preds, bare_test_v, validator),
            "eval_mini_fail_count": len(bare_em_fails),
            "eval_mini_fails": bare_em_fails,
        },
        "v21_full_hybrid": {
            "eval_mini": compute_metrics(eval_mini, hyb_em_preds, validator, hyb_em_v),
            "eval_mini_stages": hyb_em_stages,
            "test_1000": compute_metrics(test_v21, hyb_test_preds, validator, hyb_test_v),
            "test_stages": hyb_test_stages,
            "test_buckets": bucket_metrics_with_judge(test_v21, hyb_test_preds, hyb_test_v, validator),
            "eval_mini_fail_count": len(hyb_em_fails),
            "eval_mini_fails": hyb_em_fails,
        },
        "latency": {
            "l2_cpu_4t_eval_mini": bench_summary(l2_em_4t),
            "l2_cpu_1t_eval_mini": bench_summary(l2_em_1t),
            "hybrid_cpu_4t_eval_mini": bench_summary(hyb_em_4t),
            "hybrid_cpu_4t_test200": bench_summary(hyb_test_4t),
            "l0_l1_hit_p50_ms": p50_l01,
            "l2_only_mean_ms": round(statistics.mean(l2_ms_measured), 2),
        },
        "inversion_18_comparison": inv18_table,
    }

    out_path = V2_1_DIR / "v2_1_eval_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== V2.1 Stage 3 Benchmark Saved to {out_path} ===", flush=True)
    print(json.dumps({
        "v20_em": results["v20_baseline_bart_6e3d_int8"]["eval_mini"]["pos_judge_acceptable_pct"],
        "v21_bare_em": results["v21_bare_bart_6e3d"]["eval_mini"]["pos_judge_acceptable_pct"],
        "v21_hybrid_em": results["v21_full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
        "v20_test": results["v20_baseline_bart_6e3d_int8"]["test_1000"]["pos_judge_acceptable_pct"],
        "v21_bare_test": results["v21_bare_bart_6e3d"]["test_1000"]["pos_judge_acceptable_pct"],
        "v21_hybrid_test": results["v21_full_hybrid"]["test_1000"]["pos_judge_acceptable_pct"],
        "v21_hybrid_em_neg": results["v21_full_hybrid"]["eval_mini"]["neg_preservation_pct"],
        "v21_hybrid_test_neg": results["v21_full_hybrid"]["test_1000"]["neg_preservation_pct"],
        "v21_hybrid_inv112": results["v21_full_hybrid"]["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
        "l2_p50_ms": results["latency"]["l2_cpu_4t_eval_mini"]["total_p50_ms"],
        "hyb_em_p50_ms": results["latency"]["hybrid_cpu_4t_eval_mini"]["total_p50_ms"],
        "hyb_test_p50_ms": results["latency"]["hybrid_cpu_4t_test200"]["total_p50_ms"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
