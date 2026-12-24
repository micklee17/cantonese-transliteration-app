#!/usr/bin/env python3
"""Supplementary Ablation & Root-Cause Evaluation Script.

Complements `evaluate_ab_comparison.py` (without modifying `ab_eval_results.json`):
1. Exact parameter breakdown (Total vs Embedding/LM-Head vs Transformer Body) for Gemma-3-270M,
   BART-6E3D, and BART-4E2D.
2. Full BART-6E3D (105.42 MB Dynamic INT8 + FP32 ref) evaluation on `eval_mini` (65) and
   `test_1000` (1,000) with CPU 4T/1T latency + `qwen3.8-max` Judge + 18 inversion case verdicts.
3. True Simplified-leakage vs OpenCC HK-Traditional false-positive audit across all 3 models.
4. L1 Safe `s2t` pre-normalization + post-guard ablation (inference-only, 0 retraining) across
   all 3 models on `test_1000`.
5. Bucket / length-stratified (`short <= 12` vs `long >= 15`, `scenarios` vs `backtrans` vs
   `inversion` vs `negative`) metrics and `eval_mini` category breakdown.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from openai import AsyncOpenAI
from transformers import BartForConditionalGeneration, Gemma3ForCausalLM

V2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_DIR))

from evaluate_ab_comparison import (
    DASHSCOPE_BASE_URL,
    DATA_DIR,
    EVAL_MINI_PATH,
    BartOnnxRunner,
    bench_summary,
    chrf2_sentence,
    compute_metrics,
    eval_bart_fp32_eval_mini,
    judge_predictions,
    llama_complete,
    load_jsonl,
    norm_text,
    start_llama_server,
)
from g2p_validator import (
    _S2T_PROTECTED_PAIRS,
    G2PValidator,
    _get_s2t,
    detect_simplified_chars,
)

# Valid HK Traditional forms over-converted by OpenCC `s2t`
HK_TRAD_FALSE_POSITIVES = {"糍", "凄", "秘"}
HK_S2T_SAFE_PAIRS = _S2T_PROTECTED_PAIRS | {
    ("糍", "餈"),
    ("凄", "悽"),
    ("秘", "祕"),
    ("背", "揹"),  # prevents `背包` -> `揹包` false conversion
}


def safe_s2t(text: str) -> str:
    """Applies OpenCC `s2t` while preserving protected HK Traditional chars/words."""
    if not text:
        return text
    s2t = _get_s2t()
    conv = s2t.convert(text)
    if conv == text:
        return text
    if len(conv) == len(text):
        out = []
        for o, c in zip(text, conv):
            if o != c and (o, c) in HK_S2T_SAFE_PAIRS:
                out.append(o)
            else:
                out.append(c)
        return "".join(out)
    # Fallback phrase-level restore if length differs
    return conv


def detect_true_simplified_chars(text: str) -> list[str]:
    """Filters out known HK Traditional OpenCC `s2t` false positives (`糍/凄/秘/背包`)."""
    raw = detect_simplified_chars(text)
    if not raw:
        return []
    s2t = _get_s2t()
    conv = s2t.convert(text)
    if len(conv) == len(text):
        real: list[str] = []
        for o, c in zip(text, conv):
            if o != c and (o, c) not in HK_S2T_SAFE_PAIRS:
                if o not in real:
                    real.append(o)
        return real
    return [ch for ch in raw if ch not in HK_TRAD_FALSE_POSITIVES and ch != "背"]


def count_model_params() -> dict[str, Any]:
    """Computes exact unique parameter split: embedding/head vs transformer body."""
    out: dict[str, Any] = {}

    g_ckpt = V2_DIR / "checkpoints" / "gemma3_270m_sft_best"
    g_model = Gemma3ForCausalLM.from_pretrained(g_ckpt, dtype=torch.bfloat16)
    seen: set[int] = set()
    g_tot = g_emb = 0
    for name, p in g_model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = p.numel()
        g_tot += n
        if "embed_tokens" in name or "lm_head" in name:
            g_emb += n
    del g_model
    out["gemma3_270m"] = {
        "total_params": g_tot,
        "embedding_params": g_emb,
        "transformer_body_params": g_tot - g_emb,
        "embedding_share_pct": round(100.0 * g_emb / g_tot, 2),
        "vocab_size": 262144,
    }

    for arch in ("6e3d", "4e2d"):
        b_ckpt = V2_DIR / "checkpoints" / f"bart_{arch}_sft_best"
        b_model = BartForConditionalGeneration.from_pretrained(b_ckpt)
        seen.clear()
        b_tot = b_emb = 0
        for name, p in b_model.named_parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            n = p.numel()
            b_tot += n
            if "shared" in name or "embed_tokens" in name or "embed_positions" in name or "lm_head" in name:
                b_emb += n
        del b_model
        out[f"bart_{arch}"] = {
            "total_params": b_tot,
            "embedding_params": b_emb,
            "transformer_body_params": b_tot - b_emb,
            "embedding_share_pct": round(100.0 * b_emb / b_tot, 2),
            "vocab_size": 16000,
        }
    return out


def audit_simplified_leaks(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    raw_items = []
    true_items = []
    fp_items = []
    for it, p in zip(items, preds):
        raw = detect_simplified_chars(p)
        if not raw:
            continue
        true = detect_true_simplified_chars(p)
        rec = {"id": it["id"], "src": it.get("src") or it.get("input"), "pred": p, "raw_chars": raw, "true_chars": true}
        raw_items.append(rec)
        if true:
            true_items.append(rec)
        else:
            fp_items.append(rec)
    return {
        "raw_leak_count": len(raw_items),
        "raw_leak_pct": round(100.0 * len(raw_items) / max(1, len(items)), 2),
        "true_leak_count": len(true_items),
        "true_leak_pct": round(100.0 * len(true_items) / max(1, len(items)), 2),
        "hk_trad_fp_count": len(fp_items),
        "true_leak_examples": true_items[:15],
        "hk_trad_fp_examples": fp_items[:10],
    }


def eval_guard_metrics(
    items: list[dict[str, Any]],
    preds: list[str],
    validator: G2PValidator,
) -> dict[str, Any]:
    pos_idx = [i for i, it in enumerate(items) if it["should_rewrite"]]
    neg_idx = [i for i, it in enumerate(items) if not it["should_rewrite"]]
    pos_exact = sum(
        1
        for i in pos_idx
        if norm_text(preds[i]) == norm_text(items[i]["tgt"])
    )
    pos_chrf = [chrf2_sentence(preds[i], items[i]["tgt"]) for i in pos_idx]
    neg_exact = sum(
        1
        for i in neg_idx
        if norm_text(preds[i]) == norm_text(items[i]["src"])
    )
    raw_simp = sum(1 for p in preds if detect_simplified_chars(p))
    true_simp = sum(1 for p in preds if detect_true_simplified_chars(p))
    g2p_fail = sum(1 for p in preds if not validator.check_text(p)[0])
    return {
        "pos_exact_pct": round(100.0 * pos_exact / max(1, len(pos_idx)), 2),
        "pos_chrf2": round(sum(pos_chrf) / max(1, len(pos_chrf)), 2),
        "neg_preservation_pct": round(100.0 * neg_exact / max(1, len(neg_idx)), 2),
        "raw_simplified_leak_count": raw_simp,
        "raw_simplified_leak_pct": round(100.0 * raw_simp / max(1, len(items)), 2),
        "true_simplified_leak_count": true_simp,
        "true_simplified_leak_pct": round(100.0 * true_simp / max(1, len(items)), 2),
        "g2p_fail_count": g2p_fail,
        "g2p_fail_pct": round(100.0 * g2p_fail / max(1, len(items)), 2),
    }


def bucket_stratify_test(
    test_set: list[dict[str, Any]],
    preds: list[str],
    pos_judge: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pos_indices = [i for i, it in enumerate(test_set) if it["should_rewrite"]]
    j_map = {}
    if pos_judge is not None:
        j_map = {pos_indices[k]: pos_judge[k] for k in range(len(pos_indices))}

    buckets: dict[str, list[int]] = {
        "pos_short_le12": [],
        "pos_long_ge15": [],
        "pos_scenarios": [],
        "pos_backtrans": [],
        "pos_inversion": [],
    }
    for i in pos_indices:
        it = test_set[i]
        src = it["src"]
        if len(src) <= 12:
            buckets["pos_short_le12"].append(i)
        if len(src) >= 15:
            buckets["pos_long_ge15"].append(i)
        cat = it.get("category", "")
        if cat in {"dining", "transport", "daily", "shopping"} or cat.startswith("scenario_"):
            buckets["pos_scenarios"].append(i)
        elif cat.startswith("backtrans_") or cat == "tatoeba_pair":
            buckets["pos_backtrans"].append(i)
        if it.get("is_inversion"):
            buckets["pos_inversion"].append(i)

    summary = {}
    for bname, idxs in buckets.items():
        chrf = [chrf2_sentence(preds[i], test_set[i]["tgt"]) for i in idxs]
        exact = sum(1 for i in idxs if norm_text(preds[i]) == norm_text(test_set[i]["tgt"]))
        t_simp = sum(1 for i in idxs if detect_true_simplified_chars(preds[i]))
        row = {
            "count": len(idxs),
            "exact_pct": round(100.0 * exact / max(1, len(idxs)), 2),
            "chrf2": round(sum(chrf) / max(1, len(chrf)), 2),
            "true_simp_pct": round(100.0 * t_simp / max(1, len(idxs)), 2),
        }
        if j_map:
            acc = sum(1 for i in idxs if j_map[i]["acceptable"])
            row["judge_acceptable_pct"] = round(100.0 * acc / max(1, len(idxs)), 2)
        summary[bname] = row
    return summary


async def async_main() -> None:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY missing!")

    validator = G2PValidator()
    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_set = load_jsonl(DATA_DIR / "test.jsonl")
    ab_res = json.loads((V2_DIR / "ab_eval_results.json").read_text(encoding="utf-8"))

    print("[1/5] Counting exact unique parameters (embedding vs transformer body)...", flush=True)
    param_stats = count_model_params()
    print(json.dumps(param_stats, indent=2), flush=True)

    # BART-6E3D full evaluation
    print("\n[2/5] Evaluating BART-6E3D (FP32 eval_mini + 105.42 MB INT8 eval_mini & test_1000 + latency)...", flush=True)
    bart6_ckpt = V2_DIR / "checkpoints" / "bart_6e3d_sft_best"
    bart6_onnx = V2_DIR / "exports" / "bart_6e3d" / "onnx_int8_dynamic"
    bart6_mb = round(sum(p.stat().st_size for p in bart6_onnx.glob("*.onnx*")) / 1024**2, 2)

    bart6_fp32_em = eval_bart_fp32_eval_mini(bart6_ckpt, eval_mini)

    b6_4t = BartOnnxRunner(bart6_onnx, bart6_ckpt, threads=4)
    b6_em_preds = [b6_4t.infer(it["input"])[0] for it in eval_mini]
    b6_test_preds = [b6_4t.infer(it["src"])[0] for it in test_set]
    bench_queries = [it["input"] for it in eval_mini[:50]]
    for q in bench_queries[:10]:
        b6_4t.infer(q)
    b6_cpu4_lat = [b6_4t.infer(q)[1:] for q in bench_queries]

    b6_1t = BartOnnxRunner(bart6_onnx, bart6_ckpt, threads=1)
    for q in bench_queries[:10]:
        b6_1t.infer(q)
    b6_cpu1_lat = [b6_1t.infer(q)[1:] for q in bench_queries]

    # BART-6E3D LLM-as-Judge
    print("[2b/5] Running qwen3.8-max LLM-as-Judge for BART-6E3D...", flush=True)
    client = AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)
    sem = asyncio.Semaphore(8)
    em_pos_items = [it for it in eval_mini if it["should_rewrite"]]
    em_pos_idx = [i for i, it in enumerate(eval_mini) if it["should_rewrite"]]
    test_pos_items = [it for it in test_set if it["should_rewrite"]]
    test_pos_idx = [i for i, it in enumerate(test_set) if it["should_rewrite"]]

    b6_em_j, b6_fp32_j, b6_test_j = await asyncio.gather(
        judge_predictions(client, em_pos_items, [b6_em_preds[i] for i in em_pos_idx], "bart6_em", sem=sem),
        judge_predictions(client, em_pos_items, [bart6_fp32_em[i] for i in em_pos_idx], "bart6_fp32_em", sem=sem),
        judge_predictions(client, test_pos_items, [b6_test_preds[i] for i in test_pos_idx], "bart6_test", sem=sem),
    )

    # Also reproduce raw test_1000 predictions for Gemma Q4_K_M & BART-4E2D to run true-simp audit,
    # bucket breakdown, and L1 Safe `s2t` pre-norm + post-guard ablation.
    print("\n[3/5] Running BART-4E2D raw & L1-s2t-guarded inference on test_1000...", flush=True)
    bart4_ckpt = V2_DIR / "checkpoints" / "bart_4e2d_sft_best"
    bart4_onnx = V2_DIR / "exports" / "bart_4e2d" / "onnx_int8_dynamic"
    b4_4t = BartOnnxRunner(bart4_onnx, bart4_ckpt, threads=4)
    b4_test_raw = [b4_4t.infer(it["src"])[0] for it in test_set]
    b4_test_s2t = [safe_s2t(b4_4t.infer(safe_s2t(it["src"]))[0]) for it in test_set]
    b6_test_s2t = [safe_s2t(b6_4t.infer(safe_s2t(it["src"]))[0]) for it in test_set]

    print("[4/5] Running Gemma-3-270M Q4_K_M raw & L1-s2t-guarded inference on test_1000 (GPU llama-server)...", flush=True)
    gemma_gguf = V2_DIR / "exports" / "gemma3_270m" / "gemma3_270m_sft_q4_k_m.gguf"
    proc_gpu = start_llama_server(gemma_gguf, port=18083, ngl=99, threads=8)
    try:
        g_test_raw = [llama_complete(18083, it["src"])[0] for it in test_set]
        # Only inputs changed by safe_s2t need re-inference; others keep g_test_raw
        g_test_s2t: list[str] = []
        for it, raw_pred in zip(test_set, g_test_raw):
            norm_src = safe_s2t(it["src"])
            if norm_src != it["src"]:
                g_test_s2t.append(safe_s2t(llama_complete(18083, norm_src)[0]))
            else:
                g_test_s2t.append(safe_s2t(raw_pred))
    finally:
        proc_gpu.terminate()
        proc_gpu.wait(timeout=10)

    print("[5/5] Aggregating supplement metrics, leak audit, bucket stats & inversion matrix...", flush=True)
    # 18 inversion case comparison for BART-6E3D
    test_id_to_idx = {it["id"]: idx for idx, it in enumerate(test_set)}
    test_pos_j_map_b6 = {test_pos_idx[k]: b6_test_j[k] for k in range(len(test_pos_idx))}
    inv_comparison = []
    for c in ab_res["inversion_case_studies"]:
        ti = test_id_to_idx[c["id"]]
        inv_comparison.append({
            **c,
            "bart_6e3d_pred": b6_test_preds[ti],
            "bart_6e3d_ok": test_pos_j_map_b6[ti]["acceptable"],
        })

    # eval_mini BART-6E3D judge details + category breakdown
    em_pos_j_map_b6 = {em_pos_idx[k]: b6_em_j[k] for k in range(len(em_pos_idx))}
    b6_em_fails = []
    for i, it in enumerate(eval_mini):
        ok = em_pos_j_map_b6[i]["acceptable"] if it["should_rewrite"] else (norm_text(b6_em_preds[i]) == norm_text(it["input"]))
        if not ok:
            b6_em_fails.append({"id": it["id"], "input": it["input"], "pred": b6_em_preds[i], "ref": it["reference"]})

    # Post-guard only vs Pre+Post L1 s2t ablation
    supp_out = {
        "param_breakdown": param_stats,
        "bart_6e3d_int8": {
            "disk_mb": bart6_mb,
            "eval_mini": compute_metrics(eval_mini, b6_em_preds, validator, b6_em_j),
            "test_1000": compute_metrics(test_set, b6_test_preds, validator, b6_test_j),
            "eval_mini_fp32_ref": compute_metrics(eval_mini, bart6_fp32_em, validator, b6_fp32_j),
            "latency_cpu_4t": bench_summary(b6_cpu4_lat),
            "latency_cpu_1t": bench_summary(b6_cpu1_lat),
            "eval_mini_fail_count": len(b6_em_fails),
            "eval_mini_fails": b6_em_fails[:12],
        },
        "simplified_leak_audit_test1000": {
            "gemma_q4km": audit_simplified_leaks(test_set, g_test_raw),
            "bart_6e3d_int8": audit_simplified_leaks(test_set, b6_test_preds),
            "bart_4e2d_int8": audit_simplified_leaks(test_set, b4_test_raw),
        },
        "l1_safe_s2t_ablation_test1000": {
            "gemma_q4km_raw": eval_guard_metrics(test_set, g_test_raw, validator),
            "gemma_q4km_post_guard_only": eval_guard_metrics(test_set, [safe_s2t(p) for p in g_test_raw], validator),
            "gemma_q4km_pre_plus_post_s2t": eval_guard_metrics(test_set, g_test_s2t, validator),
            "bart_6e3d_raw": eval_guard_metrics(test_set, b6_test_preds, validator),
            "bart_6e3d_pre_plus_post_s2t": eval_guard_metrics(test_set, b6_test_s2t, validator),
            "bart_4e2d_raw": eval_guard_metrics(test_set, b4_test_raw, validator),
            "bart_4e2d_pre_plus_post_s2t": eval_guard_metrics(test_set, b4_test_s2t, validator),
        },
        "test1000_bucket_stratification": {
            "gemma_q4km": bucket_stratify_test(test_set, g_test_raw, None),
            "bart_6e3d_int8": bucket_stratify_test(test_set, b6_test_preds, b6_test_j),
            "bart_4e2d_int8": bucket_stratify_test(test_set, b4_test_raw, None),
        },
        "inversion_case_studies_3models": inv_comparison,
    }
    (V2_DIR / "ab_supplement_results.json").write_text(json.dumps(supp_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", V2_DIR / "ab_supplement_results.json", flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
