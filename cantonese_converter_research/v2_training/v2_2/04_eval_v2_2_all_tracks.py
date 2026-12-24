#!/usr/bin/env python3
"""Stage 2 (V2.2): Unified Evaluation Across All V2.2 Tracks vs V2.1 Baseline.

Compares side-by-side on `eval_mini.jsonl` (65 = 50 pos + 15 neg) and
`data_v2_1/test.jsonl` (1,000 = 800 pos + 200 neg):
  1. V2.1 Full Hybrid (`BART-6E3D INT8`, loaded from `v2_1/v2_1_eval_results.json`)
  2. V2.2 Track 1a: `BART-large-8E4D INT8` (Bare + Full Hybrid `HybridCantonesePipelineV22`)
  3. V2.2 Track 1b: `BART-large-12E4D INT8` (Bare + Full Hybrid `HybridCantonesePipelineV22`)
  4. V2.2 Track 2:  `T5Gemma-2-270m-270m Text-Only BF16` (Bare + Full Hybrid from `t5gemma2_bf16_preds.json`)

Includes:
  - `qwen3.8-max` (`deepseek-v4-pro` fallback) LLM-as-Judge over positive samples
  - `G2PValidator` (`assets/data/trie.txt`) & `detect_simplified_chars` checks
  - Stratified `Test` buckets (`<=12`, `>=15`, `scenarios`, `backtrans`, `inversion 112`)
  - Explicit audit of V2.1's 9 failed `eval_mini` items & 18 complex inversions
  - Polarity Guard (`check_polarity_flip`) trigger audit
  - Quiescent CPU 4-thread & 1-thread latency (L2-only + Hybrid)
  - All 6 acceptance gates + Track 2 (+4.0 pt) stage gate check

Usage (in clean WSL after all GPU training & ONNX exports finish):
  $env:WSLENV="ALICLOUD_API_KEY/u"
  wsl -d Ubuntu-24.04 -- env HF_HOME=/home/mick/ai/caches/huggingface \
    /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/04_eval_v2_2_all_tracks.py
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
V2_1_DIR = V2_DIR / "v2_1"
RESEARCH_DIR = V2_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))
sys.path.insert(0, str(V2_2_DIR))

from evaluate_ab_comparison import (
    bench_summary,
    compute_metrics,
    judge_predictions,
    load_jsonl,
    norm_text,
)
from g2p_validator import G2PValidator, safe_s2t
from llm_client import JUDGE_MODELS, FailoverCaller
from v2_2_utils import BartOnnxRunnerV22, HybridCantonesePipelineV22

_v21_pipe_mod = importlib.import_module("06_hybrid_pipeline_and_eval_v2_1")
bucket_metrics_with_judge = _v21_pipe_mod.bucket_metrics_with_judge


async def cached_judge(
    caller: FailoverCaller,
    pos_items: list[dict[str, Any]],
    pos_preds: list[str],
    tag: str,
    cache_dir: Path,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    cache_path = cache_dir / f"{tag}.json"
    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) == len(pos_items):
            print(f"  [Judge cache hit] {tag} ({len(cached)} items)", flush=True)
            return cached
    verdicts = await judge_predictions(caller.client, pos_items, pos_preds, tag, sem=caller.sem)
    assert len(verdicts) == len(pos_items), f"Verdict length mismatch for {tag}: {len(verdicts)} vs {len(pos_items)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(verdicts, ensure_ascii=False, indent=2), encoding="utf-8")
    return verdicts


def evaluate_gates(
    hybrid_eval: dict[str, Any],
    lat_eval: dict[str, Any],
) -> dict[str, Any]:
    em = hybrid_eval["eval_mini"]
    te = hybrid_eval["test_1000"]
    l2_p50 = lat_eval["l2_cpu_4t_eval_mini"]["total_p50_ms"]
    hyb_em_p50 = lat_eval["hybrid_cpu_4t_eval_mini"]["total_p50_ms"]
    hyb_te_p50 = lat_eval["hybrid_cpu_4t_test200"]["total_p50_ms"]

    gates = {
        "eval_mini_pos_ge_92": em["pos_judge_acceptable_pct"] >= 92.0,
        "eval_mini_neg_ge_98": em["neg_preservation_pct"] >= 98.0,
        "test_neg_ge_98": te["neg_preservation_pct"] >= 98.0,
        "simp_leak_zero": em["simplified_leak_count"] == 0 and te["simplified_leak_count"] == 0,
        "g2p_fail_zero": em["g2p_fail_count"] == 0 and te["g2p_fail_count"] == 0,
        "l2_cpu4t_p50_lt_75": l2_p50 < 75.0,
        "hybrid_cpu4t_p50_lt_35": hyb_em_p50 < 35.0 and hyb_te_p50 < 35.0,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def collect_fail_records(
    items: list[dict[str, Any]],
    preds: list[str],
    pos_idx: list[int],
    verdicts: list[dict[str, Any]],
    stages: list[str] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    jmap = {pos_idx[k]: verdicts[k] for k in range(len(pos_idx))}
    fails = []
    for i, it in enumerate(items):
        if it["should_rewrite"]:
            ok = bool(jmap[i]["acceptable"])
        else:
            inp = it.get("input") or it.get("src")
            ok = norm_text(preds[i]) == norm_text(inp)
        if not ok:
            rec: dict[str, Any] = {
                "id": it["id"],
                "should_rewrite": it["should_rewrite"],
                "in": it.get("input") or it.get("orig_src") or it["src"],
                "pred": preds[i],
                "ref": it.get("reference") or it.get("tgt"),
            }
            if it["should_rewrite"]:
                rec["judge_note"] = jmap[i].get("note", "")
            if stages is not None:
                rec["stage"] = stages[i]
            fails.append(rec)
    return jmap, fails


def run_bart_track(
    arch: str,
    eval_mini: list[dict[str, Any]],
    test_v21: list[dict[str, Any]],
) -> dict[str, Any]:
    ckpt_dir = V2_DIR / "checkpoints" / f"bart_large_{arch}_v2_2_sft_best"
    export_root = V2_DIR / "exports" / f"bart_large_{arch}_v2_2"
    dyn_dir = export_root / "onnx_int8_dynamic"
    export_meta = json.loads((export_root / "export_meta.json").read_text(encoding="utf-8"))
    train_log = json.loads((V2_DIR / "logs" / f"bart_large_{arch}_v2_2_train_log.json").read_text(encoding="utf-8"))

    print(f"\n[Track BART-large-{arch} INT8] Running Bare + Hybrid inference & quiescent CPU latency...", flush=True)
    runner_4t = BartOnnxRunnerV22(dyn_dir, ckpt_dir, threads=4, no_repeat_ngram_size=3)
    runner_1t = BartOnnxRunnerV22(dyn_dir, ckpt_dir, threads=1, no_repeat_ngram_size=3)

    bare_em_preds = [safe_s2t(runner_4t.infer(safe_s2t(it["input"]))[0]) for it in eval_mini]
    bare_test_preds = [safe_s2t(runner_4t.infer(it["src"])[0]) for it in test_v21]

    hyb_em_pipe = HybridCantonesePipelineV22(runner=runner_4t)
    hyb_em_res = [hyb_em_pipe.run_single(it["input"]) for it in eval_mini]
    hyb_em_preds = [r[0] for r in hyb_em_res]
    hyb_em_stages_list = [r[1] for r in hyb_em_res]
    hyb_em_stages = dict(Counter(hyb_em_stages_list))

    hyb_test_pipe = HybridCantonesePipelineV22(runner=runner_4t)
    hyb_test_res = [hyb_test_pipe.run_single(it.get("orig_src", it["src"])) for it in test_v21]
    hyb_test_preds = [r[0] for r in hyb_test_res]
    hyb_test_stages_list = [r[1] for r in hyb_test_res]
    hyb_test_stages = dict(Counter(hyb_test_stages_list))

    # Quiescent CPU Latency (10 warmup + 65 eval_mini + 200 Test)
    hyb_4t = HybridCantonesePipelineV22(runner=runner_4t)
    hyb_1t = HybridCantonesePipelineV22(runner=runner_1t)
    bench_em_inputs = [it["input"] for it in eval_mini]
    bench_test_inputs = [it.get("orig_src", it["src"]) for it in test_v21[:200]]

    for q in bench_em_inputs[:10]:
        runner_4t.infer(safe_s2t(q))
        runner_1t.infer(safe_s2t(q))
        hyb_4t.run_single(q)
        hyb_1t.run_single(q)

    l2_em_4t = [runner_4t.infer(safe_s2t(q))[1:] for q in bench_em_inputs]
    l2_em_1t = [runner_1t.infer(safe_s2t(q))[1:] for q in bench_em_inputs]
    hyb_em_4t = [hyb_4t.run_single(q)[2:] for q in bench_em_inputs]
    hyb_test_4t = [hyb_4t.run_single(q)[2:] for q in bench_test_inputs]

    l01_ms = [r[3] for r in hyb_test_res if r[1] != "localModel"]
    p50_l01 = round(statistics.median(l01_ms), 3) if l01_ms else 0.05

    return {
        "arch": f"bart_large_{arch}",
        "disk_mb": export_meta["dynamic_int8_mb"],
        "params": train_log["params"],
        "train_best_val_loss": train_log["best_val_loss"],
        "train_time_min": round(train_log["train_time_sec"] / 60.0, 1),
        "fp32_vs_int8_eval_mini": {
            "fp32": export_meta["fp32_eval"],
            "dynamic_int8": export_meta["dynamic_int8_eval"],
        },
        "bare_em_preds": bare_em_preds,
        "bare_test_preds": bare_test_preds,
        "hyb_em_preds": hyb_em_preds,
        "hyb_em_stages": hyb_em_stages,
        "hyb_em_stage_per_item": hyb_em_stages_list,
        "hyb_em_polarity_triggers": hyb_em_pipe.polarity_triggers,
        "hyb_test_preds": hyb_test_preds,
        "hyb_test_stages": hyb_test_stages,
        "hyb_test_stage_per_item": hyb_test_stages_list,
        "hyb_test_polarity_triggers": hyb_test_pipe.polarity_triggers,
        "latency": {
            "l2_cpu_4t_eval_mini": bench_summary(l2_em_4t),
            "l2_cpu_1t_eval_mini": bench_summary(l2_em_1t),
            "hybrid_cpu_4t_eval_mini": bench_summary(hyb_em_4t),
            "hybrid_cpu_4t_test200": bench_summary(hyb_test_4t),
            "l0_l1_hit_p50_ms": p50_l01,
            "l2_only_mean_ms": round(statistics.mean(r[1] for r in l2_em_4t), 2),
        },
    }


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    validator = G2PValidator()
    caller = FailoverCaller(JUDGE_MODELS, max_concurrency=8)
    cache_dir = V2_2_DIR / "judge_cache"
    use_cache = not args.no_cache

    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_v21 = load_jsonl(DATA_V21_DIR / "test.jsonl")
    em_pos_items = [it for it in eval_mini if it["should_rewrite"]]
    em_pos_idx = [i for i, it in enumerate(eval_mini) if it["should_rewrite"]]
    test_pos_items = [it for it in test_v21 if it["should_rewrite"]]
    test_pos_idx = [i for i, it in enumerate(test_v21) if it["should_rewrite"]]

    v21_res = json.loads((V2_1_DIR / "v2_1_eval_results.json").read_text(encoding="utf-8"))
    t5_preds = json.loads((V2_2_DIR / "t5gemma2_bf16_preds.json").read_text(encoding="utf-8"))
    t5_log = json.loads((V2_DIR / "logs" / "t5gemma2_270m_v2_2_train_log.json").read_text(encoding="utf-8"))

    # Run ONNX inference & quiescent CPU latency for both BART-large architectures
    bart8 = run_bart_track("8e4d", eval_mini, test_v21)
    bart12 = run_bart_track("12e4d", eval_mini, test_v21)

    t5_bare_em = t5_preds["eval_mini"]["bare_preds"]
    t5_hyb_em = t5_preds["eval_mini"]["hybrid_preds"]
    t5_bare_test = t5_preds["test_1000"]["bare_preds"]
    t5_hyb_test = t5_preds["test_1000"]["hybrid_preds"]

    # Run LLM-as-Judge sequentially or bounded-concurrently with cache
    print("\nRunning qwen3.8-max LLM-as-Judge across all 3 V2.2 tracks (Bare + Full Hybrid)...", flush=True)
    verdicts_map: dict[str, list[dict[str, Any]]] = {}
    judge_jobs = [
        ("bart8e4d_bare_em", em_pos_items, [bart8["bare_em_preds"][i] for i in em_pos_idx]),
        ("bart8e4d_hyb_em", em_pos_items, [bart8["hyb_em_preds"][i] for i in em_pos_idx]),
        ("bart12e4d_bare_em", em_pos_items, [bart12["bare_em_preds"][i] for i in em_pos_idx]),
        ("bart12e4d_hyb_em", em_pos_items, [bart12["hyb_em_preds"][i] for i in em_pos_idx]),
        ("t5gemma2_bare_em", em_pos_items, [t5_bare_em[i] for i in em_pos_idx]),
        ("t5gemma2_hyb_em", em_pos_items, [t5_hyb_em[i] for i in em_pos_idx]),
        ("bart8e4d_bare_test", test_pos_items, [bart8["bare_test_preds"][i] for i in test_pos_idx]),
        ("bart8e4d_hyb_test", test_pos_items, [bart8["hyb_test_preds"][i] for i in test_pos_idx]),
        ("bart12e4d_bare_test", test_pos_items, [bart12["bare_test_preds"][i] for i in test_pos_idx]),
        ("bart12e4d_hyb_test", test_pos_items, [bart12["hyb_test_preds"][i] for i in test_pos_idx]),
        ("t5gemma2_bare_test", test_pos_items, [t5_bare_test[i] for i in test_pos_idx]),
        ("t5gemma2_hyb_test", test_pos_items, [t5_hyb_test[i] for i in test_pos_idx]),
    ]
    for tag, jitems, jpreds in judge_jobs:
        verdicts_map[tag] = await cached_judge(caller, jitems, jpreds, tag, cache_dir, use_cache=use_cache)

    def pack_track(
        name: str,
        bare_em: list[str],
        hyb_em: list[str],
        hyb_em_stages_map: dict[str, int],
        hyb_em_stages_list: list[str],
        hyb_em_pol: list[dict[str, Any]],
        bare_test: list[str],
        hyb_test: list[str],
        hyb_test_stages_map: dict[str, int],
        hyb_test_stages_list: list[str],
        hyb_test_pol: list[dict[str, Any]],
        prefix: str,
    ) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
        _, bare_em_fails = collect_fail_records(eval_mini, bare_em, em_pos_idx, verdicts_map[f"{prefix}_bare_em"])
        hyb_em_jmap, hyb_em_fails = collect_fail_records(eval_mini, hyb_em, em_pos_idx, verdicts_map[f"{prefix}_hyb_em"], hyb_em_stages_list)
        hyb_te_jmap, _ = collect_fail_records(test_v21, hyb_test, test_pos_idx, verdicts_map[f"{prefix}_hyb_test"], hyb_test_stages_list)

        bare_block = {
            "eval_mini": compute_metrics(eval_mini, bare_em, validator, verdicts_map[f"{prefix}_bare_em"]),
            "test_1000": compute_metrics(test_v21, bare_test, validator, verdicts_map[f"{prefix}_bare_test"]),
            "test_buckets": bucket_metrics_with_judge(test_v21, bare_test, verdicts_map[f"{prefix}_bare_test"], validator),
            "eval_mini_fail_count": len(bare_em_fails),
            "eval_mini_fails": bare_em_fails,
        }
        hyb_block = {
            "eval_mini": compute_metrics(eval_mini, hyb_em, validator, verdicts_map[f"{prefix}_hyb_em"]),
            "eval_mini_stages": hyb_em_stages_map,
            "test_1000": compute_metrics(test_v21, hyb_test, validator, verdicts_map[f"{prefix}_hyb_test"]),
            "test_stages": hyb_test_stages_map,
            "test_buckets": bucket_metrics_with_judge(test_v21, hyb_test, verdicts_map[f"{prefix}_hyb_test"], validator),
            "eval_mini_fail_count": len(hyb_em_fails),
            "eval_mini_fails": hyb_em_fails,
            "polarity_guard_audit": {
                "eval_mini_triggers": len(hyb_em_pol),
                "eval_mini_examples": hyb_em_pol[:10],
                "test_triggers": len(hyb_test_pol),
                "test_examples": hyb_test_pol[:15],
            },
        }
        return {"bare": bare_block, "full_hybrid": hyb_block}, hyb_em_jmap, hyb_te_jmap

    b8_packed, b8_em_jmap, b8_te_jmap = pack_track(
        "bart_large_8e4d",
        bart8["bare_em_preds"], bart8["hyb_em_preds"], bart8["hyb_em_stages"], bart8["hyb_em_stage_per_item"], bart8["hyb_em_polarity_triggers"],
        bart8["bare_test_preds"], bart8["hyb_test_preds"], bart8["hyb_test_stages"], bart8["hyb_test_stage_per_item"], bart8["hyb_test_polarity_triggers"],
        "bart8e4d",
    )
    b12_packed, b12_em_jmap, b12_te_jmap = pack_track(
        "bart_large_12e4d",
        bart12["bare_em_preds"], bart12["hyb_em_preds"], bart12["hyb_em_stages"], bart12["hyb_em_stage_per_item"], bart12["hyb_em_polarity_triggers"],
        bart12["bare_test_preds"], bart12["hyb_test_preds"], bart12["hyb_test_stages"], bart12["hyb_test_stage_per_item"], bart12["hyb_test_polarity_triggers"],
        "bart12e4d",
    )
    t5_packed, t5_em_jmap, t5_te_jmap = pack_track(
        "t5gemma2_270m_bf16",
        t5_bare_em, t5_hyb_em, t5_preds["eval_mini"]["hybrid_stages"], t5_preds["eval_mini"]["hybrid_stage_per_item"], t5_preds["eval_mini"]["polarity_triggers"],
        t5_bare_test, t5_hyb_test, t5_preds["test_1000"]["hybrid_stages"], t5_preds["test_1000"]["hybrid_stage_per_item"], t5_preds["test_1000"]["polarity_triggers"],
        "t5gemma2",
    )

    # Audit V2.1's 9 failed eval_mini items
    v21_fails_list = v21_res["v21_full_hybrid"]["eval_mini_fails"]
    em_id_to_idx = {it["id"]: idx for idx, it in enumerate(eval_mini)}
    v21_9fails_audit = []
    for f in v21_fails_list:
        ei = em_id_to_idx[f["id"]]
        v21_9fails_audit.append({
            "id": f["id"],
            "in": f["in"],
            "ref": f["ref"],
            "v21_pred": f["pred"],
            "bart8e4d_hyb_pred": bart8["hyb_em_preds"][ei],
            "bart8e4d_ok": b8_em_jmap[ei]["acceptable"] if eval_mini[ei]["should_rewrite"] else False,
            "bart12e4d_hyb_pred": bart12["hyb_em_preds"][ei],
            "bart12e4d_ok": b12_em_jmap[ei]["acceptable"] if eval_mini[ei]["should_rewrite"] else False,
            "t5gemma2_hyb_pred": t5_hyb_em[ei],
            "t5gemma2_ok": t5_em_jmap[ei]["acceptable"] if eval_mini[ei]["should_rewrite"] else False,
        })

    # 18 Complex Inversion Comparison (same IDs from V2.1)
    test_id_to_idx = {it["id"]: idx for idx, it in enumerate(test_v21)}
    inv18_audit = []
    for c in v21_res["inversion_18_comparison"]:
        ti = test_id_to_idx[c["id"]]
        inv18_audit.append({
            "id": c["id"],
            "src": c["src"],
            "ref": c["ref"],
            "v20_ok": c["v20_bart_6e3d_ok"],
            "v21_hybrid_pred": c["v21_hybrid_pred"],
            "v21_hybrid_ok": c["v21_hybrid_ok"],
            "bart8e4d_hyb_pred": bart8["hyb_test_preds"][ti],
            "bart8e4d_hyb_ok": b8_te_jmap[ti]["acceptable"],
            "bart12e4d_hyb_pred": bart12["hyb_test_preds"][ti],
            "bart12e4d_hyb_ok": b12_te_jmap[ti]["acceptable"],
            "t5gemma2_hyb_pred": t5_hyb_test[ti],
            "t5gemma2_hyb_ok": t5_te_jmap[ti]["acceptable"],
        })

    gates_8e4d = evaluate_gates(b8_packed["full_hybrid"], bart8["latency"])
    gates_12e4d = evaluate_gates(b12_packed["full_hybrid"], bart12["latency"])

    best_bart_em = max(
        b8_packed["full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
        b12_packed["full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
    )
    t5_em = t5_packed["full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"]
    t5_delta_vs_bart = round(t5_em - best_bart_em, 2)

    results = {
        "v21_baseline_full_hybrid": {
            "disk_mb": v21_res["v21_bare_bart_6e3d"]["disk_mb"],
            "eval_mini": v21_res["v21_full_hybrid"]["eval_mini"],
            "test_1000": v21_res["v21_full_hybrid"]["test_1000"],
            "test_buckets": v21_res["v21_full_hybrid"]["test_buckets"],
            "latency": v21_res["latency"],
        },
        "v22_bart_large_8e4d_int8": {
            "disk_mb": bart8["disk_mb"],
            "params": bart8["params"],
            "train_best_val_loss": bart8["train_best_val_loss"],
            "train_time_min": bart8["train_time_min"],
            "fp32_vs_int8_eval_mini": bart8["fp32_vs_int8_eval_mini"],
            **b8_packed,
            "latency": bart8["latency"],
            "acceptance_gates": gates_8e4d,
        },
        "v22_bart_large_12e4d_int8": {
            "disk_mb": bart12["disk_mb"],
            "params": bart12["params"],
            "train_best_val_loss": bart12["train_best_val_loss"],
            "train_time_min": bart12["train_time_min"],
            "fp32_vs_int8_eval_mini": bart12["fp32_vs_int8_eval_mini"],
            **b12_packed,
            "latency": bart12["latency"],
            "acceptance_gates": gates_12e4d,
        },
        "v22_t5gemma2_270m_bf16": {
            "precision": "bfloat16_unquantized",
            "params": t5_preds["params"],
            "train_best_val_loss": t5_log["best_val_loss"],
            "train_time_min": round(t5_log["train_time_sec"] / 60.0, 1),
            "peak_vram_gb": t5_log["peak_vram_gb"],
            **t5_packed,
            "latency_gpu_bf16": {
                "l2_gpu_bf16_eval_mini": t5_preds["eval_mini"]["l2_gpu_bf16_lat"],
                "hybrid_gpu_bf16_eval_mini": t5_preds["eval_mini"]["hybrid_gpu_bf16_lat"],
                "hybrid_gpu_bf16_test1000": t5_preds["test_1000"]["hybrid_gpu_bf16_lat"],
            },
            "stage_gate_vs_best_bart_em_pts": t5_delta_vs_bart,
            "clears_stage_gate_ge_4pts": t5_delta_vs_bart >= 4.0,
        },
        "v21_9_failed_eval_mini_audit": v21_9fails_audit,
        "inversion_18_comparison": inv18_audit,
    }

    out_path = V2_2_DIR / "v2_2_eval_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== V2.2 Unified Evaluation Saved to {out_path} ===", flush=True)
    summary_print = {
        "v21_hybrid": {
            "em_pos": results["v21_baseline_full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
            "test_pos": results["v21_baseline_full_hybrid"]["test_1000"]["pos_judge_acceptable_pct"],
            "inv112": results["v21_baseline_full_hybrid"]["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
        },
        "bart_large_8e4d_int8": {
            "mb": bart8["disk_mb"],
            "bare_em_pos": b8_packed["bare"]["eval_mini"]["pos_judge_acceptable_pct"],
            "hyb_em_pos": b8_packed["full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
            "hyb_em_neg": b8_packed["full_hybrid"]["eval_mini"]["neg_preservation_pct"],
            "hyb_test_pos": b8_packed["full_hybrid"]["test_1000"]["pos_judge_acceptable_pct"],
            "hyb_test_neg": b8_packed["full_hybrid"]["test_1000"]["neg_preservation_pct"],
            "inv112": b8_packed["full_hybrid"]["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
            "l2_cpu4t_p50_ms": bart8["latency"]["l2_cpu_4t_eval_mini"]["total_p50_ms"],
            "hyb_cpu4t_p50_ms": bart8["latency"]["hybrid_cpu_4t_eval_mini"]["total_p50_ms"],
            "gates_passed": gates_8e4d["all_passed"],
        },
        "bart_large_12e4d_int8": {
            "mb": bart12["disk_mb"],
            "bare_em_pos": b12_packed["bare"]["eval_mini"]["pos_judge_acceptable_pct"],
            "hyb_em_pos": b12_packed["full_hybrid"]["eval_mini"]["pos_judge_acceptable_pct"],
            "hyb_em_neg": b12_packed["full_hybrid"]["eval_mini"]["neg_preservation_pct"],
            "hyb_test_pos": b12_packed["full_hybrid"]["test_1000"]["pos_judge_acceptable_pct"],
            "hyb_test_neg": b12_packed["full_hybrid"]["test_1000"]["neg_preservation_pct"],
            "inv112": b12_packed["full_hybrid"]["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
            "l2_cpu4t_p50_ms": bart12["latency"]["l2_cpu_4t_eval_mini"]["total_p50_ms"],
            "hyb_cpu4t_p50_ms": bart12["latency"]["hybrid_cpu_4t_eval_mini"]["total_p50_ms"],
            "gates_passed": gates_12e4d["all_passed"],
        },
        "t5gemma2_270m_bf16": {
            "bare_em_pos": t5_packed["bare"]["eval_mini"]["pos_judge_acceptable_pct"],
            "hyb_em_pos": t5_em,
            "hyb_em_neg": t5_packed["full_hybrid"]["eval_mini"]["neg_preservation_pct"],
            "hyb_test_pos": t5_packed["full_hybrid"]["test_1000"]["pos_judge_acceptable_pct"],
            "hyb_test_neg": t5_packed["full_hybrid"]["test_1000"]["neg_preservation_pct"],
            "inv112": t5_packed["full_hybrid"]["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
            "delta_vs_best_bart_em": t5_delta_vs_bart,
            "clears_4pt_gate": t5_delta_vs_bart >= 4.0,
        },
    }
    print(json.dumps(summary_print, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
