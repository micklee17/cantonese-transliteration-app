#!/usr/bin/env python3
"""Stage 2c / Track 2 (V2.2): Evaluate Quantized T5Gemma-2 ONNX (INT8 & INT4) & Gates.

1. Compares `onnx_int8_dynamic` vs `onnx_int4_rtn` on `eval_mini.jsonl` (65) with
   `HybridCantonesePipelineV22` + `qwen3.8-max` Judge + quiescent CPU 4T & 1T latency
   (L2-only and Full Hybrid on `eval_mini` + 200 `Test` subset).
2. Selects winning quantized ONNX variant and runs full `Bare` + `Full Hybrid` evaluation
   on `data_v2_1/test.jsonl` (1,000) via `qwen3.8-max` Judge (cached in `judge_cache/`),
   `G2PValidator`, `detect_simplified_chars`, Polarity Guard audit, V2.1 9-fail audit,
   18 complex inversions, and all 6 acceptance gates.
3. Saves `v2_2/v2_2_t5gemma2_onnx_eval.json` and merges the quantized Track 2 block into
   `v2_2/v2_2_eval_results.json`.

Usage:
  $env:WSLENV="ALICLOUD_API_KEY/u"
  wsl -d Ubuntu-24.04 -- env HF_HOME=/home/mick/ai/caches/huggingface \
    /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/07_eval_t5gemma2_onnx.py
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

from evaluate_ab_comparison import bench_summary, compute_metrics, judge_predictions, load_jsonl, norm_text
from g2p_validator import G2PValidator, safe_s2t
from llm_client import JUDGE_MODELS, FailoverCaller
from t5gemma2_onnx_runner import T5Gemma2OnnxRunner
from v2_2_utils import HybridCantonesePipelineV22

_v21_pipe_mod = importlib.import_module("06_hybrid_pipeline_and_eval_v2_1")
bucket_metrics_with_judge = _v21_pipe_mod.bucket_metrics_with_judge

_ev22_mod = importlib.import_module("04_eval_v2_2_all_tracks")
cached_judge = _ev22_mod.cached_judge
collect_fail_records = _ev22_mod.collect_fail_records
evaluate_gates = _ev22_mod.evaluate_gates


def bench_variant(
    onnx_dir: Path,
    tok_dir: Path,
    eval_mini: list[dict[str, Any]],
    test_v21: list[dict[str, Any]],
) -> dict[str, Any]:
    runner_4t = T5Gemma2OnnxRunner(onnx_dir, tok_dir, threads=4, no_repeat_ngram_size=3)
    runner_1t = T5Gemma2OnnxRunner(onnx_dir, tok_dir, threads=1, no_repeat_ngram_size=3)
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

    hyb_pipe = HybridCantonesePipelineV22(runner=runner_4t)
    hyb_em_res = [hyb_pipe.run_single(it["input"]) for it in eval_mini]

    return {
        "runner_4t": runner_4t,
        "hyb_em_preds": [r[0] for r in hyb_em_res],
        "hyb_em_stages": dict(Counter(r[1] for r in hyb_em_res)),
        "hyb_em_stage_per_item": [r[1] for r in hyb_em_res],
        "hyb_em_polarity_triggers": hyb_pipe.polarity_triggers,
        "latency": {
            "l2_cpu_4t_eval_mini": bench_summary(l2_em_4t),
            "l2_cpu_1t_eval_mini": bench_summary(l2_em_1t),
            "hybrid_cpu_4t_eval_mini": bench_summary(hyb_em_4t),
            "hybrid_cpu_4t_test200": bench_summary(hyb_test_4t),
            "l2_only_mean_ms": round(statistics.mean(r[1] for r in l2_em_4t), 2),
        },
    }


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["auto", "onnx_int8_dynamic", "onnx_int4_rtn"], default="auto")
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

    tok_dir = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_pruned"
    export_root = V2_DIR / "exports" / "t5gemma2_270m_v2_2"
    export_meta = json.loads((export_root / "export_meta.json").read_text(encoding="utf-8"))
    prune_meta = json.loads((tok_dir / "prune_meta.json").read_text(encoding="utf-8"))

    # 1. Benchmark & Judge BOTH quantized variants on eval_mini
    variants_info: dict[str, Any] = {}
    for vname, mb_key in [("onnx_int8_dynamic", "dynamic_int8_mb"), ("onnx_int4_rtn", "int4_rtn_mb")]:
        odir = export_root / vname
        print(f"\n[Benchmark {vname} ({export_meta[mb_key]} MB)] Running eval_mini Hybrid + quiescent CPU 4T/1T latency...", flush=True)
        bv = bench_variant(odir, tok_dir, eval_mini, test_v21)
        hyb_v = await cached_judge(
            caller, em_pos_items, [bv["hyb_em_preds"][i] for i in em_pos_idx], f"t5g2_{vname}_hyb_em", cache_dir, use_cache=use_cache
        )
        m = compute_metrics(eval_mini, bv["hyb_em_preds"], validator, hyb_v)
        variants_info[vname] = {
            "disk_mb": export_meta[mb_key],
            "eval_mini_metrics": m,
            "hyb_em_verdicts": hyb_v,
            **bv,
        }
        print(
            f"  [{vname}] size={export_meta[mb_key]} MB | em_pos={m['pos_judge_acceptable_pct']}% | em_neg={m['neg_preservation_pct']}% "
            f"| L2_4T_P50={bv['latency']['l2_cpu_4t_eval_mini']['total_p50_ms']} ms | Hyb_EM_P50={bv['latency']['hybrid_cpu_4t_eval_mini']['total_p50_ms']} ms "
            f"| Hyb_T200_P50={bv['latency']['hybrid_cpu_4t_test200']['total_p50_ms']} ms",
            flush=True,
        )

    if args.variant == "auto":
        def score_var(vn: str) -> tuple[Any, ...]:
            info = variants_info[vn]
            m = info["eval_mini_metrics"]
            lat = info["latency"]
            l2_ok = lat["l2_cpu_4t_eval_mini"]["total_p50_ms"] < 75.0
            hyb_ok = lat["hybrid_cpu_4t_eval_mini"]["total_p50_ms"] < 35.0 and lat["hybrid_cpu_4t_test200"]["total_p50_ms"] < 35.0
            em_ok = m["pos_judge_acceptable_pct"] >= 92.0 and m["neg_preservation_pct"] >= 98.0
            return (
                int(em_ok and l2_ok and hyb_ok),
                int(em_ok and l2_ok),
                int(em_ok),
                m["pos_judge_acceptable_pct"],
                -lat["l2_cpu_4t_eval_mini"]["total_p50_ms"],
                -info["disk_mb"],
            )
        chosen = max(variants_info.keys(), key=score_var)
    else:
        chosen = args.variant

    win = variants_info[chosen]
    runner_4t = win["runner_4t"]
    print(f"\n>>> Selected T5Gemma-2 Quantized ONNX Variant: {chosen} ({win['disk_mb']} MB)", flush=True)

    # 2. Full evaluation on eval_mini Bare + test_1000 Bare & Hybrid
    bare_em_preds = [safe_s2t(runner_4t.infer(safe_s2t(it["input"]))[0]) for it in eval_mini]
    bare_test_preds = []
    for idx, it in enumerate(test_v21):
        bare_test_preds.append(safe_s2t(runner_4t.infer(it["src"])[0]))
        if (idx + 1) % 250 == 0:
            print(f"  [Bare ONNX test] {idx + 1}/{len(test_v21)}", flush=True)

    hyb_test_pipe = HybridCantonesePipelineV22(runner=runner_4t)
    hyb_test_res = []
    for idx, it in enumerate(test_v21):
        hyb_test_res.append(hyb_test_pipe.run_single(it.get("orig_src", it["src"])))
        if (idx + 1) % 250 == 0:
            print(f"  [Hybrid ONNX test] {idx + 1}/{len(test_v21)}", flush=True)

    hyb_test_preds = [r[0] for r in hyb_test_res]
    hyb_test_stage_list = [r[1] for r in hyb_test_res]
    hyb_test_stages = dict(Counter(hyb_test_stage_list))
    l01_ms = [r[3] for r in hyb_test_res if r[1] != "localModel"]
    win["latency"]["l0_l1_hit_p50_ms"] = round(statistics.median(l01_ms), 3) if l01_ms else 0.05

    bare_em_v = await cached_judge(caller, em_pos_items, [bare_em_preds[i] for i in em_pos_idx], f"t5g2_{chosen}_bare_em", cache_dir, use_cache=use_cache)
    bare_te_v = await cached_judge(caller, test_pos_items, [bare_test_preds[i] for i in test_pos_idx], f"t5g2_{chosen}_bare_test", cache_dir, use_cache=use_cache)
    hyb_te_v = await cached_judge(caller, test_pos_items, [hyb_test_preds[i] for i in test_pos_idx], f"t5g2_{chosen}_hyb_test", cache_dir, use_cache=use_cache)

    _, bare_em_fails = collect_fail_records(eval_mini, bare_em_preds, em_pos_idx, bare_em_v)
    hyb_em_jmap, hyb_em_fails = collect_fail_records(eval_mini, win["hyb_em_preds"], em_pos_idx, win["hyb_em_verdicts"], win["hyb_em_stage_per_item"])
    hyb_te_jmap, _ = collect_fail_records(test_v21, hyb_test_preds, test_pos_idx, hyb_te_v, hyb_test_stage_list)

    bare_block = {
        "eval_mini": compute_metrics(eval_mini, bare_em_preds, validator, bare_em_v),
        "test_1000": compute_metrics(test_v21, bare_test_preds, validator, bare_te_v),
        "test_buckets": bucket_metrics_with_judge(test_v21, bare_test_preds, bare_te_v, validator),
        "eval_mini_fail_count": len(bare_em_fails),
        "eval_mini_fails": bare_em_fails,
    }
    hyb_block = {
        "eval_mini": win["eval_mini_metrics"],
        "eval_mini_stages": win["hyb_em_stages"],
        "test_1000": compute_metrics(test_v21, hyb_test_preds, validator, hyb_te_v),
        "test_stages": hyb_test_stages,
        "test_buckets": bucket_metrics_with_judge(test_v21, hyb_test_preds, hyb_te_v, validator),
        "eval_mini_fail_count": len(hyb_em_fails),
        "eval_mini_fails": hyb_em_fails,
        "polarity_guard_audit": {
            "eval_mini_triggers": len(win["hyb_em_polarity_triggers"]),
            "eval_mini_examples": win["hyb_em_polarity_triggers"][:10],
            "test_triggers": len(hyb_test_pipe.polarity_triggers),
            "test_examples": hyb_test_pipe.polarity_triggers[:15],
        },
    }
    gates = evaluate_gates(hyb_block, win["latency"])

    ev22_path = V2_2_DIR / "v2_2_eval_results.json"
    ev22 = json.loads(ev22_path.read_text(encoding="utf-8"))

    # Audits
    em_id_to_idx = {it["id"]: idx for idx, it in enumerate(eval_mini)}
    for rec in ev22["v21_9_failed_eval_mini_audit"]:
        ei = em_id_to_idx[rec["id"]]
        rec["t5gemma2_onnx_hyb_pred"] = win["hyb_em_preds"][ei]
        rec["t5gemma2_onnx_ok"] = hyb_em_jmap[ei]["acceptable"] if eval_mini[ei]["should_rewrite"] else False

    test_id_to_idx = {it["id"]: idx for idx, it in enumerate(test_v21)}
    for rec in ev22["inversion_18_comparison"]:
        ti = test_id_to_idx[rec["id"]]
        rec["t5gemma2_onnx_hyb_pred"] = hyb_test_preds[ti]
        rec["t5gemma2_onnx_hyb_ok"] = hyb_te_jmap[ti]["acceptable"]

    onnx_block = {
        "chosen_variant": chosen,
        "disk_mb": win["disk_mb"],
        "prune_meta": {
            "orig_vocab": prune_meta["orig_vocab_size"],
            "pruned_vocab": prune_meta["pruned_vocab_size"],
            "params_before_prune": prune_meta["params_before_prune"],
            "params_after_prune": prune_meta["params_after_prune"],
            "eval_mini_bf16_parity": prune_meta["eval_mini_parity_exact"],
        },
        "quant_comparison_eval_mini": {
            vn: {
                "disk_mb": info["disk_mb"],
                "hyb_eval_mini_pos": info["eval_mini_metrics"]["pos_judge_acceptable_pct"],
                "hyb_eval_mini_neg": info["eval_mini_metrics"]["neg_preservation_pct"],
                "l2_cpu_4t_p50_ms": info["latency"]["l2_cpu_4t_eval_mini"]["total_p50_ms"],
                "hyb_cpu_4t_em_p50_ms": info["latency"]["hybrid_cpu_4t_eval_mini"]["total_p50_ms"],
                "hyb_cpu_4t_t200_p50_ms": info["latency"]["hybrid_cpu_4t_test200"]["total_p50_ms"],
                "l2_cpu_1t_p50_ms": info["latency"]["l2_cpu_1t_eval_mini"]["total_p50_ms"],
            }
            for vn, info in variants_info.items()
        },
        "bare": bare_block,
        "full_hybrid": hyb_block,
        "latency": win["latency"],
        "acceptance_gates": gates,
    }

    (V2_2_DIR / "v2_2_t5gemma2_onnx_eval.json").write_text(json.dumps(onnx_block, ensure_ascii=False, indent=2), encoding="utf-8")
    ev22["v22_t5gemma2_270m_onnx_quantized"] = onnx_block
    ev22_path.write_text(json.dumps(ev22, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Quantized T5Gemma-2 ONNX Evaluation Complete ===", flush=True)
    print(json.dumps({
        "chosen_variant": chosen,
        "disk_mb": win["disk_mb"],
        "bare_em_pos": bare_block["eval_mini"]["pos_judge_acceptable_pct"],
        "hyb_em_pos": hyb_block["eval_mini"]["pos_judge_acceptable_pct"],
        "hyb_em_neg": hyb_block["eval_mini"]["neg_preservation_pct"],
        "hyb_test_pos": hyb_block["test_1000"]["pos_judge_acceptable_pct"],
        "hyb_test_neg": hyb_block["test_1000"]["neg_preservation_pct"],
        "inv112": hyb_block["test_buckets"]["pos_inversion"]["judge_acceptable_pct"],
        "l2_cpu4t_p50_ms": win["latency"]["l2_cpu_4t_eval_mini"]["total_p50_ms"],
        "hyb_em_p50_ms": win["latency"]["hybrid_cpu_4t_eval_mini"]["total_p50_ms"],
        "hyb_test200_p50_ms": win["latency"]["hybrid_cpu_4t_test200"]["total_p50_ms"],
        "gates": gates,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
