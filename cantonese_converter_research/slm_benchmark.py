#!/usr/bin/env python3
"""Local Ollama Zero-Shot & Few-Shot Benchmark for Sub-1B SLMs.

Selects a deterministic 15-item stratified subset from eval_mini.jsonl
(10 rewrite items + 5 negative preservation items) and benchmarks each model
in zero-shot and 4-shot modes via streaming Ollama /api/chat.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
EVAL_PATH = BASE_DIR / "eval_mini.jsonl"
OUT_JSON = BASE_DIR / "slm_benchmark_results.json"
OUT_MD = BASE_DIR / "slm_benchmark_summary.md"

OLLAMA_BASE = "http://127.0.0.1:11434"

SUBSET_IDS = [
    # 10 positive rewrite items (3 dining, 3 transport, 2 shopping, 2 daily)
    "pos_001", "pos_002", "pos_003",
    "pos_016", "pos_018", "pos_025",
    "pos_028", "pos_032",
    "pos_038", "pos_044",
    # 5 negative preservation items (3 dish, 1 entity, 1 already Cantonese)
    "neg_001", "neg_002", "neg_004",
    "neg_009",
    "neg_013",
]

SYSTEM_PROMPT = (
    "你是香港粵語口語轉換器。將輸入的書面語或普通話短句改寫成地道香港粵語口語"
    "（使用香港繁體正字，如嘅、咗、喺、唔、冇、邊、點、乜、咁、拎走、埋單等）。"
    "若輸入已經是地道粵語、香港菜名（如乾炒牛河）或專有名詞地名，請原樣保留，切勿改寫或翻譯。"
    "只輸出轉換後的句子本身，不要任何解釋、引號或補充。"
)

FEW_SHOT_EXAMPLES = [
    ("這個多少錢", "呢個幾多錢"),
    ("不要辣，幫我打包", "唔要辣，幫我拎走"),
    ("請問洗手間在哪裡", "唔該請問廁所喺邊度"),
    ("乾炒牛河", "乾炒牛河"),
]

SIMPLIFIED_MARKER_RE = re.compile(r"[这车门问吗说买单没哪边点么个钱帮热汤饭面]")
PUNCT_STRIP_CHARS = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；："


def http_get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model_sizes(models: list[str]) -> dict[str, float]:
    tags = http_get_json(f"{OLLAMA_BASE}/api/tags")
    sizes: dict[str, float] = {}
    for m in tags.get("models", []):
        name = m.get("name", "")
        size_mb = round(m.get("size", 0) / (1024 * 1024), 2)
        sizes[name] = size_mb
        if ":" in name and name.endswith(":latest"):
            sizes[name.split(":")[0]] = size_mb
    return {m: sizes.get(m, -1.0) for m in models}


def build_messages(input_text: str, mode: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "few_shot":
        for src, tgt in FEW_SHOT_EXAMPLES:
            msgs.append({"role": "user", "content": src})
            msgs.append({"role": "assistant", "content": tgt})
    msgs.append({"role": "user", "content": input_text})
    return msgs


def stream_chat(
    model: str,
    messages: list[dict[str, str]],
    num_predict: int = 48,
    use_think_flag: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.0,
            "num_predict": num_predict,
        },
    }
    if use_think_flag:
        payload["think"] = False

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    final_meta: dict[str, Any] = {}

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                c = msg.get("content", "")
                th = msg.get("thinking", "")
                if th:
                    thinking_parts.append(th)
                if c:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    content_parts.append(c)
                if chunk.get("done"):
                    final_meta = chunk
                    break
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        if use_think_flag and err.code == 400 and "think" in body.lower():
            return stream_chat(model, messages, num_predict=num_predict, use_think_flag=False)
        raise RuntimeError(f"HTTP {err.code} from Ollama for {model}: {body}") from err

    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms

    eval_count = int(final_meta.get("eval_count", 0) or 0)
    eval_dur_ns = int(final_meta.get("eval_duration", 0) or 0)
    prompt_eval_count = int(final_meta.get("prompt_eval_count", 0) or 0)
    prompt_eval_dur_ns = int(final_meta.get("prompt_eval_duration", 0) or 0)
    load_dur_ns = int(final_meta.get("load_duration", 0) or 0)

    decode_tok_s = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 0.0

    return {
        "raw_output": "".join(content_parts),
        "thinking_output": "".join(thinking_parts),
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "load_duration_ms": round(load_dur_ns / 1e6, 2),
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_duration_ms": round(prompt_eval_dur_ns / 1e6, 2),
        "eval_count": eval_count,
        "eval_duration_ms": round(eval_dur_ns / 1e6, 2),
        "decode_tok_s": round(decode_tok_s, 2),
    }


def evaluate_prediction(item: dict[str, Any], raw_output: str, thinking_output: str) -> dict[str, Any]:
    pred_clean = raw_output.strip().strip(" \t\r\n\"'「」『』")
    pred_norm = pred_clean.strip(PUNCT_STRIP_CHARS)
    ref_norm = item["reference"].strip(PUNCT_STRIP_CHARS)
    variants_norm = {v.strip(PUNCT_STRIP_CHARS) for v in item.get("acceptable_variants", [])}
    variants_norm.add(ref_norm)

    exact_ref_match = pred_norm == ref_norm
    acceptable_match = pred_norm in variants_norm

    if item["should_rewrite"]:
        preserved_neg = None
        over_rewritten = False
    else:
        input_norm = item["input"].strip(PUNCT_STRIP_CHARS)
        preserved_neg = pred_norm == input_norm
        over_rewritten = not preserved_neg

    has_think_leak = ("<think>" in raw_output) or bool(thinking_output.strip())
    has_explanation = ("\n" in pred_clean) or (len(pred_clean) > len(item["input"]) * 2 + 8)
    has_simplified = bool(SIMPLIFIED_MARKER_RE.search(pred_clean)) and (
        not item["should_rewrite"] or pred_clean != item["reference"]
    )

    notes: list[str] = []
    if has_think_leak:
        notes.append("think_leak")
    if has_explanation:
        notes.append("verbose_or_newline")
    if over_rewritten:
        notes.append("over_rewritten")
    if has_simplified:
        notes.append("simplified_chars")
    if item["should_rewrite"] and pred_norm == item["input"].strip(PUNCT_STRIP_CHARS):
        notes.append("unchanged_copy")

    return {
        "pred_clean": pred_clean,
        "exact_ref_match": exact_ref_match,
        "acceptable_match": acceptable_match,
        "preserved_neg": preserved_neg,
        "has_think_leak": has_think_leak,
        "has_explanation": has_explanation,
        "has_simplified": has_simplified,
        "over_rewritten": over_rewritten,
        "notes": notes,
    }


def summarize_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in records if r["should_rewrite"]]
    neg = [r for r in records if not r["should_rewrite"]]

    ttfts = [r["ttft_ms"] for r in records]
    totals = [r["total_ms"] for r in records]
    prompt_ms = [r["prompt_eval_duration_ms"] for r in records]
    tok_s = [r["decode_tok_s"] for r in records if r["decode_tok_s"] > 0]
    eval_cnts = [r["eval_count"] for r in records]

    return {
        "total_samples": len(records),
        "positive_acceptable_match_count": sum(1 for r in pos if r["eval"]["acceptable_match"]),
        "positive_acceptable_match_pct": round(100.0 * sum(1 for r in pos if r["eval"]["acceptable_match"]) / max(len(pos), 1), 1),
        "positive_exact_ref_count": sum(1 for r in pos if r["eval"]["exact_ref_match"]),
        "negative_preserved_count": sum(1 for r in neg if r["eval"]["preserved_neg"]),
        "negative_preserved_pct": round(100.0 * sum(1 for r in neg if r["eval"]["preserved_neg"]) / max(len(neg), 1), 1),
        "think_leak_count": sum(1 for r in records if r["eval"]["has_think_leak"]),
        "mean_ttft_ms": round(statistics.mean(ttfts), 2),
        "median_ttft_ms": round(statistics.median(ttfts), 2),
        "mean_total_ms": round(statistics.mean(totals), 2),
        "median_total_ms": round(statistics.median(totals), 2),
        "mean_prompt_eval_ms": round(statistics.mean(prompt_ms), 2),
        "mean_decode_tok_s": round(statistics.mean(tok_s), 2) if tok_s else 0.0,
        "mean_eval_tokens": round(statistics.mean(eval_cnts), 2),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 本地 Sub-1B SLM Zero-Shot / Few-Shot 實測基準結果",
        "",
        f"- 測試環境：本地桌面端 Ollama (`temperature=0.0`, `num_predict=48`, `think=false`)",
        f"- 測試樣本：15 條分層抽樣（10 條需改寫 + 5 條負樣本原樣保留，來自 `eval_mini.jsonl`）",
        "",
        "## 匯總指標對比表",
        "",
        "| 模型 | 磁碟體積 (MB) | 模式 | 正樣本匹配率 | 負樣本保留率 | 平均 TTFT (ms) | 平均總延遲 (ms) | 平均生成速度 (tok/s) | 平均輸出 Tokens | `<think>` 洩漏 |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m_res in payload["models"]:
        model = m_res["model"]
        size_mb = m_res["disk_size_mb"]
        for mode_name in ("zero_shot", "few_shot"):
            s = m_res["summaries"][mode_name]
            lines.append(
                f"| `{model}` | {size_mb:.1f} | `{mode_name}` | "
                f"{s['positive_acceptable_match_count']}/10 ({s['positive_acceptable_match_pct']}%) | "
                f"{s['negative_preserved_count']}/5 ({s['negative_preserved_pct']}%) | "
                f"{s['mean_ttft_ms']:.1f} | {s['mean_total_ms']:.1f} | "
                f"{s['mean_decode_tok_s']:.1f} | {s['mean_eval_tokens']:.1f} | {s['think_leak_count']} |"
            )

    lines.extend(["", "## 逐樣本輸出明細", ""])
    for m_res in payload["models"]:
        model = m_res["model"]
        lines.append(f"### `{model}` ({m_res['disk_size_mb']:.1f} MB)")
        for mode_name in ("zero_shot", "few_shot"):
            lines.append(f"#### 模式：`{mode_name}`")
            lines.append("")
            lines.append("| ID | 類型 | 輸入 | 期望輸出 | 模型輸出 | 匹配/保留 | 延遲 (ms) | 速度 (tok/s) | 異常標記 |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |")
            for r in m_res["records"][mode_name]:
                ok = r["eval"]["acceptable_match"] if r["should_rewrite"] else r["eval"]["preserved_neg"]
                flag = "PASS" if ok else "FAIL"
                out_esc = r["eval"]["pred_clean"].replace("|", "\\|").replace("\n", " ↵ ")
                notes = ", ".join(r["eval"]["notes"]) if r["eval"]["notes"] else "-"
                lines.append(
                    f"| {r['id']} | {r['category']} | {r['input']} | {r['reference']} | {out_esc} | {flag} | {r['total_ms']:.1f} | {r['decode_tok_s']:.1f} | {notes} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma3:270m", "qwen3:0.6b"],
        help="Ollama model tags to benchmark",
    )
    args = parser.parse_args()

    rows_by_id = {
        r["id"]: r
        for r in (json.loads(l) for l in EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    subset = [rows_by_id[sid] for sid in SUBSET_IDS]
    sizes = get_model_sizes(args.models)
    print("Model sizes (MB):", sizes, flush=True)

    model_results: list[dict[str, Any]] = []

    for model in args.models:
        print(f"\n=== Benchmarking {model} ({sizes.get(model, -1)} MB) ===", flush=True)
        # Warm-up 1 request to exclude model cold load from benchmark timings
        warm_msgs = build_messages("你好", "zero_shot")
        warm = stream_chat(model, warm_msgs, num_predict=8, use_think_flag=("qwen3" in model.lower() or "hunyuan" in model.lower()))
        print(f"Warm-up done in {warm['total_ms']:.1f} ms (load={warm['load_duration_ms']:.1f} ms)", flush=True)

        records_by_mode: dict[str, list[dict[str, Any]]] = {}
        summaries_by_mode: dict[str, dict[str, Any]] = {}

        for mode in ("zero_shot", "few_shot"):
            print(f"  Mode: {mode} ...", flush=True)
            mode_records: list[dict[str, Any]] = []
            for item in subset:
                msgs = build_messages(item["input"], mode)
                res = stream_chat(
                    model,
                    msgs,
                    num_predict=48,
                    use_think_flag=("qwen3" in model.lower() or "hunyuan" in model.lower()),
                )
                ev = evaluate_prediction(item, res["raw_output"], res["thinking_output"])
                rec = {
                    "id": item["id"],
                    "category": item["category"],
                    "should_rewrite": item["should_rewrite"],
                    "input": item["input"],
                    "reference": item["reference"],
                    **res,
                    "eval": ev,
                }
                mode_records.append(rec)
                status = "OK" if (ev["acceptable_match"] if item["should_rewrite"] else ev["preserved_neg"]) else "MISS"
                print(
                    f"    [{item['id']}] {status} | {item['input']} -> {ev['pred_clean']} "
                    f"({res['total_ms']:.1f} ms, {res['decode_tok_s']:.1f} tok/s)",
                    flush=True,
                )
            records_by_mode[mode] = mode_records
            summaries_by_mode[mode] = summarize_mode(mode_records)

        model_results.append({
            "model": model,
            "disk_size_mb": sizes.get(model, -1.0),
            "warmup_ms": warm["total_ms"],
            "warmup_load_ms": warm["load_duration_ms"],
            "summaries": summaries_by_mode,
            "records": records_by_mode,
        })

    payload = {
        "subset_ids": SUBSET_IDS,
        "models": model_results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
