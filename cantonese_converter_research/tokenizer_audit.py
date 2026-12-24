#!/usr/bin/env python3
"""Automated Cantonese Tokenizer Audit for Track A (Sub-1B SLMs) and Track B (Seq2Seq).

Evaluates:
1. Core 27 high-frequency HK Cantonese characters
2. Extended 20 colloquial HK Cantonese characters
3. Sentence-level compression (tokens/char) & [UNK] incidence on 50 positive items in eval_mini.jsonl

Outputs:
- cantonese_converter_research/tokenizer_audit_results.json
- cantonese_converter_research/tokenizer_audit_summary.md
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure UTF-8 stdout/stderr on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
EVAL_PATH = BASE_DIR / "eval_mini.jsonl"
OUT_JSON = BASE_DIR / "tokenizer_audit_results.json"
OUT_MD = BASE_DIR / "tokenizer_audit_summary.md"

CORE_27_CHARS = [
    "嘅", "咗", "喺", "啲", "佢", "睇", "畀", "嚟", "唔", "冇",
    "嘢", "邊", "點", "乜", "咁", "仲", "緊", "晒", "㗎", "喎",
    "咩", "啱", "攞", "搵", "講", "食", "飲",
]

EXTENDED_20_CHARS = [
    "嗰", "呢", "瞓", "唞", "晏", "拎", "企", "傾", "返", "揀",
    "嬲", "氹", "啩", "囉", "喇", "嘞", "噃", "嘛", "啫", "咋",
]

BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
LANG_CODE_RE = re.compile(r"^[a-z]{3}_[A-Za-z]{4}$")


@dataclass
class CandidateSpec:
    name: str
    track: str
    repo_id: str
    fallback_repo_ids: list[str]
    params: str
    license: str
    loader: str = "auto"  # "auto" | "bert" | "nllb"
    trust_remote_code: bool = False
    src_lang: str | None = None


CANDIDATES: list[CandidateSpec] = [
    # Track A: Sub-1B Decoder-only SLMs
    CandidateSpec(
        name="Qwen3-0.6B",
        track="Track A (SLM)",
        repo_id="Qwen/Qwen3-0.6B",
        fallback_repo_ids=[],
        params="0.6B",
        license="Apache-2.0",
    ),
    CandidateSpec(
        name="Qwen3.5-0.8B",
        track="Track A (SLM)",
        repo_id="Qwen/Qwen3.5-0.8B",
        fallback_repo_ids=[],
        params="0.87B",
        license="Apache-2.0",
    ),
    CandidateSpec(
        name="Gemma-3-270M-it",
        track="Track A (SLM)",
        repo_id="unsloth/gemma-3-270m-it",
        fallback_repo_ids=["google/gemma-3-270m-it"],
        params="270M",
        license="Gemma Terms of Use",
    ),
    CandidateSpec(
        name="MiniCPM4-0.5B",
        track="Track A (SLM)",
        repo_id="openbmb/MiniCPM4-0.5B",
        fallback_repo_ids=[],
        params="0.5B",
        license="Apache-2.0",
        trust_remote_code=True,
    ),
    CandidateSpec(
        name="Hunyuan-0.5B-Instruct",
        track="Track A (SLM)",
        repo_id="tencent/Hunyuan-0.5B-Instruct",
        fallback_repo_ids=[],
        params="0.54B",
        license="Tencent Hunyuan Community License",
        trust_remote_code=True,
    ),
    CandidateSpec(
        name="LFM2.5-350M",
        track="Track A (SLM)",
        repo_id="LiquidAI/LFM2.5-350M",
        fallback_repo_ids=["LiquidAI/LFM2-350M"],
        params="350M",
        license="LFM Open License v1.0",
    ),
    CandidateSpec(
        name="SmolLM2-360M-Instruct",
        track="Track A (SLM)",
        repo_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        fallback_repo_ids=[],
        params="360M",
        license="Apache-2.0",
    ),
    # Track B: Lightweight Seq2Seq Models
    CandidateSpec(
        name="Opus-MT-zh-en (MarianMT)",
        track="Track B (Seq2Seq)",
        repo_id="Helsinki-NLP/opus-mt-zh-en",
        fallback_repo_ids=[],
        params="74M",
        license="CC-BY-4.0",
    ),
    CandidateSpec(
        name="BART-base-chinese",
        track="Track B (Seq2Seq)",
        repo_id="fnlp/bart-base-chinese",
        fallback_repo_ids=[],
        params="139M",
        license="Apache-2.0",
        loader="bert",
    ),
    CandidateSpec(
        name="Mengzi-T5-base",
        track="Track B (Seq2Seq)",
        repo_id="Langboat/mengzi-t5-base",
        fallback_repo_ids=[],
        params="220M",
        license="Apache-2.0",
    ),
    CandidateSpec(
        name="mT5-small",
        track="Track B (Seq2Seq)",
        repo_id="google/mt5-small",
        fallback_repo_ids=[],
        params="300M",
        license="Apache-2.0",
    ),
    CandidateSpec(
        name="NLLB-200-distilled-600M",
        track="Track B (Seq2Seq)",
        repo_id="facebook/nllb-200-distilled-600M",
        fallback_repo_ids=[],
        params="600M",
        license="CC-BY-NC-4.0",
        loader="nllb",
        src_lang="yue_Hant",
    ),
]


def load_tokenizer(spec: CandidateSpec) -> tuple[Any, str]:
    from transformers import AutoTokenizer, BertTokenizer

    repos_to_try = [spec.repo_id, *spec.fallback_repo_ids]
    last_err: Exception | None = None

    for repo in repos_to_try:
        try:
            if spec.loader == "bert":
                tok = BertTokenizer.from_pretrained(repo)
            elif spec.loader == "nllb":
                tok = AutoTokenizer.from_pretrained(repo, src_lang=spec.src_lang or "yue_Hant")
            else:
                tok = AutoTokenizer.from_pretrained(
                    repo,
                    trust_remote_code=spec.trust_remote_code,
                )
            return tok, repo
        except Exception as exc:
            last_err = exc
            # Fallback if fast tokenizer conversion fails for older SP models
            if spec.loader == "auto":
                try:
                    tok = AutoTokenizer.from_pretrained(
                        repo,
                        trust_remote_code=spec.trust_remote_code,
                        use_fast=False,
                    )
                    return tok, repo
                except Exception as exc2:
                    last_err = exc2
    assert last_err is not None
    raise last_err


def strip_prefix_and_special_tokens(tok: Any, ids: list[int]) -> tuple[list[int], list[str]]:
    tokens = tok.convert_ids_to_tokens(ids)
    special_set = set(getattr(tok, "all_special_tokens", []) or [])
    if getattr(tok, "unk_token", None):
        # Do NOT strip unk_token so UNKs are explicitly caught!
        special_set.discard(tok.unk_token)
    special_set.discard("[UNK]")
    special_set.discard("<unk>")

    # Strip leading SentencePiece dummy whitespace marker "▁", empty tokens, or lang tags
    start = 0
    while start < len(tokens):
        t = tokens[start]
        if t in ("▁", "") or t in special_set or LANG_CODE_RE.match(t):
            start += 1
        else:
            break

    # Also drop any non-UNK special tokens anywhere (e.g., EOS appended by some tokenizers)
    content_ids: list[int] = []
    content_tokens: list[str] = []
    for tid, t in zip(ids[start:], tokens[start:]):
        if t in special_set or LANG_CODE_RE.match(t):
            continue
        content_ids.append(tid)
        content_tokens.append(t)
    return content_ids, content_tokens


def is_unk_token(tok: Any, tid: int, token_str: str) -> bool:
    unk_id = getattr(tok, "unk_token_id", None)
    unk_str = getattr(tok, "unk_token", None)
    if unk_id is not None and tid == unk_id:
        return True
    if unk_str and token_str == unk_str:
        return True
    if token_str in ("[UNK]", "<unk>"):
        return True
    return False


def classify_char(tok: Any, ch: str) -> dict[str, Any]:
    ids = tok.encode(ch, add_special_tokens=False)
    content_ids, content_tokens = strip_prefix_and_special_tokens(tok, ids)

    decoded = ""
    if content_ids:
        decoded = tok.decode(content_ids, skip_special_tokens=True).strip()

    unk_str = getattr(tok, "unk_token", None)
    has_unk_id = any(is_unk_token(tok, tid, t) for tid, t in zip(content_ids, content_tokens))
    has_unk_str = (
        decoded == ""
        or (unk_str is not None and unk_str in decoded)
        or "[UNK]" in decoded
        or "<unk>" in decoded
    )

    if len(content_ids) == 0 or has_unk_id or has_unk_str:
        status = "UNK"
    elif (
        len(content_ids) == 1
        and not BYTE_TOKEN_RE.match(content_tokens[0])
        and decoded == ch
        and "\ufffd" not in decoded
    ):
        status = "NATIVE_1TOK"
    else:
        status = "BYTE_FALLBACK"

    return {
        "char": ch,
        "status": status,
        "token_count": len(content_ids),
        "tokens": content_tokens,
        "raw_tokens": tok.convert_ids_to_tokens(ids),
        "decoded": decoded,
    }


def audit_char_set(tok: Any, chars: list[str]) -> dict[str, Any]:
    details = [classify_char(tok, ch) for ch in chars]
    native = [d for d in details if d["status"] == "NATIVE_1TOK"]
    byte_fb = [d for d in details if d["status"] == "BYTE_FALLBACK"]
    unks = [d for d in details if d["status"] == "UNK"]
    n = len(chars)
    total_toks = sum(d["token_count"] for d in details)

    return {
        "total_chars": n,
        "native_1tok_count": len(native),
        "native_1tok_pct": round(100.0 * len(native) / n, 1),
        "byte_fallback_count": len(byte_fb),
        "byte_fallback_pct": round(100.0 * len(byte_fb) / n, 1),
        "unk_count": len(unks),
        "unk_pct": round(100.0 * len(unks) / n, 1),
        "non_unk_coverage_pct": round(100.0 * (n - len(unks)) / n, 1),
        "avg_tokens_per_char": round(total_toks / n, 3),
        "unk_chars": [d["char"] for d in unks],
        "byte_fallback_chars": [
            {"char": d["char"], "token_count": d["token_count"], "tokens": d["tokens"]}
            for d in byte_fb
        ],
        "details": details,
    }


def audit_sentences(tok: Any, pos_rows: list[dict[str, Any]]) -> dict[str, Any]:
    yue_tokens_total = 0
    yue_chars_total = 0
    zh_tokens_total = 0
    zh_chars_total = 0
    yue_unk_token_count = 0
    yue_unk_sentence_count = 0

    for row in pos_rows:
        yue = row["reference"]
        zh = row["input"]

        yue_ids = tok.encode(yue, add_special_tokens=False)
        yue_c_ids, yue_c_toks = strip_prefix_and_special_tokens(tok, yue_ids)
        yue_tokens_total += len(yue_c_ids)
        yue_chars_total += sum(1 for c in yue if not c.isspace())

        unk_in_sent = sum(
            1 for tid, t in zip(yue_c_ids, yue_c_toks) if is_unk_token(tok, tid, t)
        )
        yue_unk_token_count += unk_in_sent
        if unk_in_sent > 0:
            yue_unk_sentence_count += 1

        zh_ids = tok.encode(zh, add_special_tokens=False)
        zh_c_ids, _ = strip_prefix_and_special_tokens(tok, zh_ids)
        zh_tokens_total += len(zh_c_ids)
        zh_chars_total += sum(1 for c in zh if not c.isspace())

    return {
        "sentence_count": len(pos_rows),
        "yue_total_chars": yue_chars_total,
        "yue_total_tokens": yue_tokens_total,
        "avg_tokens_per_char_yue": round(yue_tokens_total / max(yue_chars_total, 1), 4),
        "zh_total_chars": zh_chars_total,
        "zh_total_tokens": zh_tokens_total,
        "avg_tokens_per_char_zh": round(zh_tokens_total / max(zh_chars_total, 1), 4),
        "yue_unk_token_count": yue_unk_token_count,
        "yue_unk_sentence_count": yue_unk_sentence_count,
    }


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# 粵語與中文 Tokenizer 審計實測結果 (Tokenizer Audit Summary)",
        "",
        f"- 測試核心粵語字數：**{len(CORE_27_CHARS)} 字** (`{'、'.join(CORE_27_CHARS)}`)",
        f"- 測試擴展口語字數：**{len(EXTENDED_20_CHARS)} 字** (`{'、'.join(EXTENDED_20_CHARS)}`)",
        "- 句子壓縮率測試集：`eval_mini.jsonl` 中 50 句書面語 (`input`) 與對應香港粵語口語 (`reference`)",
        "",
        "## 總覽對比表",
        "",
        "| 模型 | Track | 參數量 | Vocab Size | 核心27字原生1-Token覆蓋 | 核心27字Byte-Fallback | 核心27字[UNK] | 擴展20字原生覆蓋 | 粵語句 tokens/char | 書面語 tokens/char | 授權 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in results:
        if not r.get("success"):
            lines.append(
                f"| {r['name']} | {r['track']} | {r['params']} | ERROR | - | - | - | - | - | - | {r['license']} |"
            )
            continue
        c27 = r["core_27"]
        e20 = r["extended_20"]
        s50 = r["sentences_50"]
        lines.append(
            "| {name} | {track} | {params} | {vocab:,} | {c27_n}/{c27_t} ({c27_pct}%) | {c27_bf}/{c27_t} ({c27_bf_pct}%) | {c27_unk} | {e20_n}/{e20_t} ({e20_pct}%) | {yue_tpc:.3f} (UNK:{yue_unk_s}句) | {zh_tpc:.3f} | {lic} |".format(
                name=f"`{r['resolved_repo_id']}`",
                track=r["track"],
                params=r["params"],
                vocab=r["vocab_size"],
                c27_n=c27["native_1tok_count"],
                c27_t=c27["total_chars"],
                c27_pct=c27["native_1tok_pct"],
                c27_bf=c27["byte_fallback_count"],
                c27_bf_pct=c27["byte_fallback_pct"],
                c27_unk=c27["unk_count"],
                e20_n=e20["native_1tok_count"],
                e20_t=e20["total_chars"],
                e20_pct=e20["native_1tok_pct"],
                yue_tpc=s50["avg_tokens_per_char_yue"],
                yue_unk_s=s50["yue_unk_sentence_count"],
                zh_tpc=s50["avg_tokens_per_char_zh"],
                lic=r["license"],
            )
        )

    lines.extend(["", "## 各模型缺字與 Byte-Fallback 明細", ""])
    for r in results:
        lines.append(f"### {r['name']} (`{r.get('resolved_repo_id', r['repo_id'])}`)")
        if not r.get("success"):
            lines.append(f"- **載入失敗**: `{r.get('error', 'unknown')}`")
            lines.append("")
            continue
        lines.append(f"- Tokenizer 類別: `{r['tokenizer_class']}`, Vocab Size: `{r['vocab_size']:,}`, `unk_token`: `{r['unk_token']}`")
        c27 = r["core_27"]
        e20 = r["extended_20"]
        if c27["unk_chars"]:
            lines.append(f"- 核心27字 `[UNK]`: `{'、'.join(c27['unk_chars'])}`")
        if c27["byte_fallback_chars"]:
            bf_desc = ", ".join(
                f"{x['char']}({x['token_count']} tok: {x['tokens']})"
                for x in c27["byte_fallback_chars"][:12]
            )
            extra = f" ... 共 {len(c27['byte_fallback_chars'])} 字" if len(c27["byte_fallback_chars"]) > 12 else ""
            lines.append(f"- 核心27字 Byte-Fallback / 多Token拆分: {bf_desc}{extra}")
        if not c27["unk_chars"] and not c27["byte_fallback_chars"]:
            lines.append("- 核心27字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**")
        if e20["unk_chars"]:
            lines.append(f"- 擴展20字 `[UNK]`: `{'、'.join(e20['unk_chars'])}`")
        if e20["byte_fallback_chars"]:
            bf20_desc = ", ".join(
                f"{x['char']}({x['token_count']} tok)"
                for x in e20["byte_fallback_chars"][:12]
            )
            extra20 = f" ... 共 {len(e20['byte_fallback_chars'])} 字" if len(e20["byte_fallback_chars"]) > 12 else ""
            lines.append(f"- 擴展20字 Byte-Fallback / 多Token拆分: {bf20_desc}{extra20}")
        if not e20["unk_chars"] and not e20["byte_fallback_chars"]:
            lines.append("- 擴展20字: **100% 原生單 Token 覆蓋，零 UNK、零 Byte-Fallback**")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not EVAL_PATH.exists():
        print(f"ERROR: Missing {EVAL_PATH}", file=sys.stderr)
        return 1

    rows = [json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    pos_rows = [r for r in rows if r.get("should_rewrite") is True]
    print(f"Loaded {len(pos_rows)} positive sentences from {EVAL_PATH.name}")

    results: list[dict[str, Any]] = []
    success_count = 0

    for idx, spec in enumerate(CANDIDATES, start=1):
        print(f"[{idx}/{len(CANDIDATES)}] Auditing {spec.name} ({spec.repo_id})...", flush=True)
        entry: dict[str, Any] = asdict(spec)
        try:
            tok, resolved_repo = load_tokenizer(spec)
            entry["success"] = True
            entry["resolved_repo_id"] = resolved_repo
            entry["tokenizer_class"] = tok.__class__.__name__
            entry["vocab_size"] = len(tok)
            entry["unk_token"] = getattr(tok, "unk_token", None)
            entry["unk_token_id"] = getattr(tok, "unk_token_id", None)
            entry["core_27"] = audit_char_set(tok, CORE_27_CHARS)
            entry["extended_20"] = audit_char_set(tok, EXTENDED_20_CHARS)
            entry["sentences_50"] = audit_sentences(tok, pos_rows)
            success_count += 1

            c27 = entry["core_27"]
            e20 = entry["extended_20"]
            s50 = entry["sentences_50"]
            print(
                f"   -> OK ({resolved_repo}) | vocab={len(tok):,} | "
                f"core27 native={c27['native_1tok_count']}/27 ({c27['native_1tok_pct']}%), "
                f"BF={c27['byte_fallback_count']}, UNK={c27['unk_count']} | "
                f"ext20 native={e20['native_1tok_count']}/20 | "
                f"yue tok/char={s50['avg_tokens_per_char_yue']:.3f}",
                flush=True,
            )
        except Exception as exc:
            entry["success"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
            print(f"   -> FAILED: {entry['error']}", flush=True)

        results.append(entry)

    payload = {
        "core_27_chars": CORE_27_CHARS,
        "extended_20_chars": EXTENDED_20_CHARS,
        "total_candidates": len(CANDIDATES),
        "succeeded_candidates": success_count,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(results), encoding="utf-8")

    print(f"\nAudit complete: {success_count}/{len(CANDIDATES)} models succeeded.")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    return 0 if success_count >= 10 else 2


if __name__ == "__main__":
    raise SystemExit(main())
