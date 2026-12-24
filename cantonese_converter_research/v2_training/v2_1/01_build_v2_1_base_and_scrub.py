#!/usr/bin/env python3
"""Stage 1.1–1.3 (V2.1): Unified `safe_s2t` input normalization + 5th-stage HK lexical
scrubbing on V2.0 `train.jsonl` & `val.jsonl` targets (while keeping `test.jsonl`
references intact and saving both `orig_src` and `safe_s2t(orig_src)` on test).

Usage:
  WSLENV=ALICLOUD_API_KEY/u python -u v2_1/01_build_v2_1_base_and_scrub.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
DATA_V20_DIR = V2_DIR / "data"
DATA_V21_DIR = V2_DIR / "data_v2_1"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))

from g2p_validator import (
    G2PValidator,
    canonicalize_hk_orthography,
    detect_simplified_chars,
    safe_s2t,
)
from llm_client import SYNTH_MODELS, FailoverCaller

# High-confidence deterministic HK lexical canonicalizations (target positives only)
UNAMBIGUOUS_HK_LEXICON: list[tuple[str, str]] = [
    ("服務員，買單", "唔該，埋單"),
    ("服務員,買單", "唔該，埋單"),
    ("後備箱", "車尾箱"),
    ("刷信用卡", "碌信用卡"),
    ("逛商場", "行商場"),
    ("冰檸檬茶", "凍檸茶"),
    ("冰檸茶", "凍檸茶"),
    ("洗髮水", "洗頭水"),
    ("小一碼", "細一個碼"),
    ("修照片", "執相"),
    ("修一下照片", "執一執張相"),
    ("修圖", "執相"),
    ("服務員", "侍應"),
    ("買單", "埋單"),
    ("結賬", "埋單"),
    ("結帳", "埋單"),
    ("充值", "增值"),
    ("少糖", "少甜"),
    ("勺子", "匙羹"),
    ("兩勺", "兩羹"),
    ("一勺", "一羹"),
    ("拼桌", "搭枱"),
    ("拼枱", "搭枱"),
    ("搭台", "搭枱"),
    ("很擠", "好逼"),
    ("好擠", "好逼"),
    ("擠逼", "迫"),
    ("小偷", "賊仔"),
    ("米飯", "白飯"),
    ("菜單", "餐牌"),
    ("寬敞", "闊落"),
    ("生氣", "嬲"),
    ("聊聊天", "傾下偈"),
    ("終點站", "總站"),
    ("背包", "背囊"),
    ("感謝你", "唔該晒你"),
    ("感謝您", "唔該晒你"),
    ("打包盒", "外賣盒"),
    ("幫手打包", "幫手拎走"),
    ("唔該打包", "唔該外賣"),
]

# Context-sensitive residual terms in V2.0 positive targets -> send through batch LLM polish
CONTEXTUAL_RESIDUAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("打包", re.compile(r"打包")),
    ("打折", re.compile(r"打折")),
    ("勺", re.compile(r"勺")),
    ("靠窗", re.compile(r"靠窗")),
    ("拆封", re.compile(r"拆封")),
    ("刷卡", re.compile(r"刷卡")),
    ("聊天", re.compile(r"聊天")),
    ("支付(非寶/微信/電子)", re.compile(r"(?<!微信)(?<!電子)支付(?!寶)")),
    ("便宜(非佔/貪小便宜)", re.compile(r"(?<!佔)(?<!小)便宜")),
    ("麻煩(可改唔該)", re.compile(r"麻煩(?!晒|煩)")),
]

SCRUB_SYS_PROMPT = """你是地道香港粵語母語編輯，負責對已初步轉換的香港粵語句子進行「第5道高頻書面殘留詞清洗」。
請在不改變原意的前提下，把目標粵語句中殘留的大陸/書面說法改寫為最自然道地的香港日常粵語繁體正字：

核心詞彙規範（務必遵守，視語境微調助詞與語氣）：
- 「打包」→ 外帶食物優先用「拎走」或「外賣」（如「幫我拎走」「唔該要外賣」；避免「打包拎走」重複）
- 「打折 / 打折款」→「有折 / 減價 / 做折 / 折頭」（如「有冇折」「減價款」）
- 「買單 / 結賬」→「埋單」；「服務員」→「侍應 / 唔該」；「少糖」→「少甜」；「冰檸檬茶/冰檸茶」→「凍檸茶」
- 「菜單」→「餐牌」；「米飯」→「白飯」；「勺子/勺」→「匙羹/羹」；「拼桌/拼枱」→「搭枱」
- 「後備箱」→「車尾箱」；「充值」→「增值」；「終點站」→「總站」；「靠窗」→「近窗 / 窗邊」
- 「刷卡」→「碌卡」；用某方式「支付」（如「用現金支付」）→「畀錢 / 畀現金」（注意：「支付寶」「微信支付」「電子支付」是香港常用專有名詞，請保留！）
- 「未拆封 / 拆封」→「未拆 / 未開過 / 原封未拆」；「小一碼」→「細一個碼」；「洗髮水」→「洗頭水」
- 「很擠 / 好擠」→「好逼」；「小偷」→「賊仔」；「背包」→「背囊」；「寬敞」→「闊落」
- 「逛商場」→「行商場」；「修圖 / 修照片」→「執相」；「生氣」→「嬲」；「聊天」→「傾偈」
- 開頭客氣請求「麻煩…」口語較常用「唔該…」（保留原意，若語氣詞為「煩事/添麻煩」則可保留「麻煩」）
- 「便宜」（指價錢平時）→「平」（若是「貪小便宜」「佔便宜」成語則保留原詞意或用「著數」）
- 嚴禁使用簡體字！必須保留完整語義，不得遺漏資訊。

輸出嚴格為合法 JSON Array：[{"idx": int, "fixed_tgt": str}]。"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def apply_unambiguous_lexicon(text: str) -> str:
    out = text
    for old, new in UNAMBIGUOUS_HK_LEXICON:
        if old in out:
            out = out.replace(old, new)
    # Fix duplicated lexical artifacts if any (e.g. `外賣拎走` / `埋單埋單`)
    out = out.replace("拎走外賣", "拎走").replace("埋單埋單", "埋單")
    return out


def match_contextual_residuals(tgt: str) -> list[str]:
    hits = []
    for name, pat in CONTEXTUAL_RESIDUAL_PATTERNS:
        if pat.search(tgt):
            hits.append(name)
    return hits


async def scrub_split(
    split_name: str,
    rows: list[dict[str, Any]],
    caller: FailoverCaller,
    validator: G2PValidator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scrub_cache_path = DATA_V21_DIR / f"_{split_name}_scrub_cache.jsonl"
    cached_fixes: dict[str, str] = {}
    if scrub_cache_path.exists():
        for rec in load_jsonl(scrub_cache_path):
            cached_fixes[rec["id"]] = rec["fixed_tgt"]

    det_changed = 0
    cand_indices: list[int] = []
    out_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        new_row = dict(row)
        orig_src = row["src"]
        norm_src = safe_s2t(orig_src)
        if split_name == "test":
            new_row["orig_src"] = orig_src
        new_row["src"] = norm_src

        if not row["should_rewrite"]:
            # Never alter negative target (entity / pure Cantonese), only validate
            out_rows.append(new_row)
            continue

        tgt0 = row["tgt"]
        tgt1 = canonicalize_hk_orthography(apply_unambiguous_lexicon(tgt0), is_positive_target=True, validator=validator)
        if tgt1 != tgt0:
            det_changed += 1
        new_row["tgt"] = tgt1

        if match_contextual_residuals(tgt1):
            if new_row["id"] in cached_fixes:
                cand_tgt = canonicalize_hk_orthography(
                    apply_unambiguous_lexicon(cached_fixes[new_row["id"]]),
                    is_positive_target=True,
                    validator=validator,
                )
                ok_g2p, _, _ = validator.check_text(cand_tgt)
                ratio = len(cand_tgt) / max(1, len(norm_src))
                if ok_g2p and not detect_simplified_chars(cand_tgt) and 0.45 <= ratio <= 1.8:
                    new_row["tgt"] = cand_tgt
            else:
                cand_indices.append(idx)

        out_rows.append(new_row)

    print(
        f"[{split_name}] rows={len(out_rows)} | det_changed={det_changed} | "
        f"llm_cached={len(cached_fixes)} | llm_todo={len(cand_indices)}",
        flush=True,
    )

    if cand_indices:
        batches = [cand_indices[i : i + 20] for i in range(0, len(cand_indices), 20)]
        llm_applied = 0
        llm_rejected = 0

        async def run_batch(b_idxs: list[int]) -> list[tuple[int, str]]:
            lines = []
            for j, ri in enumerate(b_idxs):
                r = out_rows[ri]
                lines.append(f"{j}. src=「{r['src']}」 | cur_tgt=「{r['tgt']}」")
            u_prompt = "請為以下粵語句子進行高頻書面殘留詞清洗與港化潤色：\n" + "\n".join(lines)
            arr = await caller.chat_json_array(system=SCRUB_SYS_PROMPT, user=u_prompt, temperature=0.1, max_tokens=2800)
            by_j = {int(x["idx"]): str(x.get("fixed_tgt", "")).strip() for x in arr if "idx" in x}
            res = []
            for j, ri in enumerate(b_idxs):
                if j in by_j and by_j[j]:
                    res.append((ri, by_j[j]))
            return res

        batch_results = await asyncio.gather(*(run_batch(b) for b in batches))
        new_cache_lines: list[str] = []
        for pairs in batch_results:
            for ri, fixed_raw in pairs:
                row = out_rows[ri]
                cand = canonicalize_hk_orthography(
                    apply_unambiguous_lexicon(fixed_raw),
                    is_positive_target=True,
                    validator=validator,
                )
                ok_g2p, _, _ = validator.check_text(cand)
                simp = detect_simplified_chars(cand)
                ratio = len(cand) / max(1, len(row["src"]))
                if ok_g2p and not simp and 0.45 <= ratio <= 1.8:
                    row["tgt"] = cand
                    llm_applied += 1
                    new_cache_lines.append(json.dumps({"id": row["id"], "fixed_tgt": cand}, ensure_ascii=False))
                else:
                    llm_rejected += 1
        if new_cache_lines:
            with scrub_cache_path.open("a", encoding="utf-8") as fh:
                for line in new_cache_lines:
                    fh.write(line + "\n")
        print(f"[{split_name}] LLM scrub finished: applied={llm_applied}, rejected={llm_rejected}", flush=True)

    # Final hard verification on the split
    src_simp_cnt = 0
    tgt_simp_cnt = 0
    tgt_g2p_fails = 0
    residual_counts = Counter()
    for r in out_rows:
        if detect_simplified_chars(r["src"]):
            src_simp_cnt += 1
        if detect_simplified_chars(r["tgt"]):
            tgt_simp_cnt += 1
        ok, _, _ = validator.check_text(r["tgt"])
        if not ok:
            tgt_g2p_fails += 1
        if r["should_rewrite"]:
            for term in ["打包", "打折", "買單", "少糖", "充值", "後備箱", "勺子", "服務員", "拼桌", "很擠", "小偷", "背包", "修圖", "修照片", "米飯", "菜單", "逛商場", "寬敞", "生氣", "靠窗", "小一碼", "洗髮水"]:
                if term in r["tgt"]:
                    residual_counts[term] += 1

    stats = {
        "rows": len(out_rows),
        "det_changed": det_changed,
        "src_simplified_leak": src_simp_cnt,
        "tgt_simplified_leak": tgt_simp_cnt,
        "tgt_g2p_fail": tgt_g2p_fails,
        "residual_target_terms": dict(residual_counts),
    }
    return out_rows, stats


async def async_main() -> None:
    DATA_V21_DIR.mkdir(parents=True, exist_ok=True)
    validator = G2PValidator()
    caller = FailoverCaller(SYNTH_MODELS, max_concurrency=10)

    train_in = load_jsonl(DATA_V20_DIR / "train.jsonl")
    val_in = load_jsonl(DATA_V20_DIR / "val.jsonl")
    test_in = load_jsonl(DATA_V20_DIR / "test.jsonl")

    base_train, tr_stats = await scrub_split("train", train_in, caller, validator)
    base_val, va_stats = await scrub_split("val", val_in, caller, validator)

    # Test: ONLY apply safe_s2t to `src`, keep `orig_src` and `tgt` reference untouched!
    test_out: list[dict[str, Any]] = []
    test_src_simp = 0
    for r in test_in:
        nr = dict(r)
        nr["orig_src"] = r["src"]
        nr["src"] = safe_s2t(r["src"])
        if detect_simplified_chars(nr["src"]):
            test_src_simp += 1
        test_out.append(nr)

    save_jsonl(DATA_V21_DIR / "base_train.jsonl", base_train)
    save_jsonl(DATA_V21_DIR / "val.jsonl", base_val)
    save_jsonl(DATA_V21_DIR / "test.jsonl", test_out)

    audit = {
        "train_scrub": tr_stats,
        "val_scrub": va_stats,
        "test_s2t": {"rows": len(test_out), "src_simplified_leak": test_src_simp},
    }
    (DATA_V21_DIR / "lexical_scrub_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Step 01 Audit ===")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
