#!/usr/bin/env python3
"""Stage 1.3: Four-stage automated cleaning, closed-loop G2P verification, deduplication, and stratified split.

Reads:
- v2_training/data/raw/backtrans.jsonl
- v2_training/data/raw/scenarios.jsonl
- v2_training/data/raw/negatives.jsonl
- v2_training/data/seeds/tatoeba_pairs.jsonl
- v2_training/data/seeds/hk_entities.jsonl
- v2_training/data/seeds/already_cantonese_pool.jsonl
- cantonese_converter_research/eval_mini.jsonl

Applies Gates 1-3:
1. HK orthography canonicalization + zero simplified characters + no Mandarin particle leaks
2. Length ratio filtering (0.5x <= len(tgt)/len(src) <= 1.8x) + anti-meta-text cleanup
3. Closed-loop G2P verification against assets/data/trie.txt & jyutping_to_mandarin_pinyin.json (0% unpronounceable Hanzi)

Outputs stratified 35,000-row dataset (Train 32,000 / Val 2,000 / Test 1,000) under v2_training/data/.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

V2_DIR = Path(__file__).resolve().parents[1]
RESEARCH_DIR = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from g2p_validator import (
    G2PValidator,
    canonicalize_hk_orthography,
    detect_simplified_chars,
    has_mandarin_leakage_in_positive,
    is_cjk_ideograph,
)

RAW_DIR = V2_DIR / "data" / "raw"
SEEDS_DIR = V2_DIR / "data" / "seeds"
OUT_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

PUNCT_STRIP_CHARS = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；：、·"
CANTONESE_MARKERS = set("嘅咗喺唔冇畀嚟啲佢睇邊點乜咁仲緊㗎喎咩啱攞搵拎瞓唞嬲氹啩囉喇嘞噃啫咋係咪")
EXCLUSIVE_CANTONESE_SRC_MARKERS = set("嘅咗喺唔冇畀嚟啲佢乜咩啱攞搵拎瞓唞嬲氹㗎喎啩嘞噃啫咋")
META_GARBAGE_RE = re.compile(r"(\*\*|```|粵語：|書面語：|普通話：|翻譯：|解釋：|注：|\n|\r|…|\.\.\.)")
PAREN_GLOSS_RE = re.compile(r"[（(][^）)]*[：:][^）)]*[）)]")
NON_DIR_ZOU_RE = re.compile(r"(?<!轉)左(?![邊右手面轉近上下面])")
VALID_LOI_RE = re.compile(r"(?<![原從未後以本近將歷向自來往])來(?![臨電信自回往歷])")

# Exact stratified target quotas -> Total 35,000 (32,000 / 2,000 / 1,000)
BUCKET_QUOTAS = {
    "backtrans": {"train": 10971, "val": 686, "test": 343},
    "dining": {"train": 5486, "val": 343, "test": 171},
    "transport": {"train": 3657, "val": 229, "test": 114},
    "shopping": {"train": 2743, "val": 171, "test": 86},
    "daily": {"train": 2743, "val": 171, "test": 86},
    "negative_entity": {"train": 2743, "val": 171, "test": 86},
    "negative_already_cantonese": {"train": 3657, "val": 229, "test": 114},
}


def norm_key(s: str) -> str:
    return re.sub(r"\s+", "", s).strip(PUNCT_STRIP_CHARS)


def nospace_len(s: str) -> int:
    return len(re.sub(r"\s+", "", s))


def cjk_len(s: str) -> int:
    return sum(1 for c in s if is_cjk_ideograph(c))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_eval_mini_keys() -> set[str]:
    blocked: set[str] = set()
    for it in load_jsonl(EVAL_MINI_PATH):
        blocked.add(norm_key(it["input"]))
        blocked.add(norm_key(it["reference"]))
        for v in it.get("acceptable_variants", []):
            blocked.add(norm_key(v))
    return blocked


def clean_record(
    rec: dict[str, Any],
    validator: G2PValidator,
    blocked_keys: set[str],
    counters: Counter,
) -> dict[str, Any] | None:
    src = str(rec.get("src", "")).strip().strip("\"'「」『』")
    tgt = str(rec.get("tgt", "")).strip().strip("\"'「」『』")
    should_rewrite = bool(rec.get("should_rewrite", True))
    bucket = rec["bucket"]

    if not src or not tgt or META_GARBAGE_RE.search(src) or META_GARBAGE_RE.search(tgt):
        counters[f"{bucket}:drop_meta_or_empty"] += 1
        return None
    if PAREN_GLOSS_RE.search(src) or PAREN_GLOSS_RE.search(tgt):
        counters[f"{bucket}:drop_paren_gloss"] += 1
        return None
    if src.endswith(("，", ",", "、")) or tgt.endswith(("，", ",", "、")):
        counters[f"{bucket}:drop_incomplete_clause"] += 1
        return None

    if norm_key(src) in blocked_keys or norm_key(tgt) in blocked_keys:
        counters[f"{bucket}:drop_eval_overlap"] += 1
        return None

    # Gate 1: HK Orthography Canonicalization + Zero-Simplified Check
    if should_rewrite:
        # Prevent positive/negative contradiction: src must not already be colloquial Cantonese
        if any(ch in EXCLUSIVE_CANTONESE_SRC_MARKERS for ch in src):
            counters[f"{bucket}:drop_src_already_cantonese"] += 1
            return None
        tgt = canonicalize_hk_orthography(tgt, is_positive_target=True, validator=validator)
        if norm_key(src) == norm_key(tgt):
            counters[f"{bucket}:drop_pos_unchanged"] += 1
            return None
        if bucket == "backtrans" and not any(ch in CANTONESE_MARKERS for ch in tgt):
            counters[f"{bucket}:drop_backtrans_no_cantonese_marker"] += 1
            return None
        # Positive target must show authentic HK Cantonese features or clear lexical conversion without Mandarin leaks
        if has_mandarin_leakage_in_positive(tgt):
            counters[f"{bucket}:drop_mandarin_leak"] += 1
            return None
        if NON_DIR_ZOU_RE.search(tgt) or any(ch in tgt for ch in ("𡁵", "𠸏", "掅")):
            counters[f"{bucket}:drop_pos_orth_typo"] += 1
            return None
    else:
        tgt = canonicalize_hk_orthography(tgt, is_positive_target=False, validator=validator)
        if any(ch in tgt for ch in ("𡁵", "𠸏", "掅")):
            counters[f"{bucket}:drop_neg_rare_typo"] += 1
            return None
        if bucket == "negative_already_cantonese" and rec.get("category", "").startswith("negative_corpus_"):
            if NON_DIR_ZOU_RE.search(tgt) or VALID_LOI_RE.search(tgt):
                counters[f"{bucket}:drop_corpus_orth_typo"] += 1
                return None
            if any(w in tgt for w in ("請多多指教", "請指教")) or re.search(r"嗎[？?!！]?$", tgt):
                counters[f"{bucket}:drop_corpus_mandarin"] += 1
                return None
        src = tgt  # Identity mapping invariant for negatives
        if detect_simplified_chars(src):
            counters[f"{bucket}:drop_neg_simplified"] += 1
            return None

    simp_tgt = detect_simplified_chars(tgt)
    if simp_tgt:
        counters[f"{bucket}:drop_tgt_simplified"] += 1
        return None

    # Gate 2: Length & Ratio Filter
    ls = nospace_len(src)
    lt = nospace_len(tgt)
    if ls < 2 or lt < 2 or lt > 45:
        counters[f"{bucket}:drop_len_bounds"] += 1
        return None
    ratio = lt / ls
    if ratio > 1.8 or ratio < 0.5:
        counters[f"{bucket}:drop_len_ratio"] += 1
        return None

    # Gate 3: G2P trie.txt & syllable map closed-loop verification
    ok_g2p, missing_chars, unmapped_syls = validator.check_text(tgt)
    if not ok_g2p:
        counters[f"{bucket}:drop_g2p_missing"] += 1
        return None

    # Strip trailing full-stop inconsistency if src has none (light polish)
    return {
        "src": src,
        "tgt": tgt,
        "should_rewrite": should_rewrite,
        "bucket": bucket,
        "track": rec.get("track", bucket),
        "category": rec.get("category", bucket),
        "src_style": rec.get("src_style", "unknown"),
        "is_inversion": bool(rec.get("is_inversion", False)) and cjk_len(tgt) >= 14,
        "license": rec.get("license", "unknown"),
    }


def allocate_split(
    rows: list[dict[str, Any]],
    q_train: int,
    q_val: int,
    q_test: int,
    rng: random.Random,
    prefer_inversions_in_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    pool = list(rows)
    rng.shuffle(pool)

    if prefer_inversions_in_test:
        invs = [r for r in pool if r.get("is_inversion")]
        rest = [r for r in pool if not r.get("is_inversion")]
        # Guarantee up to ~20-25% of test bucket comes from tagged complex inversions if available
        n_inv_test = min(len(invs), max(12, q_test // 4))
        test_rows = invs[:n_inv_test] + rest[: max(0, q_test - n_inv_test)]
        rem = invs[n_inv_test:] + rest[max(0, q_test - n_inv_test) :]
        rng.shuffle(rem)
        val_rows = rem[:q_val]
        train_rows = rem[q_val : q_val + q_train]
        return train_rows, val_rows, test_rows

    test_rows = pool[:q_test]
    val_rows = pool[q_test : q_test + q_val]
    train_rows = pool[q_test + q_val : q_test + q_val + q_train]
    return train_rows, val_rows, test_rows


def main() -> None:
    rng = random.Random(42)
    validator = G2PValidator()
    blocked = load_eval_mini_keys()

    raw_candidates: list[dict[str, Any]] = []

    # 1. Back-translation + clean Tatoeba pairs (prefer polished if available)
    bt_path = RAW_DIR / "polished_backtrans.jsonl"
    if not bt_path.exists():
        bt_path = RAW_DIR / "backtrans.jsonl"
    for r in load_jsonl(bt_path):
        r["bucket"] = "backtrans"
        raw_candidates.append(r)
    for r in load_jsonl(SEEDS_DIR / "tatoeba_pairs.jsonl"):
        raw_candidates.append({
            "src": r["src"],
            "tgt": r["tgt"],
            "should_rewrite": True,
            "track": "backtrans",
            "bucket": "backtrans",
            "category": "tatoeba_pair",
            "src_style": "simplified" if detect_simplified_chars(r["src"]) else "traditional_written",
            "is_inversion": False,
            "license": r["license"],
        })

    # 2. Scenario forward synthesis (prefer polished if available)
    sc_path = RAW_DIR / "polished_scenarios.jsonl"
    if not sc_path.exists():
        sc_path = RAW_DIR / "scenarios.jsonl"
    for r in load_jsonl(sc_path):
        r["bucket"] = r["category"]  # dining | transport | shopping | daily
        raw_candidates.append(r)

    # 3. Negatives: curated entities + Teacher synth negatives + authentic colloquial corpus pool
    for r in load_jsonl(SEEDS_DIR / "hk_entities.jsonl"):
        r["track"] = "negative"
        r["bucket"] = "negative_entity"
        r["should_rewrite"] = False
        r["src_style"] = "hk_traditional"
        raw_candidates.append(r)

    for r in load_jsonl(RAW_DIR / "negatives.jsonl"):
        r["bucket"] = r["category"]  # negative_entity | negative_already_cantonese
        raw_candidates.append(r)

    # Authentic colloquial HK utterances from HKCanCor / Common Voice zh-HK / Tatoeba
    already_pool = load_jsonl(SEEDS_DIR / "already_cantonese_pool.jsonl")
    # Prioritize HKCanCor & >=2 Cantonese markers so corpus negatives are strictly authentic spoken Cantonese
    already_pool.sort(key=lambda x: (x["source"] == "hkcancor", x.get("marker_hits", 0)), reverse=True)
    for r in already_pool:
        min_markers = 1 if r["source"] == "hkcancor" else 2
        if r.get("marker_hits", 0) >= min_markers and 4 <= r.get("cjk_len", 0) <= 25:
            raw_candidates.append({
                "src": r["text"],
                "tgt": r["text"],
                "should_rewrite": False,
                "track": "negative",
                "bucket": "negative_already_cantonese",
                "category": f"negative_corpus_{r['source']}",
                "src_style": "hk_traditional",
                "is_inversion": False,
                "license": r["license"],
            })

    print(f"Total raw candidates loaded: {len(raw_candidates)}")

    counters: Counter = Counter()
    cleaned_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_src: dict[str, dict[str, Any]] = {}

    # Process negatives & scenarios first or dedup carefully?
    # Note: prevent identical normalized `src` from appearing with conflicting positive vs negative labels!
    # Also ensure backtrans seeds don't overlap with negative_already_cantonese `tgt`!
    for rec in raw_candidates:
        cleaned = clean_record(rec, validator, blocked, counters)
        if cleaned is None:
            continue
        sk = norm_key(cleaned["src"])
        if sk in seen_src:
            counters[f"{cleaned['bucket']}:drop_dedup_src"] += 1
            continue
        seen_src[sk] = cleaned
        cleaned_by_bucket[cleaned["bucket"]].append(cleaned)
        counters[f"{cleaned['bucket']}:kept"] += 1

    # Also ensure no negative_already_cantonese duplicates the exact target of a positive training item if we want clean separation?
    # Actually in real inference, a user might type the Cantonese version of a sentence! Having identity mapping on Cantonese sentences
    # while positive examples map Mandarin->Cantonese is completely consistent (different src!). Just check src!=src conflict, already enforced above.

    print("\n=== CLEAN POOL COUNTS PER BUCKET ===")
    total_clean = 0
    deficit_report = {}
    for b, q in BUCKET_QUOTAS.items():
        need = q["train"] + q["val"] + q["test"]
        avail = len(cleaned_by_bucket[b])
        total_clean += avail
        diff = avail - need
        print(f"  {b:28s}: avail={avail:6d} | need={need:6d} | surplus={diff:+d}")
        if diff < 0:
            deficit_report[b] = -diff

    # Allocate stratified splits
    train_all: list[dict[str, Any]] = []
    val_all: list[dict[str, Any]] = []
    test_all: list[dict[str, Any]] = []

    shortfalls: dict[str, int] = defaultdict(int)
    for b, q in BUCKET_QUOTAS.items():
        avail_rows = cleaned_by_bucket[b]
        prefer_inv = b in ("dining", "transport", "shopping", "daily")
        tr, va, te = allocate_split(avail_rows, q["train"], q["val"], q["test"], rng, prefer_inversions_in_test=prefer_inv)
        train_all.extend(tr)
        val_all.extend(va)
        test_all.extend(te)
        if len(tr) < q["train"]:
            shortfalls["train"] += q["train"] - len(tr)
        if len(va) < q["val"]:
            shortfalls["val"] += q["val"] - len(va)
        if len(te) < q["test"]:
            shortfalls["test"] += q["test"] - len(te)

    # If any positive bucket had slight shortfall while other positive buckets have surplus, top up preserving 80/20 pos/neg ratio!
    used_src_keys = {norm_key(r["src"]) for r in train_all + val_all + test_all}
    pos_surplus = []
    neg_surplus = []
    for b, rows in cleaned_by_bucket.items():
        is_neg = b.startswith("negative_")
        for r in rows:
            if norm_key(r["src"]) not in used_src_keys:
                (neg_surplus if is_neg else pos_surplus).append(r)
    rng.shuffle(pos_surplus)
    rng.shuffle(neg_surplus)

    # Check exact 80/20 split targets
    def top_up_split(split_rows: list[dict[str, Any]], target_total: int, target_neg: int) -> None:
        cur_neg = sum(1 for r in split_rows if not r["should_rewrite"])
        cur_pos = len(split_rows) - cur_neg
        need_neg = max(0, target_neg - cur_neg)
        need_pos = max(0, (target_total - target_neg) - cur_pos)
        for _ in range(need_neg):
            if neg_surplus:
                split_rows.append(neg_surplus.pop())
        for _ in range(need_pos):
            if pos_surplus:
                split_rows.append(pos_surplus.pop())

    top_up_split(test_all, 1000, 200)
    top_up_split(val_all, 2000, 400)
    top_up_split(train_all, 32000, 6400)

    rng.shuffle(train_all)
    rng.shuffle(val_all)
    rng.shuffle(test_all)

    # Assign clean sequential IDs and run final invariant assertions
    def finalize_split(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        out = []
        for idx, r in enumerate(rows):
            row = {
                "id": f"{prefix}_{idx:05d}",
                "src": r["src"],
                "tgt": r["tgt"],
                "should_rewrite": r["should_rewrite"],
                "track": r["track"],
                "bucket": r["bucket"],
                "category": r["category"],
                "src_style": r["src_style"],
                "is_inversion": r["is_inversion"],
                "license": r["license"],
            }
            assert not detect_simplified_chars(row["tgt"]), f"Simplified char leaked in {row['id']}: {row['tgt']}"
            ok_g2p, miss, unm = validator.check_text(row["tgt"])
            assert ok_g2p, f"G2P failure in {row['id']}: {miss} {unm}"
            out.append(row)
        return out

    train_fin = finalize_split(train_all, "train")
    val_fin = finalize_split(val_all, "val")
    test_fin = finalize_split(test_all, "test")

    def write_jsonl(path: Path, data: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(OUT_DIR / "train.jsonl", train_fin)
    write_jsonl(OUT_DIR / "val.jsonl", val_fin)
    write_jsonl(OUT_DIR / "test.jsonl", test_fin)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        neg_n = sum(1 for r in rows if not r["should_rewrite"])
        pos_n = len(rows) - neg_n
        by_bucket = Counter(r["bucket"] for r in rows)
        by_style = Counter(r["src_style"] for r in rows)
        inv_n = sum(1 for r in rows if r["is_inversion"])
        return {
            "total": len(rows),
            "positive": pos_n,
            "negative": neg_n,
            "negative_pct": round(100.0 * neg_n / max(1, len(rows)), 2),
            "inversions": inv_n,
            "by_bucket": dict(by_bucket),
            "by_src_style": dict(by_style),
        }

    stats = {
        "raw_candidates": len(raw_candidates),
        "total_clean_pool": total_clean,
        "deficits_before_topup": deficit_report,
        "filtering_counters": dict(counters),
        "splits": {
            "train": summarize(train_fin),
            "val": summarize(val_fin),
            "test": summarize(test_fin),
        },
        "total_dataset_rows": len(train_fin) + len(val_fin) + len(test_fin),
        "g2p_unpronounceable_rate": 0.0,
        "tgt_simplified_leak_rate": 0.0,
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL DATASET STATS ===")
    print(json.dumps(stats["splits"], ensure_ascii=False, indent=2))
    print(f"Total rows written: {stats['total_dataset_rows']}")


if __name__ == "__main__":
    main()
