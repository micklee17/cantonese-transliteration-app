#!/usr/bin/env python3
"""Stage 1.5 (V2.1): Merge scrubbed base train (32,000) + 5,000 gold complex inversions
+ 1,250 clean commercially-compliant negatives -> `data_v2_1/train.jsonl` (38,250, 20.0% neg).

Also validates `data_v2_1/{val,test}.jsonl` (0% simplified, 0% G2P fail, zero eval/test leakage)
and emits `data_v2_1/v2_1_dataset_stats.json`.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
RESEARCH_DIR = V2_DIR.parent
DATA_V20_DIR = V2_DIR / "data"
DATA_V21_DIR = V2_DIR / "data_v2_1"
sys.path.insert(0, str(V2_DIR))

from g2p_validator import (
    G2PValidator,
    canonicalize_hk_orthography,
    detect_simplified_chars,
    safe_s2t,
)

PUNCT_STRIP = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；：、·"


def norm_key(s: str) -> str:
    return re.sub(r"\s+", "", s).strip(PUNCT_STRIP)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    rng = random.Random(42)
    validator = G2PValidator()

    base_train = load_jsonl(DATA_V21_DIR / "base_train.jsonl")
    val_rows = load_jsonl(DATA_V21_DIR / "val.jsonl")
    test_rows = load_jsonl(DATA_V21_DIR / "test.jsonl")
    inv_5k = load_jsonl(DATA_V21_DIR / "polished_inversions_5k.jsonl")
    eval_items = load_jsonl(RESEARCH_DIR / "eval_mini.jsonl")

    # Forbidden set to keep train strictly disjoint from val, test, eval_mini, and existing train
    heldout_keys: set[str] = set()
    for it in eval_items:
        heldout_keys.add(norm_key(it["input"]))
        heldout_keys.add(norm_key(safe_s2t(it["input"])))
        heldout_keys.add(norm_key(it["reference"]))
        for v in it.get("acceptable_variants", []):
            heldout_keys.add(norm_key(v))
    for r in val_rows + test_rows:
        heldout_keys.add(norm_key(r["src"]))
        heldout_keys.add(norm_key(r["tgt"]))
        if "orig_src" in r:
            heldout_keys.add(norm_key(r["orig_src"]))

    # Remove any base_train rows whose s2t-normalized `src` collides with heldout sets
    # (catches V2.0 Simp-vs-Trad duplicates like `这个多少钱` vs `這個多少錢`) or intra-split dups
    clean_base_train: list[dict[str, Any]] = []
    seen_base_src: set[str] = set()
    dropped_heldout = 0
    dropped_dup = 0
    for r in base_train:
        sk = norm_key(r["src"])
        if sk in heldout_keys:
            dropped_heldout += 1
            continue
        if sk in seen_base_src:
            dropped_dup += 1
            continue
        seen_base_src.add(sk)
        clean_base_train.append(r)
    print(f"[merge] base_train filtered: kept={len(clean_base_train)} | dropped_heldout={dropped_heldout} | dropped_intra_dup={dropped_dup}")
    base_train = clean_base_train

    existing_train_keys: set[str] = set()
    for r in base_train + inv_5k:
        existing_train_keys.add(norm_key(r["src"]))
        existing_train_keys.add(norm_key(r["tgt"]))

    # Collect 1,250 strictly clean unused negatives (target ~30% entities + 70% pure Cantonese)
    entity_cands: list[dict[str, Any]] = []
    cantonese_cands: list[dict[str, Any]] = []

    raw_negs = DATA_V20_DIR / "raw" / "negatives.jsonl"
    if raw_negs.exists():
        for r in load_jsonl(raw_negs):
            txt = str(r.get("tgt") or r.get("src") or "").strip()
            src = safe_s2t(txt)
            k = norm_key(src)
            if not k or k in heldout_keys or k in existing_train_keys or len(src) < 2 or len(src) > 32:
                continue
            if detect_simplified_chars(src):
                continue
            if not validator.check_text(src)[0]:
                continue
            cat = str(r.get("category", "negative_entity"))
            item = {
                "src": src,
                "tgt": src,
                "category": cat,
                "should_rewrite": False,
                "is_inversion": False,
                "source": r.get("source", "v20_neg_pool"),
                "src_style": "hk_traditional",
            }
            existing_train_keys.add(k)
            if "entity" in cat or "dish" in cat:
                entity_cands.append(item)
            else:
                cantonese_cands.append(item)

    for src_file, default_cat in [
        (DATA_V20_DIR / "seeds" / "hk_entities.jsonl", "negative_entity"),
        (DATA_V20_DIR / "seeds" / "already_cantonese_pool.jsonl", "negative_already_cantonese"),
    ]:
        if not src_file.exists():
            continue
        for r in load_jsonl(src_file):
            txt = str(r.get("text") or r.get("src") or "").strip()
            src = safe_s2t(canonicalize_hk_orthography(txt, is_positive_target=False, validator=validator))
            k = norm_key(src)
            if not k or k in heldout_keys or k in existing_train_keys or len(src) < 2 or len(src) > 30:
                continue
            if detect_simplified_chars(src) or not validator.check_text(src)[0]:
                continue
            existing_train_keys.add(k)
            item = {
                "src": src,
                "tgt": src,
                "category": str(r.get("category", default_cat)),
                "should_rewrite": False,
                "is_inversion": False,
                "source": str(r.get("source", src_file.stem)),
                "src_style": "hk_traditional",
            }
            if default_cat == "negative_entity":
                entity_cands.append(item)
            else:
                cantonese_cands.append(item)

    rng.shuffle(entity_cands)
    rng.shuffle(cantonese_cands)
    cur_pos = sum(1 for r in (base_train + inv_5k) if r["should_rewrite"])
    cur_neg = sum(1 for r in (base_train + inv_5k) if not r["should_rewrite"])
    # Target exact 20.0% negative ratio -> neg = pos / 4
    needed_neg = max(0, round(cur_pos / 4) - cur_neg)
    ent_take = entity_cands[: min(350, len(entity_cands), needed_neg)]
    cant_take = cantonese_cands[: (needed_neg - len(ent_take))]
    extra_negs = ent_take + cant_take
    assert len(extra_negs) == needed_neg, f"Insufficient clean negatives: {len(extra_negs)} < {needed_neg}"
    for i, r in enumerate(extra_negs):
        r["id"] = f"v21_neg_{i:05d}"

    full_train = base_train + inv_5k + extra_negs
    rng.shuffle(full_train)

    # Final closed-loop assertions across train / val / test
    stats: dict[str, Any] = {}
    for split_name, rows in [("train", full_train), ("val", val_rows), ("test", test_rows)]:
        pos = sum(1 for r in rows if r["should_rewrite"])
        neg = sum(1 for r in rows if not r["should_rewrite"])
        inv = sum(1 for r in rows if r.get("is_inversion"))
        src_simp = sum(1 for r in rows if detect_simplified_chars(r["src"]))
        tgt_simp = sum(1 for r in rows if detect_simplified_chars(r["tgt"]))
        tgt_g2p_fail = sum(1 for r in rows if not validator.check_text(r["tgt"])[0])
        assert src_simp == 0, f"{split_name} has {src_simp} src simplified leaks!"
        assert tgt_simp == 0, f"{split_name} has {tgt_simp} tgt simplified leaks!"
        assert tgt_g2p_fail == 0, f"{split_name} has {tgt_g2p_fail} tgt G2P failures!"
        stats[split_name] = {
            "total": len(rows),
            "positive": pos,
            "negative": neg,
            "negative_pct": round(100.0 * neg / len(rows), 2),
            "inversions": inv,
            "src_simplified_leak": src_simp,
            "tgt_simplified_leak": tgt_simp,
            "tgt_g2p_fail": tgt_g2p_fail,
            "by_category": dict(Counter(r.get("category", "unknown") for r in rows)),
        }

    # Verify zero overlap between train and test/eval_mini
    train_keys = {norm_key(r["src"]) for r in full_train}
    eval_keys = {norm_key(safe_s2t(it["input"])) for it in eval_items}
    test_keys = {norm_key(r["src"]) for r in test_rows}
    assert len(train_keys & eval_keys) == 0, f"Overlap train vs eval_mini: {train_keys & eval_keys}"
    assert len(train_keys & test_keys) == 0, f"Overlap train vs test: {len(train_keys & test_keys)}"

    save_jsonl(DATA_V21_DIR / "train.jsonl", full_train)
    (DATA_V21_DIR / "v2_1_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== V2.1 Merged Dataset Complete ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
