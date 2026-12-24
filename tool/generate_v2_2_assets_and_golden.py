#!/usr/bin/env python3
"""Generate V2.2 Flutter assets (`l1_l2_deterministic_rules.json`, `safe_s2t_table.json`)
and the cross-language BPE tokenizer golden fixture (`test/fixtures/t5gemma2_tokenizer_golden.json`).
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

import opencc
from tokenizers import Tokenizer


def build_safe_s2t_table(out_path: pathlib.Path) -> None:
    occ_dir = pathlib.Path(opencc.__file__).parent / "dictionary"

    st_chars: dict[str, str] = {}
    for line in (occ_dir / "STCharacters.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        k, v = line.split("\t")
        first_v = v.split(" ")[0]
        if k != first_v:
            st_chars[k] = first_v

    def char_conv(s: str) -> str:
        return "".join(st_chars.get(c, c) for c in s)

    all_phrases: dict[str, str] = {}
    for line in (occ_dir / "STPhrases.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        k, v = line.split("\t")
        all_phrases[k] = v.split(" ")[0]

    # Keep phrases whose output differs from per-character conversion, PLUS any
    # longer OpenCC phrase containing a differing phrase so longest-match forward
    # lookup preserves OpenCC's shadowing behavior identically.
    diff_phrases = {k: v for k, v in all_phrases.items() if v != char_conv(k)}
    diff_keys = set(diff_phrases.keys())
    kept_phrases = dict(diff_phrases)

    for k, v in all_phrases.items():
        if k in kept_phrases:
            continue
        n = len(k)
        found = False
        for i in range(n):
            for j in range(i + 2, n + 1):
                if k[i:j] in diff_keys:
                    found = True
                    break
            if found:
                break
        if found:
            kept_phrases[k] = v

    payload = {
        "chars": st_chars,
        "phrases": kept_phrases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"Generated {out_path} "
        f"(chars={len(st_chars)}, phrases={len(kept_phrases)}, "
        f"bytes={out_path.stat().st_size})"
    )


def build_tokenizer_golden(
    tok_path: pathlib.Path,
    eval_mini_path: pathlib.Path,
    out_path: pathlib.Path,
) -> None:
    tok = Tokenizer.from_file(str(tok_path))
    items = [
        json.loads(line)
        for line in eval_mini_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    eval_entries = []
    for it in items:
        inp = it["input"]
        ref = it["reference"]
        inp_enc = tok.encode(inp, add_special_tokens=True)
        ref_enc = tok.encode(ref, add_special_tokens=True)
        eval_entries.append(
            {
                "id": it["id"],
                "should_rewrite": bool(it["should_rewrite"]),
                "input": inp,
                "input_ids": inp_enc.ids,
                "input_decoded": tok.decode(inp_enc.ids, skip_special_tokens=True),
                "reference": ref,
                "reference_ids": ref_enc.ids,
                "reference_decoded": tok.decode(ref_enc.ids, skip_special_tokens=True),
                "acceptable_variants": it.get("acceptable_variants", []),
            }
        )

    edge_inputs = [
        "A1 鮮蝦雲吞麵 HK$52",
        "𨋢壞咗啦！",
        "  double  space  test ",
        "Hello, world!\n第二行",
        "",
    ]
    edge_cases = []
    for text in edge_inputs:
        enc = tok.encode(text, add_special_tokens=True)
        edge_cases.append(
            {
                "text": text,
                "ids": enc.ids,
                "decoded_skip_special": tok.decode(enc.ids, skip_special_tokens=True),
                "decoded_keep_special": tok.decode(enc.ids, skip_special_tokens=False),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "eval_mini_count": len(eval_entries),
                "eval_mini": eval_entries,
                "edge_cases": edge_cases,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Generated {out_path} (eval_mini={len(eval_entries)}, edge_cases={len(edge_cases)})")


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    release_dir = repo / "cantonese_converter_research" / "v2_training" / "exports" / "v2_2_release"
    rules_src = release_dir / "l1_l2_deterministic_rules.json"
    rules_dst = repo / "assets" / "data" / "l1_l2_deterministic_rules.json"
    rules_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rules_src, rules_dst)
    print(f"Copied {rules_src} -> {rules_dst}")

    build_safe_s2t_table(repo / "assets" / "data" / "safe_s2t_table.json")
    build_tokenizer_golden(
        tok_path=release_dir / "tokenizer.json",
        eval_mini_path=repo / "cantonese_converter_research" / "eval_mini.jsonl",
        out_path=repo / "test" / "fixtures" / "t5gemma2_tokenizer_golden.json",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
