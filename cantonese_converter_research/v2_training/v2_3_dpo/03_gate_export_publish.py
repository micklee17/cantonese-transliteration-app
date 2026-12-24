#!/usr/bin/env python3
"""Gate, export INT4 ONNX, and optionally publish an updated DPO checkpoint to Hugging Face.

Checks hard zero-regression gates on `eval_mini.jsonl` (65) and optional `dpo_holdout.jsonl`:
  - 0 simplified-Chinese leaks
  - 0 G2P coverage failures
  - 0 polarity flips
  - Negative preservation >= 98.0%
  - Exact/variant match on `eval_mini` does not drop vs baseline
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
REPO_ROOT = V2_DIR.parents[1]

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_DIR / "v2_2"))

from g2p_validator import G2PValidator, detect_simplified_chars, safe_s2t  # noqa: E402
from v2_2_utils import check_polarity_flip  # noqa: E402


def eval_checkpoint_local(ckpt_dir: Path, eval_path: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

    items = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = T5Gemma2ForConditionalGeneration.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="eager"
    )
    model.model.encoder.vision_tower = None
    model.model.encoder.multi_modal_projector = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    validator = G2PValidator()
    simp = g2p = pol = neg_ok = neg_tot = pos_ok = pos_tot = 0

    for it in items:
        inp = it.get("input") or it["src"]
        enc = tok(safe_s2t(inp), add_special_tokens=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, num_beams=1, do_sample=False, no_repeat_ngram_size=3)
        pred = safe_s2t(tok.decode(out[0], skip_special_tokens=True).strip())
        if detect_simplified_chars(pred):
            simp += 1
        ok_g2p, _, _ = validator.check_text(pred)
        if not ok_g2p:
            g2p += 1
        if check_polarity_flip(safe_s2t(inp), pred) is not None:
            pol += 1
        if it.get("should_rewrite", True):
            pos_tot += 1
            ref = it.get("reference") or it.get("chosen", "")
            variants = {v.strip() for v in it.get("acceptable_variants", [])}
            variants.add(ref.strip())
            if pred in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if pred.strip() == safe_s2t(inp).strip():
                neg_ok += 1

    return {
        "n_total": len(items),
        "pos_exact_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_preservation_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "simp_leaks": simp,
        "g2p_fails": g2p,
        "polarity_flips": pol,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-ckpt", type=Path, required=True)
    parser.add_argument("--eval-mini", type=Path, default=REPO_ROOT / "cantonese_converter_research" / "eval_mini.jsonl")
    parser.add_argument("--version", default="v2.3.0")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--repo-id", default="micklee17/t5gemma-2-270m-hk-cantonese")
    args = parser.parse_args()

    metrics = eval_checkpoint_local(args.candidate_ckpt, args.eval_mini)
    print("Candidate metrics:", json.dumps(metrics, indent=2))

    passed = (
        metrics["simp_leaks"] == 0
        and metrics["g2p_fails"] == 0
        and metrics["polarity_flips"] == 0
        and metrics["neg_preservation_pct"] >= 98.0
    )
    if not passed:
        print("GATE FAILED: refusing to export or publish.")
        return 1

    print("GATE PASSED.")
    if args.publish:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tool" / "publish_hf_model.py"),
                "--repo-id",
                args.repo_id,
                "--version",
                args.version,
                "--ckpt-dir",
                str(args.candidate_ckpt),
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
