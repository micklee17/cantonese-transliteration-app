#!/usr/bin/env python3
"""Stage 3 (V2.2): Assemble `exports/v2_2_release/` for `T5Gemma-2-270m-270m`
Text-Only 18k Pruned INT4 MatMulNBits + INT8 Gather ONNX & Run Smoke Test.

Usage:
  /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/08_package_v2_2_release.py
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
V2_1_DIR = V2_DIR / "v2_1"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))
sys.path.insert(0, str(V2_2_DIR))

import g2p_validator as gv
from g2p_validator import G2PValidator, detect_simplified_chars
from t5gemma2_onnx_runner import T5Gemma2OnnxRunner
from v2_2_utils import (
    POLARITY_RULES_SPEC,
    HybridCantonesePipelineV22,
    apply_no_repeat_ngram_mask,
    check_polarity_flip,
    l1_deterministic_fallback,
)

_v21_pipe_mod = importlib.import_module("06_hybrid_pipeline_and_eval_v2_1")
L1_HK_LEXICAL_POSTGUARD = _v21_pipe_mod.L1_HK_LEXICAL_POSTGUARD

INTEGRATION_DOC = """# V2.2 Production Release: T5Gemma-2-270m-270m Text-Only 18k Pruned INT4 ONNX

## 1. Release Package Summary
- **Model Architecture**: Text-only stripped `T5Gemma-2-270m-270m` (`18E + 18D`, `hidden_size=640`, `num_attention_heads=4`, `num_key_value_heads=1`, `head_dim=256`, `sliding_window=512`, `layer_types` 5:1 sliding/full).
- **Vocabulary Compression**: Lossless BPE pruning `262,144 -> 18,048` (`merges 514,906 -> 10,348`, 0 `[UNK]` across `eval_mini` & `Test`, 65/65 BF16 parity).
- **Quantization**: Weight-only `MatMulNBits` 4-bit (`block_size=32`, symmetric, `accuracy_level=4`) + dynamic `QUInt8` `Gather` embeddings.
- **On-Disk Footprint**: `153.30 MB` (`encoder_model_quantized.onnx` ~75.0 MB + `decoder_model_quantized.onnx` ~78.3 MB).
- **Runtime Requirements**: ONNX Runtime / ONNX Runtime Mobile `>= 1.18` with `com.microsoft` contrib ops (`MatMulNBits`) enabled on CPU Execution Provider.

## 2. Included Files
- `encoder_model_quantized.onnx`: 18-layer bidirectional text encoder + precomputed decoder cross-attention K/V projections (`cross_k_0..17`, `cross_v_0..17`).
- `decoder_model_quantized.onnx`: Single unified autoregressive step graph accepting both empty step-0 self-KV (`P=0`) and cached step-t self-KV (`P=t`).
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`: Pruned `18,048`-token Gemma BPE tokenizer (`<pad>=0`, `<eos>=1`, `<bos>=2`, `<unk>=3`).
- `config.json`, `generation_config.json`: Pruned model configuration (`vocab_size=18048`).
- `l1_l2_deterministic_rules.json`: Safe `s2t` protection tables, L1 HK lexical post-guard rules, V2.2 Polarity/Antonym Guard rules, and decoding constraints.

## 3. Exact ONNX Tensor Signatures

### A. Encoder Session (`encoder_model_quantized.onnx`)
- **Inputs**:
  - `input_ids`: `int64[1, S_enc]` (`<bos>=2` prepended, truncated to `<= 64`)
  - `attention_mask`: `int64[1, S_enc]` (`1` for real tokens)
- **Outputs**:
  - `cross_k_0 .. cross_k_17`: `float32[1, 1, S_enc, 256]`
  - `cross_v_0 .. cross_v_17`: `float32[1, 1, S_enc, 256]`

### B. Unified Decoder Session (`decoder_model_quantized.onnx`)
- **Inputs**:
  - `input_ids`: `int64[1, 1]` (`[[2]]` at `step=0`, `[[prev_tok]]` at `step>0`)
  - `position_ids`: `int64[1, 1]` (`[[step]]`)
  - `encoder_attention_mask`: `int64[1, S_enc]`
  - `past_self_k_0 .. past_self_k_17`: `float32[1, 1, P, 256]` (`P=0` at `step=0`)
  - `past_self_v_0 .. past_self_v_17`: `float32[1, 1, P, 256]` (`P=0` at `step=0`)
  - `cross_k_0 .. cross_k_17`: `float32[1, 1, S_enc, 256]` (from encoder, reused unchanged across all steps)
  - `cross_v_0 .. cross_v_17`: `float32[1, 1, S_enc, 256]` (from encoder, reused unchanged across all steps)
- **Outputs**:
  - `logits`: `float32[1, 1, 18048]`
  - `present_self_k_0 .. present_self_k_17`: `float32[1, 1, P+1, 256]`
  - `present_self_v_0 .. present_self_v_17`: `float32[1, 1, P+1, 256]`

## 4. End-to-End Hybrid Pipeline Order
1. **L0 Exact Whitelist & Pure Cantonese Short-Circuit**: Immediate passthrough + safe `s2t` (`~0.057 ms`).
2. **L1-1 Colloquial Cache (`colloquial_cache.json`)**: Normalized lookup + trailing punctuation preservation.
3. **L1-2 Unified Safe `s2t`**: Convert Simplified -> HK Traditional while protecting `PROTECTED_HK_CHARS` / `_S2T_PROTECTED_PAIRS` / `_HK_PHRASE_SAFEGUARDS`.
4. **L2 Quantized ONNX Autoregressive Inference**:
   - Greedy decode up to `min(60, max(16, int(len(src) * 1.8) + 8))` tokens, stopping at `eos_token_id=1`.
   - Enforce **`no_repeat_ngram_size=3`** logit masking over the generated prefix (`[bos, ...]`).
5. **Post-L2 Guards (Deterministic)**:
   - Length ratio guard: fall back to L1 if empty or `out/in < 0.5` or `out/in > 1.8`.
   - L1 HK lexical post-guard (`L1_HK_LEXICAL_POSTGUARD` applied when `pred != src_s2t`).
   - **Polarity / Antonym Guard**: Check `polarity_rules` (open/close, temporal, up/down, left/right, buy/sell, existence negation); on trigger, discard hallucinated L2 output and return safe L1 rewrite.
"""


class ReleaseOnnxRunner(T5Gemma2OnnxRunner):
    """Loads explicitly named `encoder_model_quantized.onnx` & `decoder_model_quantized.onnx` directly from release dir."""

    def __init__(self, release_dir: Path, threads: int = 4) -> None:
        self.tok = Tokenizer.from_file(str(release_dir / "tokenizer.json"))
        self.bos_id = self.tok.token_to_id("<bos>")
        self.eos_id = self.tok.token_to_id("<eos>")
        assert self.bos_id == 2 and self.eos_id == 1
        self.no_repeat_ngram_size = 3
        self.num_layers = 18
        self.head_dim = 256

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(str(release_dir / "encoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(release_dir / "decoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.enc_out_names = [o.name for o in self.enc_sess.get_outputs()]
        self.dec_out_names = [o.name for o in self.dec_sess.get_outputs()]


def main() -> None:
    src_onnx = V2_DIR / "exports" / "t5gemma2_270m_v2_2" / "onnx_int4_rtn"
    src_ckpt = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_pruned"
    rel_dir = V2_DIR / "exports" / "v2_2_release"
    rel_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy quantized ONNX & tokenizer/config assets
    shutil.copy2(src_onnx / "encoder_model.onnx", rel_dir / "encoder_model_quantized.onnx")
    shutil.copy2(src_onnx / "decoder_model.onnx", rel_dir / "decoder_model_quantized.onnx")
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "config.json"):
        fp = src_ckpt / fn
        if fp.exists():
            shutil.copy2(fp, rel_dir / fn)
    if not (rel_dir / "special_tokens_map.json").exists():
        (rel_dir / "special_tokens_map.json").write_text(
            json.dumps(
                {
                    "bos_token": "<bos>",
                    "eos_token": "<eos>",
                    "pad_token": "<pad>",
                    "unk_token": "<unk>",
                    "mask_token": "<mask>",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # 2. Export L1 + L2 deterministic rules JSON
    rules_payload = {
        "model_version": "v2_2_t5gemma2_270m_textonly_18k_int4_rtn",
        "decoding_params": {
            "bos_token_id": 2,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "no_repeat_ngram_size": 3,
            "max_src_tokens": 64,
            "length_ratio_bounds": [0.5, 1.8],
        },
        "safe_s2t_protected_chars": sorted(gv.PROTECTED_HK_CHARS),
        "safe_s2t_protected_pairs": sorted([list(p) for p in gv._S2T_PROTECTED_PAIRS]),
        "hk_phrase_safeguards": list(gv._HK_PHRASE_SAFEGUARDS),
        "rare_char_replacements": dict(gv.RARE_CHAR_REPLACEMENTS),
        "l1_hk_lexical_postguard": [[old, new] for old, new in L1_HK_LEXICAL_POSTGUARD],
        "polarity_rules": POLARITY_RULES_SPEC,
    }
    (rel_dir / "l1_l2_deterministic_rules.json").write_text(
        json.dumps(rules_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Write integration documentation
    (rel_dir / "FLUTTER_ONNX_INTEGRATION.md").write_text(INTEGRATION_DOC, encoding="utf-8")

    # 4. Smoke test directly from exports/v2_2_release/
    print(f"=== Smoke Testing Release Package at {rel_dir} ===", flush=True)
    runner = ReleaseOnnxRunner(rel_dir, threads=4)
    pipe = HybridCantonesePipelineV22(runner=runner)
    validator = G2PValidator()

    test_cases = [
        ("dining_pos", "这个菜还有吗", True),
        ("inversion_pos", "这家的冻奶茶比那家的好喝多了。", True),
        ("negative_dish", "楊枝甘露", False),
        ("pure_cantonese", "我頭先已經食咗飯喇，唔該晒。", False),
        ("complex_pos", "昨晚睡得不好，今天很累", True),
    ]
    for tag, inp, is_pos in test_cases:
        out, stage, ttft_ms, total_ms = pipe.run_single(inp)
        simp = detect_simplified_chars(out)
        ok_g2p, miss, unm = validator.check_text(out)
        assert not simp, f"Simplified leak in {tag}: {out} ({simp})"
        assert ok_g2p, f"G2P fail in {tag}: {out} ({miss}, {unm})"
        if not is_pos:
            assert out == inp or stage in ("whitelist", "pureCantonese"), f"Negative drift in {tag}: {inp} -> {out}"
        print(f"  [{tag:14s} | {stage:13s} | ttft={ttft_ms:5.1f}ms tot={total_ms:5.1f}ms] {inp} -> {out}", flush=True)

    # Synthetic polarity guard check
    flip_reason = check_polarity_flip("請在下一個紅綠燈左轉。", "唔該喺下一個紅綠燈右轉。")
    assert flip_reason == "side_flip(left->right)", f"Unexpected polarity check result: {flip_reason}"
    fb = l1_deterministic_fallback("請在下一個紅綠燈左轉。")
    print(f"  [polarity_guard_smoke] caught={flip_reason} | fallback={fb}", flush=True)

    # File inventory
    inventory = {p.name: round(p.stat().st_size / (1024 ** 2), 3) for p in sorted(rel_dir.iterdir()) if p.is_file()}
    onnx_total_mb = round(inventory["encoder_model_quantized.onnx"] + inventory["decoder_model_quantized.onnx"], 2)
    print("\nRelease Inventory (MB):", json.dumps({"onnx_total_mb": onnx_total_mb, "files_mb": inventory}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
