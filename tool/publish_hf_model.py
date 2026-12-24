#!/usr/bin/env python3
"""Assemble and publish `micklee17/t5gemma-2-270m-hk-cantonese` to Hugging Face.

Produces a clean, standards-compliant Hugging Face model repository:
  - Root: model.safetensors (BF16 text-only, 18k pruned vocab), config.json,
    generation_config.json, tokenizer.json, tokenizer_config.json,
    special_tokens_map.json, manifest.json, README.md (EN / 繁體中文)
  - onnx/: encoder_model_quantized.onnx, decoder_model_quantized.onnx (INT4)

Usage:
  python tool/publish_hf_model.py --stage-only
  python tool/publish_hf_model.py --repo-id micklee17/t5gemma-2-270m-hk-cantonese --version v2.2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT_DIR = (
    REPO_ROOT
    / "cantonese_converter_research"
    / "v2_training"
    / "checkpoints"
    / "t5gemma2_270m_v2_2_pruned"
)
DEFAULT_ONNX_DIR = (
    REPO_ROOT / "cantonese_converter_research" / "v2_training" / "exports" / "v2_2_release"
)
DEFAULT_STAGE_DIR = (
    REPO_ROOT
    / "cantonese_converter_research"
    / "v2_training"
    / "exports"
    / "hf_release_t5gemma2_hk_cantonese"
)
DEFAULT_EVAL_JSON = (
    REPO_ROOT
    / "cantonese_converter_research"
    / "v2_training"
    / "v2_2"
    / "v2_2_t5gemma2_onnx_eval.json"
)

MODEL_CARD_TEMPLATE = """---
license: gemma
language:
  - zh
  - yue
base_model: google/t5gemma-2-270m-270m
pipeline_tag: translation
library_name: transformers
tags:
  - cantonese
  - hong-kong
  - traditional-chinese
  - seq2seq
  - t5gemma2
  - onnx
  - int4
  - quantization
---

# t5gemma-2-270m-hk-cantonese

**English** | [繁體中文](#繁體中文)

---

## English

Text-only, vocabulary-pruned **T5Gemma-2 (270M encoder–decoder)** fine-tuned to rewrite **Standard Written Chinese (Simplified or Traditional)** into natural **Hong Kong colloquial Cantonese (Traditional Chinese)**.

- **Architecture**: `T5Gemma2ForConditionalGeneration` (18 encoder + 18 decoder layers, `hidden_size=640`, `num_attention_heads=4`, `num_key_value_heads=1`, `head_dim=256`, `sliding_window=512`), vision tower removed.
- **Vocabulary**: Lossless BPE pruning `262,144 → 18,048` tokens (`10,348` merges, UTF-8 byte fallback retained, `65/65` BF16 parity on `eval_mini`).
- **Parameters**: `212.2M` unique text-only parameters (down from `368.4M` before pruning).
- **Release**: `{version}` (BF16 safetensors at root; INT4 `MatMulNBits` + QUInt8 `Gather` ONNX in `onnx/`).

### Repository Layout

| Path | Description | Size |
| :--- | :--- | ---: |
| `model.safetensors` | BF16 text-only weights (18k pruned vocab) | {safetensors_mb:.1f} MB |
| `onnx/encoder_model_quantized.onnx` | INT4 bidirectional encoder + precomputed cross-K/V | {enc_mb:.1f} MB |
| `onnx/decoder_model_quantized.onnx` | INT4 unified single-step KV-cache decoder | {dec_mb:.1f} MB |
| `tokenizer.json` | Pruned 18,048-token Gemma BPE tokenizer | {tok_mb:.2f} MB |
| `manifest.json` | Version metadata and SHA-256 checksums | — |

### Evaluation (INT4 ONNX)

| Split | Mode | Acceptable ↑ | Neg. Preservation ↑ | chrF++ ↑ | Simplified Leak ↓ | G2P Fail ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eval_mini` (65) | Model only | {bare_em_acc:.1f}% | {bare_em_neg:.1f}% | {bare_em_chrf:.2f} | {bare_em_simp} | {bare_em_g2p} |
| `eval_mini` (65) | Hybrid pipeline | {hyb_em_acc:.1f}% | {hyb_em_neg:.1f}% | {hyb_em_chrf:.2f} | {hyb_em_simp} | {hyb_em_g2p} |
| `test_1000` (1,000) | Model only | {bare_t_acc:.2f}% | {bare_t_neg:.1f}% | {bare_t_chrf:.2f} | {bare_t_simp} | {bare_t_g2p} |
| `test_1000` (1,000) | Hybrid pipeline | {hyb_t_acc:.2f}% | {hyb_t_neg:.1f}% | {hyb_t_chrf:.2f} | {hyb_t_simp} | {hyb_t_g2p} |

CPU latency (`onnxruntime`, INT4, `eval_mini`):
- **4 threads**: TTFT P50 `{l2_4t_ttft:.2f} ms`, total P50 `{l2_4t_p50:.2f} ms`, P95 `{l2_4t_p95:.2f} ms`
- **1 thread**: total P50 `{l2_1t_p50:.2f} ms`

### Quick Start

#### Transformers (BF16)

```python
import torch
from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = T5Gemma2ForConditionalGeneration.from_pretrained(
    repo_id,
    dtype=torch.bfloat16,
    attn_implementation="eager",
)
# Vision submodules are absent from this text-only checkpoint.
model.model.encoder.vision_tower = None
model.model.encoder.multi_modal_projector = None
model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

text = "一杯冰檸檬茶，少糖"
inputs = tokenizer(text, add_special_tokens=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=60,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
    )
print(tokenizer.decode(out[0], skip_special_tokens=True).strip())
```

#### ONNX Runtime (`onnx/` INT4)

Requires ONNX Runtime `>= 1.18` with `com.microsoft.MatMulNBits` support (or `onnxruntime-web` with WebGPU):

- **Encoder inputs**: `input_ids` (`int64[1, S]`), `attention_mask` (`int64[1, S]`) → outputs `cross_k_0..17`, `cross_v_0..17` (`float32[1, 1, S, 256]`)
- **Decoder inputs**: `input_ids` (`int64[1, 1]`, start `<bos>=2`), `position_ids` (`int64[1, 1]`), `encoder_attention_mask` (`int64[1, S]`), `past_self_k_0..17`, `past_self_v_0..17` (`float32[1, 1, P, 256]`, `P=0` at step 0), `cross_k_0..17`, `cross_v_0..17` → outputs `logits` (`float32[1, 1, 18048]`), `present_self_k_0..17`, `present_self_v_0..17`
- **Decoding**: greedy with `no_repeat_ngram_size=3`, stop at `<eos>=1` (`<pad>=0`, `<bos>=2`, `<unk>=3`).

### Intended Use & Limitations

- Designed for short daily sentences (dining, transit, shopping, travel; `max_src_tokens=64`).
- Traditional Chinese inputs work best; for Simplified Chinese inputs, apply HK-safe Simplified-to-Traditional normalization before inference for optimal entity preservation.
- Known failure modes include occasional character omission on rare proper nouns or awkward phrasing on nested clauses.

### License & Attribution

- Distributed under the **Gemma Terms of Use** (`license: gemma`), derived from `google/t5gemma-2-270m-270m` (`jordimas/t5gemma-2-270m-270m`).

---

## 繁體中文

純文字、詞表無損剪枝的 **T5Gemma-2（270M Encoder–Decoder）** 模型，專門將**標準書面語中文（簡體／繁體）**改寫為自然的**香港粵語口語（繁體中文）**。

- **架構**：`T5Gemma2ForConditionalGeneration`（18 層編碼器 + 18 層解碼器，`hidden_size=640`，`num_attention_heads=4`，`num_key_value_heads=1`，`head_dim=256`，`sliding_window=512`），已移除視覺模組。
- **詞表剪枝**：BPE 詞表由 `262,144` 無損縮減至 `18,048`（保留 `10,348` 條 merge 與 UTF-8 byte-fallback，於 `eval_mini` 達成 `65/65` BF16 輸出一致）。
- **參數量**：純文字唯一參數 `212.2M`（剪枝前為 `368.4M`）。
- **版本**：`{version}`（根目錄提供 BF16 safetensors，`onnx/` 目錄提供 INT4 `MatMulNBits` + QUInt8 `Gather` ONNX）。

### 倉庫檔案結構

| 路徑 | 說明 | 大小 |
| :--- | :--- | ---: |
| `model.safetensors` | BF16 純文字權重（18k 剪枝詞表） | {safetensors_mb:.1f} MB |
| `onnx/encoder_model_quantized.onnx` | INT4 雙向編碼器 + 預計算 cross-K/V | {enc_mb:.1f} MB |
| `onnx/decoder_model_quantized.onnx` | INT4 統一單步 KV-cache 解碼器 | {dec_mb:.1f} MB |
| `tokenizer.json` | 剪枝後 18,048-token Gemma BPE 分詞器 | {tok_mb:.2f} MB |
| `manifest.json` | 版本資訊與 SHA-256 校驗碼 | — |

### 評測結果（INT4 ONNX）

| 評測集 | 模式 | 可接受率 ↑ | 負樣本保真 ↑ | chrF++ ↑ | 簡體洩漏 ↓ | G2P 失敗 ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eval_mini` (65) | 純模型 | {bare_em_acc:.1f}% | {bare_em_neg:.1f}% | {bare_em_chrf:.2f} | {bare_em_simp} | {bare_em_g2p} |
| `eval_mini` (65) | 混合管線 | {hyb_em_acc:.1f}% | {hyb_em_neg:.1f}% | {hyb_em_chrf:.2f} | {hyb_em_simp} | {hyb_em_g2p} |
| `test_1000` (1,000) | 純模型 | {bare_t_acc:.2f}% | {bare_t_neg:.1f}% | {bare_t_chrf:.2f} | {bare_t_simp} | {bare_t_g2p} |
| `test_1000` (1,000) | 混合管線 | {hyb_t_acc:.2f}% | {hyb_t_neg:.1f}% | {hyb_t_chrf:.2f} | {hyb_t_simp} | {hyb_t_g2p} |

CPU 延遲（`onnxruntime`，INT4，`eval_mini`）：
- **4 執行緒**：首字 P50 `{l2_4t_ttft:.2f} ms`，總耗時 P50 `{l2_4t_p50:.2f} ms`，P95 `{l2_4t_p95:.2f} ms`
- **1 執行緒**：總耗時 P50 `{l2_1t_p50:.2f} ms`

### 快速開始

#### Transformers（BF16）

```python
import torch
from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

repo_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = T5Gemma2ForConditionalGeneration.from_pretrained(
    repo_id,
    dtype=torch.bfloat16,
    attn_implementation="eager",
)
# 本權重為純文字版本，載入後可移除未使用的視覺模組
model.model.encoder.vision_tower = None
model.model.encoder.multi_modal_projector = None
model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

text = "一杯冰檸檬茶，少糖"
inputs = tokenizer(text, add_special_tokens=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=60,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
    )
print(tokenizer.decode(out[0], skip_special_tokens=True).strip())
```

#### ONNX Runtime（`onnx/` INT4）

需使用支援 `com.microsoft.MatMulNBits` 的 ONNX Runtime `>= 1.18`（或支援 WebGPU 的 `onnxruntime-web`）：

- **編碼器輸入**：`input_ids`（`int64[1, S]`）、`attention_mask`（`int64[1, S]`）→ 輸出 `cross_k_0..17`、`cross_v_0..17`（`float32[1, 1, S, 256]`）
- **解碼器輸入**：`input_ids`（`int64[1, 1]`，起始 `<bos>=2`）、`position_ids`（`int64[1, 1]`）、`encoder_attention_mask`（`int64[1, S]`）、`past_self_k_0..17`、`past_self_v_0..17`（`float32[1, 1, P, 256]`，第 0 步 `P=0`）、`cross_k_0..17`、`cross_v_0..17` → 輸出 `logits`（`float32[1, 1, 18048]`）、`present_self_k_0..17`、`present_self_v_0..17`
- **解碼策略**：Greedy，`no_repeat_ngram_size=3`，遇到 `<eos>=1` 停止（`<pad>=0`、`<bos>=2`、`<unk>=3`）。

### 適用範圍與限制

- 針對日常短句設計（餐飲、交通、購物、旅遊，`max_src_tokens=64`）。
- 繁體中文輸入表現最佳；簡體輸入建議先進行香港用字安全的簡轉繁正規化。
- 罕見專有名詞或複雜倒裝句偶有漏字或不自然情況。

### 授權與致謝

- 依 **Gemma Terms of Use**（`license: gemma`）釋出，基於 `google/t5gemma-2-270m-270m`（`jordimas/t5gemma-2-270m-270m`）微調。
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stage_dir(
    ckpt_dir: Path,
    onnx_dir: Path,
    stage_dir: Path,
    eval_json: Path,
    repo_id: str,
    version: str,
) -> dict[str, Any]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "onnx").mkdir(parents=True, exist_ok=True)

    root_files = [
        ("model.safetensors", ckpt_dir / "model.safetensors"),
        ("config.json", ckpt_dir / "config.json"),
        ("generation_config.json", ckpt_dir / "generation_config.json"),
        ("tokenizer.json", ckpt_dir / "tokenizer.json"),
        ("tokenizer_config.json", ckpt_dir / "tokenizer_config.json"),
        ("special_tokens_map.json", onnx_dir / "special_tokens_map.json"),
    ]
    for dst_name, src_path in root_files:
        if not src_path.exists():
            raise FileNotFoundError(f"Missing required source file: {src_path}")
        shutil.copy2(src_path, stage_dir / dst_name)

    onnx_files = [
        ("encoder_model_quantized.onnx", onnx_dir / "encoder_model_quantized.onnx"),
        ("decoder_model_quantized.onnx", onnx_dir / "decoder_model_quantized.onnx"),
    ]
    for dst_name, src_path in onnx_files:
        if not src_path.exists():
            raise FileNotFoundError(f"Missing required ONNX file: {src_path}")
        shutil.copy2(src_path, stage_dir / "onnx" / dst_name)

    eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
    bare_em = eval_data["bare"]["eval_mini"]
    bare_t = eval_data["bare"]["test_1000"]
    hyb_em = eval_data["full_hybrid"]["eval_mini"]
    hyb_t = eval_data["full_hybrid"]["test_1000"]
    lat_4t = eval_data["latency"]["l2_cpu_4t_eval_mini"]
    lat_1t = eval_data["latency"]["l2_cpu_1t_eval_mini"]

    safetensors_mb = (stage_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    enc_mb = (stage_dir / "onnx" / "encoder_model_quantized.onnx").stat().st_size / (1024 * 1024)
    dec_mb = (stage_dir / "onnx" / "decoder_model_quantized.onnx").stat().st_size / (1024 * 1024)
    tok_mb = (stage_dir / "tokenizer.json").stat().st_size / (1024 * 1024)

    readme = MODEL_CARD_TEMPLATE.format(
        repo_id=repo_id,
        version=version,
        safetensors_mb=safetensors_mb,
        enc_mb=enc_mb,
        dec_mb=dec_mb,
        tok_mb=tok_mb,
        bare_em_acc=bare_em["pos_judge_acceptable_pct"],
        bare_em_neg=bare_em["neg_preservation_pct"],
        bare_em_chrf=bare_em["pos_chrf2"],
        bare_em_simp=bare_em["simplified_leak_count"],
        bare_em_g2p=bare_em["g2p_fail_count"],
        hyb_em_acc=hyb_em["pos_judge_acceptable_pct"],
        hyb_em_neg=hyb_em["neg_preservation_pct"],
        hyb_em_chrf=hyb_em["pos_chrf2"],
        hyb_em_simp=hyb_em["simplified_leak_count"],
        hyb_em_g2p=hyb_em["g2p_fail_count"],
        bare_t_acc=bare_t["pos_judge_acceptable_pct"],
        bare_t_neg=bare_t["neg_preservation_pct"],
        bare_t_chrf=bare_t["pos_chrf2"],
        bare_t_simp=bare_t["simplified_leak_count"],
        bare_t_g2p=bare_t["g2p_fail_count"],
        hyb_t_acc=hyb_t["pos_judge_acceptable_pct"],
        hyb_t_neg=hyb_t["neg_preservation_pct"],
        hyb_t_chrf=hyb_t["pos_chrf2"],
        hyb_t_simp=hyb_t["simplified_leak_count"],
        hyb_t_g2p=hyb_t["g2p_fail_count"],
        l2_4t_ttft=lat_4t["ttft_p50_ms"],
        l2_4t_p50=lat_4t["total_p50_ms"],
        l2_4t_p95=lat_4t["total_p95_ms"],
        l2_1t_p50=lat_1t["total_p50_ms"],
    )
    (stage_dir / "README.md").write_text(readme, encoding="utf-8")

    files_meta: dict[str, dict[str, Any]] = {}
    for rel in [
        "model.safetensors",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_quantized.onnx",
    ]:
        fp = stage_dir / rel
        files_meta[rel] = {
            "size_bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }

    manifest = {
        "repo_id": repo_id,
        "version": version,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": "google/t5gemma-2-270m-270m",
        "vocab_size": 18048,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "no_repeat_ngram_size": 3,
        "max_src_tokens": 64,
        "num_layers": 18,
        "head_dim": 256,
        "onnx": {
            "encoder": "onnx/encoder_model_quantized.onnx",
            "decoder": "onnx/decoder_model_quantized.onnx",
            "tokenizer": "tokenizer.json",
            "quantization": "int4_matmul_nbits_b32_sym_uint8_gather",
        },
        "metrics": {
            "eval_mini_hybrid_acceptable_pct": hyb_em["pos_judge_acceptable_pct"],
            "eval_mini_hybrid_neg_preservation_pct": hyb_em["neg_preservation_pct"],
            "test_1000_hybrid_acceptable_pct": hyb_t["pos_judge_acceptable_pct"],
            "test_1000_hybrid_neg_preservation_pct": hyb_t["neg_preservation_pct"],
            "l2_cpu_4t_p50_ms": lat_4t["total_p50_ms"],
        },
        "files": files_meta,
    }
    (stage_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def upload_to_hf(stage_dir: Path, repo_id: str, version: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release {version}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and publish HF model release.")
    parser.add_argument("--repo-id", default="micklee17/t5gemma-2-270m-hk-cantonese")
    parser.add_argument("--version", default="v2.2.0")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()

    manifest = build_stage_dir(
        ckpt_dir=args.ckpt_dir,
        onnx_dir=args.onnx_dir,
        stage_dir=args.stage_dir,
        eval_json=args.eval_json,
        repo_id=args.repo_id,
        version=args.version,
    )
    print(f"Staged {args.repo_id} ({manifest['version']}) at {args.stage_dir}")
    for name, info in manifest["files"].items():
        print(f"  - {name}: {info['size_bytes'] / (1024 * 1024):.2f} MB")

    if not args.stage_only:
        print(f"Uploading to Hugging Face Hub: {args.repo_id} ...")
        upload_to_hf(args.stage_dir, args.repo_id, args.version)
        print(f"Published: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
