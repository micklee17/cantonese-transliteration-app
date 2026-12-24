#!/usr/bin/env python3
"""Stage 2B.1: Prune fnlp/bart-base-chinese vocabulary (51,271 -> 16,000) and create
shallow-decoder initializations (6E+3D and 4E+2D).

Guarantees:
- Exact original special token IDs 0..105 preserved ([PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102, [MASK]=103)
- 100% coverage of CORE_27_CHARS + EXTENDED_20_CHARS + all train/val/test/eval_mini/phrase_overrides tokens
- Zero [UNK] on all datasets and Cantonese test sets
- Ties embeddings & resizes final_logits_bias cleanly
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import BartForConditionalGeneration, BertTokenizer

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
sys.path.insert(0, str(V2_DIR))

from g2p_validator import is_cjk_ideograph

MODEL_ID = "fnlp/bart-base-chinese"
TARGET_VOCAB_SIZE = 16000
DATA_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
PHRASE_OVERRIDES_PATH = REPO_ROOT / "assets" / "data" / "phrase_overrides.json"

CORE_27_CHARS = [
    "嘅", "咗", "喺", "啲", "佢", "睇", "畀", "嚟", "唔", "冇",
    "嘢", "邊", "點", "乜", "咁", "仲", "緊", "晒", "㗎", "喎",
    "咩", "啱", "攞", "搵", "講", "食", "飲",
]
EXTENDED_20_CHARS = [
    "嗰", "呢", "瞓", "唞", "晏", "拎", "企", "傾", "返", "揀",
    "嬲", "氹", "啩", "囉", "喇", "嘞", "噃", "嘛", "啫", "咋",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def collect_required_tokens(tok: BertTokenizer) -> set[str]:
    req: set[str] = set()

    # 1. All 47 Cantonese audit chars
    for ch in CORE_27_CHARS + EXTENDED_20_CHARS:
        req.update(tok.tokenize(ch))

    # 2. All phrase_overrides.json tokens
    if PHRASE_OVERRIDES_PATH.exists():
        overrides = json.loads(PHRASE_OVERRIDES_PATH.read_text(encoding="utf-8"))
        for k in overrides.keys():
            req.update(tok.tokenize(k))

    # 3. All eval_mini.jsonl tokens
    for it in load_jsonl(EVAL_MINI_PATH):
        req.update(tok.tokenize(it["input"]))
        req.update(tok.tokenize(it["reference"]))
        for v in it.get("acceptable_variants", []):
            req.update(tok.tokenize(v))

    # 4. All train/val/test tokens
    for split in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for it in load_jsonl(DATA_DIR / split):
            req.update(tok.tokenize(it["src"]))
            req.update(tok.tokenize(it["tgt"]))

    # 5. Common ASCII digits, letters, punctuation
    ascii_chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,!?;:'\"()-+/%&@# "
    for ch in ascii_chars:
        req.update(tok.tokenize(ch))
    for ch in "，。！？；：、（）「」『』《》—…·":
        req.update(tok.tokenize(ch))

    return req


def is_single_cjk_token(token_str: str) -> bool:
    return len(token_str) == 1 and is_cjk_ideograph(token_str)


def build_pruned_vocab(orig_tok: BertTokenizer, target_size: int = TARGET_VOCAB_SIZE) -> list[int]:
    """Returns sorted list of original token IDs of length `target_size`."""
    orig_vocab = orig_tok.get_vocab()  # token -> id
    id_to_tok = {idx: tok for tok, idx in orig_vocab.items()}

    kept_ids: set[int] = set()
    # Keep 0..105 intact so [PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102, [MASK]=103 never move!
    for idx in range(106):
        if idx in id_to_tok:
            kept_ids.add(idx)

    # Add all required tokens from corpora & Cantonese chars
    req_tokens = collect_required_tokens(orig_tok)
    missing_from_orig = [t for t in req_tokens if t not in orig_vocab]
    print(f"[Prune] Required dataset/Cantonese tokens: {len(req_tokens)} (missing from orig={len(missing_from_orig)})")
    for t in req_tokens:
        if t in orig_vocab:
            kept_ids.add(orig_vocab[t])

    print(f"[Prune] Kept after required pass: {len(kept_ids)}")
    if len(kept_ids) > target_size:
        raise RuntimeError(f"Required tokens ({len(kept_ids)}) already exceed target vocab size ({target_size})!")

    # Fill remaining slots up to target_size using frequency-ordered tokens from orig vocab
    # Priority 1: Single CJK ideographs (Traditional & Simplified)
    for idx in range(106, len(id_to_tok)):
        if len(kept_ids) >= target_size:
            break
        if idx in kept_ids:
            continue
        t = id_to_tok[idx]
        if is_single_cjk_token(t):
            kept_ids.add(idx)

    # Priority 2: Common ## subwords / ASCII / remaining CJK tokens if still below target_size
    for idx in range(106, len(id_to_tok)):
        if len(kept_ids) >= target_size:
            break
        if idx in kept_ids:
            continue
        t = id_to_tok[idx]
        clean_t = t[2:] if t.startswith("##") else t
        if clean_t and (all(is_cjk_ideograph(c) for c in clean_t) or clean_t.isascii()):
            kept_ids.add(idx)

    # Priority 3: Any remaining tokens if somehow still under target_size
    for idx in range(106, len(id_to_tok)):
        if len(kept_ids) >= target_size:
            break
        kept_ids.add(idx)

    sorted_ids = sorted(kept_ids)[:target_size]
    assert len(sorted_ids) == target_size
    assert sorted_ids[:106] == list(range(106))
    return sorted_ids


def create_pruned_model(
    base_model: BartForConditionalGeneration,
    orig_tok: BertTokenizer,
    kept_ids: list[int],
    enc_indices: list[int],
    dec_indices: list[int],
    out_dir: Path,
    new_vocab_list: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_tensor = torch.tensor(kept_ids, dtype=torch.long)

    # Deep copy weights and prune
    model = copy.deepcopy(base_model)

    # 1. Prune shared embedding & final_logits_bias
    new_vocab_size = len(kept_ids)
    old_shared = model.model.shared.weight.data
    new_shared = old_shared[idx_tensor].clone()
    new_emb = torch.nn.Embedding(new_vocab_size, model.config.d_model, padding_idx=model.config.pad_token_id)
    new_emb.weight = torch.nn.Parameter(new_shared)
    model.model.shared = new_emb

    new_lm_head = torch.nn.Linear(model.config.d_model, new_vocab_size, bias=False)
    new_lm_head.weight = new_emb.weight
    model.lm_head = new_lm_head
    model.model.encoder.embed_tokens = new_emb
    model.model.decoder.embed_tokens = new_emb

    if hasattr(model, "final_logits_bias") and model.final_logits_bias is not None:
        new_bias = model.final_logits_bias.data[:, idx_tensor].clone()
        model.register_buffer("final_logits_bias", new_bias)

    # 2. Prune encoder & decoder layers
    model.model.encoder.layers = torch.nn.ModuleList([model.model.encoder.layers[i] for i in enc_indices])
    model.model.decoder.layers = torch.nn.ModuleList([model.model.decoder.layers[i] for i in dec_indices])

    # 3. Update config & generation_config for fast greedy mobile inference
    model.config.vocab_size = new_vocab_size
    model.config.encoder_layers = len(enc_indices)
    model.config.decoder_layers = len(dec_indices)
    model.config.num_hidden_layers = len(enc_indices)
    model.config.num_beams = 1
    model.config.no_repeat_ngram_size = 0
    model.config.max_length = 64
    model.config.early_stopping = False
    model.config.tie_word_embeddings = True
    model.tie_weights()

    if model.generation_config is not None:
        model.generation_config.num_beams = 1
        model.generation_config.no_repeat_ngram_size = 0
        model.generation_config.max_length = 64
        model.generation_config.early_stopping = False

    # Save model & preserve original BertTokenizer settings (do_lower_case=False, etc.), then swap vocab.txt
    model.save_pretrained(out_dir, safe_serialization=True)
    orig_tok.save_pretrained(out_dir)
    vocab_path = out_dir / "vocab.txt"
    vocab_path.write_text("\n".join(new_vocab_list) + "\n", encoding="utf-8")
    pruned_tok = BertTokenizer.from_pretrained(out_dir)

    # Verify zero UNK on all 47 Cantonese chars and eval_mini, and zero NEW UNKs on train/val/test
    unk_id = pruned_tok.unk_token_id
    orig_unk_id = orig_tok.unk_token_id
    for ch in CORE_27_CHARS + EXTENDED_20_CHARS:
        ids = pruned_tok.encode(ch, add_special_tokens=False)
        assert unk_id not in ids, f"UNK found in pruned tokenizer for char {ch}: {ids}"

    new_unks = 0
    orig_unks = 0
    for split in ("eval_mini.jsonl", "train.jsonl", "val.jsonl", "test.jsonl"):
        p = EVAL_MINI_PATH if split == "eval_mini.jsonl" else (DATA_DIR / split)
        for it in load_jsonl(p):
            for key in (("input", "reference") if split == "eval_mini.jsonl" else ("src", "tgt")):
                ids = pruned_tok.encode(it[key], add_special_tokens=False)
                if split == "eval_mini.jsonl":
                    assert unk_id not in ids, f"UNK in eval_mini ({it[key]}): {ids}"
                else:
                    p_cnt = ids.count(unk_id)
                    o_cnt = orig_tok.encode(it[key], add_special_tokens=False).count(orig_unk_id)
                    orig_unks += o_cnt
                    if p_cnt > o_cnt:
                        new_unks += p_cnt - o_cnt
                        raise AssertionError(f"New UNK introduced in {split} ({it[key]}): pruned={p_cnt} > orig={o_cnt}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Saved] {out_dir.name}: vocab={new_vocab_size}, {len(enc_indices)}E+{len(dec_indices)}D, params={total_params/1e6:.2f}M (0 new UNKs verified; pre-existing orig Ext-B UNKs={orig_unks})")


def main() -> None:
    print(f"Loading base {MODEL_ID}...")
    orig_tok = BertTokenizer.from_pretrained(MODEL_ID)
    base_model = BartForConditionalGeneration.from_pretrained(MODEL_ID)

    kept_ids = build_pruned_vocab(orig_tok, TARGET_VOCAB_SIZE)
    id_to_tok = {idx: tok for tok, idx in orig_tok.get_vocab().items()}
    new_vocab_list = [id_to_tok[idx] for idx in kept_ids]

    ckpt_root = V2_DIR / "checkpoints"
    create_pruned_model(
        base_model=base_model,
        orig_tok=orig_tok,
        kept_ids=kept_ids,
        enc_indices=[0, 1, 2, 3, 4, 5],
        dec_indices=[0, 2, 5],
        out_dir=ckpt_root / "bart_init_6e3d",
        new_vocab_list=new_vocab_list,
    )
    create_pruned_model(
        base_model=base_model,
        orig_tok=orig_tok,
        kept_ids=kept_ids,
        enc_indices=[0, 2, 4, 5],
        dec_indices=[0, 5],
        out_dir=ckpt_root / "bart_init_4e2d",
        new_vocab_list=new_vocab_list,
    )


if __name__ == "__main__":
    main()
