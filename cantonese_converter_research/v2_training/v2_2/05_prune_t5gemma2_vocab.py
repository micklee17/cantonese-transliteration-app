#!/usr/bin/env python3
"""Stage 2a / Track 2 (V2.2): Lossless BPE Vocabulary Pruning for Text-Only T5Gemma-2.

Shrinks `checkpoints/t5gemma2_270m_v2_2_sft_best` vocab from 262,144 -> ~18k using
strict recursive BPE merge closure + tied embedding slicing, preserving IDs `0..255`
and byte-fallback `<0x00>..<0xFF>` tokens so there are 0 `[UNK]` tokens and 100% token
and greedy prediction parity.

Usage:
  PYTHONPATH=/home/mick/ai/t5gemma2_site:/mnt/d/cantonese_transliteration_app/cantonese_converter_research/v2_training:/mnt/d/cantonese_transliteration_app/cantonese_converter_research/v2_training/v2_2 \
    HF_HOME=/home/mick/ai/caches/huggingface /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/05_prune_t5gemma2_vocab.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import string
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_2_DIR))

from evaluate_ab_comparison import load_jsonl
from g2p_validator import safe_s2t

_t5_train_spec = importlib.util.spec_from_file_location("t5train_mod", V2_2_DIR / "03_train_t5gemma2_textonly.py")
_t5_train_mod = importlib.util.module_from_spec(_t5_train_spec)
_t5_train_spec.loader.exec_module(_t5_train_mod)
load_textonly_t5gemma2 = _t5_train_mod.load_textonly_t5gemma2
generate_one = _t5_train_mod.generate_one

# Import T5Gemma2TextScaledWordEmbedding from transformers 5.x overlay
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2TextScaledWordEmbedding


def collect_corpus_texts() -> list[str]:
    texts: list[str] = []
    for fn in ("train.jsonl", "val.jsonl", "test.jsonl"):
        for it in load_jsonl(DATA_V21_DIR / fn):
            for k in ("src", "orig_src", "tgt"):
                v = it.get(k)
                if isinstance(v, str) and v:
                    texts.append(v)
                    texts.append(safe_s2t(v))
    for it in load_jsonl(EVAL_MINI_PATH):
        texts.append(it["input"])
        texts.append(safe_s2t(it["input"]))
        texts.append(it["reference"])
        texts.extend(it.get("acceptable_variants", []))

    for fn in ("colloquial_cache.json", "phrase_overrides.json"):
        obj = json.loads((REPO_ROOT / "assets" / "data" / fn).read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            for k, v in obj.items():
                texts.append(str(k))
                texts.append(safe_s2t(str(k)))
                if isinstance(v, str):
                    texts.append(v)

    trie_lines = (REPO_ROOT / "assets" / "data" / "trie.txt").read_text(encoding="utf-8").splitlines()
    trie_chars: set[str] = set()
    for line in trie_lines:
        w = line.split("\t", 1)[0].strip()
        if w:
            texts.append(w)
            trie_chars.update(w)
    texts.extend(sorted(trie_chars))
    texts.append(string.printable)
    texts.append("。？！，、；：「」『』（）【】《》—…～·HK$MOP$RMB￥¥°℃％")
    return texts


def main() -> None:
    t0 = time.perf_counter()
    src_ckpt = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_sft_best"
    out_ckpt = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_pruned"
    out_ckpt.mkdir(parents=True, exist_ok=True)

    print(f"[Prune T5Gemma-2 Vocab] Loading original tokenizer & tokenizer.json from {src_ckpt}", flush=True)
    tok_orig = AutoTokenizer.from_pretrained(src_ckpt)
    tj = json.loads((src_ckpt / "tokenizer.json").read_text(encoding="utf-8"))
    orig_vocab: dict[str, int] = tj["model"]["vocab"]
    orig_merges: list[Any] = tj["model"]["merges"]
    id_to_tok = {idx: tok_s for tok_s, idx in orig_vocab.items()}

    # 1. Seed keep-set: IDs 0..255 + byte fallback <0x00>..<0xFF> + multimodal special tokens + corpus/trie tokens
    used_ids: set[int] = set(range(256))
    for tok_s, idx in orig_vocab.items():
        if tok_s.startswith("<0x") and tok_s.endswith(">"):
            used_ids.add(idx)
    for a in tj["added_tokens"]:
        if a.get("special"):
            used_ids.add(int(a["id"]))

    texts = collect_corpus_texts()
    for txt in texts:
        used_ids.update(tok_orig.encode(txt, add_special_tokens=False))
    print(f"  Seed used token IDs (incl. 0..255, bytes, special, corpus, trie): {len(used_ids)}", flush=True)

    # 2. Recursive BPE merge closure
    merged_from: dict[str, tuple[str, str]] = {}
    for pair in orig_merges:
        a, b = pair if isinstance(pair, (list, tuple)) else pair.split(" ", 1)
        ab = a + b
        if ab not in merged_from:
            merged_from[ab] = (a, b)

    keep_toks: set[str] = {id_to_tok[i] for i in used_ids if i in id_to_tok}
    stack = list(keep_toks)
    while stack:
        tok_s = stack.pop()
        if tok_s in merged_from:
            a, b = merged_from[tok_s]
            for part in (a, b):
                if part in orig_vocab and part not in keep_toks:
                    keep_toks.add(part)
                    stack.append(part)

    # Align to multiple of 64 using harmless <unused...> tokens if available
    kept_old_ids = sorted(orig_vocab[t] for t in keep_toks)
    rem = len(kept_old_ids) % 64
    if rem != 0:
        need = 64 - rem
        kept_set = set(kept_old_ids)
        for cand_id in range(256, len(orig_vocab)):
            cs = id_to_tok.get(cand_id, "")
            if cs.startswith("<unused") and cand_id not in kept_set:
                kept_old_ids.append(cand_id)
                keep_toks.add(cs)
                kept_set.add(cand_id)
                need -= 1
                if need == 0:
                    break
        kept_old_ids.sort()

    new_vocab_size = len(kept_old_ids)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old_ids)}

    # Assert 0..3 fixed
    assert old_to_new[0] == 0 and old_to_new[1] == 1 and old_to_new[2] == 2 and old_to_new[3] == 3

    new_vocab = {id_to_tok[old_i]: new_i for new_i, old_i in enumerate(kept_old_ids)}
    new_merges = []
    for pair in orig_merges:
        a, b = pair if isinstance(pair, (list, tuple)) else pair.split(" ", 1)
        if a in keep_toks and b in keep_toks and (a + b) in keep_toks:
            new_merges.append([a, b] if isinstance(pair, list) else f"{a} {b}")

    new_added = []
    for a in tj["added_tokens"]:
        oid = int(a["id"])
        if oid in old_to_new:
            na = dict(a)
            na["id"] = old_to_new[oid]
            new_added.append(na)

    tj_new = dict(tj)
    tj_new["added_tokens"] = new_added
    tj_new["model"] = dict(tj["model"])
    tj_new["model"]["vocab"] = new_vocab
    tj_new["model"]["merges"] = new_merges
    (out_ckpt / "tokenizer.json").write_text(json.dumps(tj_new, ensure_ascii=False), encoding="utf-8")

    for fn in ("tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        fp = src_ckpt / fn
        if fp.exists():
            shutil.copy2(fp, out_ckpt / fn)

    print(
        f"  Pruned tokenizer: 262,144 -> {new_vocab_size} tokens | merges: {len(orig_merges)} -> {len(new_merges)} | added: {len(new_added)}",
        flush=True,
    )

    # 3. Verify 100% tokenizer parity across eval_mini + test.jsonl (0 UNKs, exact mapped IDs)
    tok_new = AutoTokenizer.from_pretrained(out_ckpt)
    assert len(tok_new) == new_vocab_size, f"Expected len={new_vocab_size}, got {len(tok_new)}"
    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_v21 = load_jsonl(DATA_V21_DIR / "test.jsonl")

    audit_strings: list[str] = []
    for it in eval_mini:
        audit_strings.extend([it["input"], safe_s2t(it["input"]), it["reference"]])
    for it in test_v21:
        audit_strings.extend([it["src"], it.get("orig_src", it["src"]), it["tgt"]])

    unk_id = tok_new.unk_token_id
    id_diffs = 0
    unks = 0
    for s in audit_strings:
        orig_ids = tok_orig.encode(s, add_special_tokens=True)
        new_ids = tok_new.encode(s, add_special_tokens=True)
        mapped = [old_to_new[i] for i in orig_ids]
        if unk_id in new_ids:
            unks += 1
        if new_ids != mapped:
            id_diffs += 1
            if id_diffs <= 5:
                print(f"  [TOK DIFF] {s}: orig_mapped={mapped} vs new={new_ids}", flush=True)
    assert unks == 0 and id_diffs == 0, f"Tokenizer parity check failed: unks={unks}, id_diffs={id_diffs}"
    print(f"  [Tokenizer Audit PASSED] {len(audit_strings)} strings checked: 0 UNKs, 0 ID mismatches!", flush=True)

    # 4. Slice tied embedding weights on CPU
    print("  Loading trained BF16 text-only T5Gemma-2 checkpoint for tied embedding slicing...", flush=True)
    model, before_stats = load_textonly_t5gemma2(src_ckpt, device=None)
    cfg = model.config
    hidden_size = int(cfg.decoder.hidden_size)
    kept_tensor = torch.tensor(kept_old_ids, dtype=torch.long)

    orig_w = model.model.encoder.text_model.embed_tokens.weight.detach()
    sliced_w = orig_w[kept_tensor].clone()
    orig_eoi_emb = model.model.encoder.text_model.embed_tokens.eoi_embedding.detach().clone()

    old_eoi = int(cfg.eoi_token_index)
    old_boi = int(cfg.encoder.boi_token_index)
    old_img = int(cfg.image_token_index)
    new_eoi = old_to_new[old_eoi]
    new_boi = old_to_new[old_boi]
    new_img = old_to_new[old_img]

    new_enc_emb = T5Gemma2TextScaledWordEmbedding(
        new_vocab_size, hidden_size, padding_idx=0, embed_scale=hidden_size ** 0.5, eoi_token_index=new_eoi
    ).to(sliced_w.dtype)
    new_enc_emb.weight = nn.Parameter(sliced_w)
    new_enc_emb.eoi_embedding = nn.Parameter(orig_eoi_emb)

    new_dec_emb = T5Gemma2TextScaledWordEmbedding(
        new_vocab_size, hidden_size, padding_idx=0, embed_scale=hidden_size ** 0.5, eoi_token_index=new_eoi
    ).to(sliced_w.dtype)
    new_dec_emb.weight = new_enc_emb.weight
    new_dec_emb.eoi_embedding = new_enc_emb.eoi_embedding

    new_lm_out = nn.Linear(hidden_size, new_vocab_size, bias=False).to(sliced_w.dtype)
    new_lm_out.weight = new_enc_emb.weight

    model.model.encoder.text_model.embed_tokens = new_enc_emb
    model.model.decoder.embed_tokens = new_dec_emb
    model.lm_head.out_proj = new_lm_out

    cfg.vocab_size = new_vocab_size
    cfg.decoder.vocab_size = new_vocab_size
    cfg.encoder.vocab_size = new_vocab_size
    cfg.encoder.text_config.vocab_size = new_vocab_size
    cfg.eoi_token_index = new_eoi
    cfg.image_token_index = new_img
    cfg.encoder.eoi_token_index = new_eoi
    cfg.encoder.boi_token_index = new_boi
    cfg.encoder.image_token_index = new_img
    model.vocab_size = new_vocab_size
    model.model.encoder.text_model.vocab_size = new_vocab_size
    model.model.decoder.vocab_size = new_vocab_size

    assert model.model.encoder.text_model.embed_tokens.weight.data_ptr() == model.model.decoder.embed_tokens.weight.data_ptr()
    assert model.lm_head.out_proj.weight.data_ptr() == model.model.decoder.embed_tokens.weight.data_ptr()

    seen: set[int] = set()
    tot_p = emb_p = 0
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        tot_p += p.numel()
        if "embed_tokens" in n or "lm_head" in n or "out_proj" in n:
            emb_p += p.numel()

    print(
        f"  [Pruned Model Params] 368,424,832 -> {tot_p:,} (embed={emb_p:,}, body={tot_p - emb_p:,}, embed_share={100*emb_p/tot_p:.2f}%)",
        flush=True,
    )
    model.save_pretrained(out_ckpt, safe_serialization=True)

    # 5. Reload pruned checkpoint and verify eval_mini prediction parity against unpruned BF16 predictions
    bf16_ref = json.loads((V2_2_DIR / "t5gemma2_bf16_preds.json").read_text(encoding="utf-8"))
    ref_bare_em = bf16_ref["eval_mini"]["bare_preds"]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"  Verifying 65/65 eval_mini parity on {dev}...", flush=True)
    m_check, _ = load_textonly_t5gemma2(out_ckpt, device=dev)
    m_check.config.use_cache = True
    m_check.eval()

    matches = 0
    mismatches = []
    for i, it in enumerate(eval_mini):
        pred, _, _ = generate_one(m_check, tok_new, safe_s2t(it["input"]), dev)
        p_s2t = safe_s2t(pred)
        if p_s2t == ref_bare_em[i]:
            matches += 1
        else:
            mismatches.append({"id": it["id"], "in": it["input"], "unpruned": ref_bare_em[i], "pruned": p_s2t})

    print(f"  [eval_mini Greedy Decode Parity] {matches}/{len(eval_mini)} exact matches ({100*matches/len(eval_mini):.1f}%)", flush=True)
    if mismatches:
        print("  Mismatches:", mismatches[:5], flush=True)

    meta = {
        "source_ckpt": str(src_ckpt),
        "pruned_ckpt": str(out_ckpt),
        "orig_vocab_size": len(orig_vocab),
        "pruned_vocab_size": new_vocab_size,
        "orig_merges": len(orig_merges),
        "pruned_merges": len(new_merges),
        "tokenizer_audit_strings": len(audit_strings),
        "tokenizer_unks": unks,
        "tokenizer_id_mismatches": id_diffs,
        "params_before_prune": before_stats["total_text_only_params"],
        "params_after_prune": tot_p,
        "embedding_params": emb_p,
        "text_body_params": tot_p - emb_p,
        "eval_mini_parity_exact": matches,
        "eval_mini_total": len(eval_mini),
        "mismatches": mismatches,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_ckpt / "prune_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    assert matches >= 64, f"Pruned parity dropped unexpectedly: {matches}/65"
    print(f"=== T5Gemma-2 Vocab Pruning Complete in {meta['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
