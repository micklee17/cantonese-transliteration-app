#!/usr/bin/env python3
"""Stage 1 / Track 1 (V2.2): Prune `fnlp/bart-large-chinese` (51,271 -> 16,000,
d_model=1024, 16 heads) into asymmetric `8E4D` or `12E4D`, then Full-Parameter SFT
on `data_v2_1/` (38,035 train / 2,000 val) with `label_smoothing=0.0` and
`no_repeat_ngram_size=3` probes.

Usage:
  python -u v2_2/01_prune_and_train_bart_large.py --arch 8e4d --epochs 7 --lr 3e-5
  python -u v2_2/01_prune_and_train_bart_large.py --arch 12e4d --epochs 7 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import BartForConditionalGeneration, BertTokenizer, get_cosine_schedule_with_warmup

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
COLLOQUIAL_CACHE_PATH = REPO_ROOT / "assets" / "data" / "colloquial_cache.json"
LOG_DIR = V2_DIR / "logs"

sys.path.insert(0, str(V2_DIR))
import prune_bart_chinese as prune_mod
from evaluate_ab_comparison import clean_bart_decode
from g2p_validator import safe_s2t
from train_bart_pruned import (
    EVAL_EVERY_STEPS,
    MAX_GRAD_NORM,
    MAX_SRC_LEN,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    BartSeq2SeqDataset,
    Seq2SeqCollator,
    evaluate_val_loss,
    load_jsonl,
    set_seed,
)

MODEL_ID = "fnlp/bart-large-chinese"
TARGET_VOCAB_SIZE = 16000
MICRO_BATCH = 16
GRAD_ACCUM = 4  # effective_batch_size = 64

ARCH_CONFIGS: dict[str, tuple[list[int], list[int]]] = {
    "8e4d": ([0, 1, 2, 4, 6, 8, 10, 11], [0, 3, 7, 11]),
    "12e4d": (list(range(12)), [0, 3, 7, 11]),
}


def count_unique_params(model: torch.nn.Module) -> dict[str, Any]:
    seen: set[int] = set()
    tot = emb = 0
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = p.numel()
        tot += n
        if "shared" in name or "embed_tokens" in name or "embed_positions" in name or "lm_head" in name:
            emb += n
    return {
        "total_params": tot,
        "embedding_params": emb,
        "transformer_body_params": tot - emb,
        "embedding_share_pct": round(100.0 * emb / max(1, tot), 2),
    }


def prune_bart_large_v22(arch: str, init_dir: Path) -> dict[str, Any]:
    if (init_dir / "model.safetensors").exists() and (init_dir / "vocab.txt").exists():
        print(f"[Prune BART-large-{arch}] Reusing existing {init_dir}", flush=True)
        m = BartForConditionalGeneration.from_pretrained(init_dir)
        ps = count_unique_params(m)
        del m
        return ps

    print(f"[Prune BART-large-{arch}] Loading base {MODEL_ID}...", flush=True)
    orig_tok = BertTokenizer.from_pretrained(MODEL_ID)
    base_model = BartForConditionalGeneration.from_pretrained(MODEL_ID)

    orig_data_dir = prune_mod.DATA_DIR
    prune_mod.DATA_DIR = DATA_V21_DIR
    orig_collect = prune_mod.collect_required_tokens

    def collect_v22_tokens(tok: BertTokenizer) -> set[str]:
        req = orig_collect(tok)
        if COLLOQUIAL_CACHE_PATH.exists():
            cc = json.loads(COLLOQUIAL_CACHE_PATH.read_text(encoding="utf-8"))
            for k, v in cc.items():
                req.update(tok.tokenize(safe_s2t(k)))
                if isinstance(v, str):
                    req.update(tok.tokenize(v))
        for it in load_jsonl(EVAL_MINI_PATH):
            req.update(tok.tokenize(safe_s2t(it["input"])))
        return req

    prune_mod.collect_required_tokens = collect_v22_tokens
    try:
        kept_ids = prune_mod.build_pruned_vocab(orig_tok, TARGET_VOCAB_SIZE)
        id_to_tok = {idx: t for t, idx in orig_tok.get_vocab().items()}
        new_vocab_list = [id_to_tok[idx] for idx in kept_ids]
        enc_idx, dec_idx = ARCH_CONFIGS[arch]
        prune_mod.create_pruned_model(
            base_model=base_model,
            orig_tok=orig_tok,
            kept_ids=kept_ids,
            enc_indices=enc_idx,
            dec_indices=dec_idx,
            out_dir=init_dir,
            new_vocab_list=new_vocab_list,
        )
    finally:
        prune_mod.collect_required_tokens = orig_collect
        prune_mod.DATA_DIR = orig_data_dir

    del base_model
    m = BartForConditionalGeneration.from_pretrained(init_dir)
    ps = count_unique_params(m)
    del m
    print(f"[Params BART-large-{arch}] {ps}", flush=True)
    return ps


@torch.no_grad()
def probe_eval_mini_v22(
    model: BartForConditionalGeneration,
    tok: BertTokenizer,
    eval_items_s2t: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    pos_ok = pos_tot = neg_ok = neg_tot = 0
    samples = []
    strip_chars = " \t\r\n\"'「」『』.,!?;:，。！？；："

    for it in eval_items_s2t:
        enc = tok(
            it["input"],
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_SRC_LEN,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(device)
        max_new = min(60, max(16, int(len(it["input"]) * 1.8) + 8))
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            num_beams=1,
            do_sample=False,
            no_repeat_ngram_size=3,
        )
        pred = clean_bart_decode(tok, gen[0].tolist())
        p_norm = pred.strip(strip_chars)
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {v.strip(strip_chars) for v in it.get("acceptable_variants", [])}
            variants.add(it["reference"].strip(strip_chars))
            if p_norm in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if p_norm == it["input"].strip(strip_chars):
                neg_ok += 1
        if len(samples) < 6:
            samples.append({"id": it["id"], "in": it["input"], "ref": it["reference"], "pred": pred})

    model.train()
    return {
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_exact_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["8e4d", "12e4d"], required=True)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    init_dir = V2_DIR / "checkpoints" / f"bart_large_init_{args.arch}"
    ckpt_dir = V2_DIR / "checkpoints" / f"bart_large_{args.arch}_v2_2_sft_best"
    param_stats = prune_bart_large_v22(args.arch, init_dir)

    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "ROCm/CUDA GPU is required!"
    device = torch.device("cuda:0")
    print(
        f"[BART-large-{args.arch} V2.2] Device: {torch.cuda.get_device_name(0)} | epochs={args.epochs} "
        f"| lr={args.lr} | label_smoothing=0.0 | eff_bs={MICRO_BATCH * GRAD_ACCUM}",
        flush=True,
    )

    tok = BertTokenizer.from_pretrained(init_dir)
    model = BartForConditionalGeneration.from_pretrained(init_dir, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False

    train_rows = load_jsonl(DATA_V21_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_V21_DIR / "val.jsonl")
    eval_items_s2t = []
    for it in load_jsonl(EVAL_MINI_PATH):
        cit = dict(it)
        cit["input"] = safe_s2t(it["input"])
        eval_items_s2t.append(cit)

    train_ds = BartSeq2SeqDataset(train_rows, tok)
    val_ds = BartSeq2SeqDataset(val_rows, tok)
    ex_enc, ex_tgt = train_ds[0]
    print(f"[Sanity ex0] rows={len(train_ds)} | src={tok.decode(ex_enc)} | tgt={tok.decode(ex_tgt)}", flush=True)

    collator = Seq2SeqCollator(pad_token_id=tok.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=MICRO_BATCH, shuffle=True, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=MICRO_BATCH * 2, shuffle=False, collate_fn=collator, num_workers=0)

    no_decay = ("bias", "layernorm", "layer_norm")
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n.lower() for nd in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n.lower() for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_opt_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start = time.perf_counter()

    init_val = evaluate_val_loss(model, val_loader, device)
    print(f"[step 0] initial val_loss={init_val:.4f}", flush=True)

    model.train()
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        running_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss / GRAD_ACCUM
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch={epoch}, step={step_idx}!")
            loss.backward()
            running_loss += float(out.loss.item())
            running_steps += 1

            if (step_idx % GRAD_ACCUM == 0) or (step_idx == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    avg_tr = running_loss / max(1, running_steps)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [ep {epoch}/{args.epochs} | step {global_step}/{total_opt_steps}] "
                        f"train_loss={avg_tr:.4f} lr={lr_now:.2e} elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_steps = 0

                if global_step % EVAL_EVERY_STEPS == 0 or global_step == total_opt_steps:
                    val_loss = evaluate_val_loss(model, val_loader, device)
                    entry: dict[str, Any] = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss": round(val_loss, 5),
                        "elapsed_sec": round(time.perf_counter() - t_start, 1),
                    }
                    print(f"  >>> [eval step {global_step}] val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_model = model.float()
                        save_model.config.use_cache = True
                        save_model.config.no_repeat_ngram_size = 3
                        if save_model.generation_config is not None:
                            save_model.generation_config.no_repeat_ngram_size = 3
                        save_model.save_pretrained(ckpt_dir, safe_serialization=True)
                        tok.save_pretrained(ckpt_dir)
                        model.to(torch.bfloat16)
                        model.config.use_cache = False
                        entry["saved_best"] = True
                    history.append(entry)

        probe = probe_eval_mini_v22(model, tok, eval_items_s2t, device)
        print(
            f"[Epoch {epoch} eval_mini (+s2t, ng3) probe] pos_exact_var={probe['pos_exact_variant_pct']}% | "
            f"neg_exact={probe['neg_exact_pct']}%",
            flush=True,
        )
        for s in probe["samples"][:4]:
            print(f"    {s['id']}: {s['in']} -> {s['pred']} (ref: {s['ref']})", flush=True)
        history.append({"epoch_end": epoch, "probe": probe})

    total_time = time.perf_counter() - t_start
    summary = {
        "model_id": MODEL_ID,
        "arch": f"bart_large_{args.arch}_v2_2",
        "params": param_stats,
        "epochs": args.epochs,
        "lr": args.lr,
        "label_smoothing": 0.0,
        "no_repeat_ngram_size": 3,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_step,
        "train_time_sec": round(total_time, 1),
        "history": history,
    }
    (LOG_DIR / f"bart_large_{args.arch}_v2_2_train_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== BART-large-{args.arch} V2.2 SFT Complete in {total_time/60:.1f}m | best_val_loss={best_val_loss:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
