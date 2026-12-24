#!/usr/bin/env python3
"""Stage 2.1 (V2.1): Re-prune `fnlp/bart-base-chinese` (51,271 -> 16,000, 6E+3D)
covering all tokens in `data_v2_1/{train,val,test}.jsonl` + `eval_mini.jsonl` + assets,
then Full-Parameter SFT on RX 9060 XT (epochs=8, lr=5e-5, label_smoothing=0.05).

Preserves all V2.0 checkpoints and logs untouched:
- Init checkpoint: `checkpoints/bart_init_6e3d_v2_1`
- Best checkpoint: `checkpoints/bart_6e3d_v2_1_sft_best`
- Train log:       `logs/bart_6e3d_v2_1_train_log.json`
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
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BartForConditionalGeneration, BertTokenizer, get_cosine_schedule_with_warmup

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
COLLOQUIAL_CACHE_PATH = REPO_ROOT / "assets" / "data" / "colloquial_cache.json"
LOG_DIR = V2_DIR / "logs"

sys.path.insert(0, str(V2_DIR))
import prune_bart_chinese as prune_mod
from g2p_validator import safe_s2t
from train_bart_pruned import (
    EVAL_EVERY_STEPS,
    GRAD_ACCUM,
    MAX_GRAD_NORM,
    MICRO_BATCH,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    BartSeq2SeqDataset,
    Seq2SeqCollator,
    evaluate_val_loss,
    load_jsonl,
    probe_eval_mini,
    set_seed,
)


def prune_v2_1_vocab(init_dir: Path) -> None:
    if (init_dir / "model.safetensors").exists() and (init_dir / "vocab.txt").exists():
        print(f"[Prune V2.1] Reusing existing {init_dir}", flush=True)
        return

    print(f"[Prune V2.1] Loading base {prune_mod.MODEL_ID}...", flush=True)
    orig_tok = BertTokenizer.from_pretrained(prune_mod.MODEL_ID)
    base_model = BartForConditionalGeneration.from_pretrained(prune_mod.MODEL_ID)

    # Point `prune_mod.DATA_DIR` temporarily to V2.1 dataset and augment with colloquial_cache tokens
    orig_data_dir = prune_mod.DATA_DIR
    prune_mod.DATA_DIR = DATA_V21_DIR
    orig_collect = prune_mod.collect_required_tokens

    def collect_with_v21_and_assets(tok: BertTokenizer) -> set[str]:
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

    prune_mod.collect_required_tokens = collect_with_v21_and_assets
    try:
        kept_ids = prune_mod.build_pruned_vocab(orig_tok, prune_mod.TARGET_VOCAB_SIZE)
        id_to_tok = {idx: t for t, idx in orig_tok.get_vocab().items()}
        new_vocab_list = [id_to_tok[idx] for idx in kept_ids]
        prune_mod.create_pruned_model(
            base_model=base_model,
            orig_tok=orig_tok,
            kept_ids=kept_ids,
            enc_indices=[0, 1, 2, 3, 4, 5],
            dec_indices=[0, 2, 5],
            out_dir=init_dir,
            new_vocab_list=new_vocab_list,
        )
    finally:
        prune_mod.collect_required_tokens = orig_collect
        prune_mod.DATA_DIR = orig_data_dir

    del base_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    args = parser.parse_args()

    init_dir = V2_DIR / "checkpoints" / "bart_init_6e3d_v2_1"
    ckpt_dir = V2_DIR / "checkpoints" / "bart_6e3d_v2_1_sft_best"
    prune_v2_1_vocab(init_dir)

    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "ROCm/CUDA GPU is required!"
    device = torch.device("cuda:0")
    print(
        f"[BART-6e3d V2.1] Device: {torch.cuda.get_device_name(0)} | epochs={args.epochs} "
        f"| lr={args.lr} | label_smoothing={args.label_smoothing}",
        flush=True,
    )

    tok = BertTokenizer.from_pretrained(init_dir)
    model = BartForConditionalGeneration.from_pretrained(init_dir, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False

    train_rows = load_jsonl(DATA_V21_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_V21_DIR / "val.jsonl")
    # Apply safe_s2t to eval_mini inputs during training probes to match V2.1 inference regime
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

    smooth_ce = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.label_smoothing)
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start = time.perf_counter()

    init_val = evaluate_val_loss(model, val_loader, device)
    print(f"[step 0] initial unsmoothed val_loss={init_val:.4f}", flush=True)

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
            ce_loss = smooth_ce(out.logits.view(-1, out.logits.size(-1)), labels.view(-1))
            loss = ce_loss / GRAD_ACCUM
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch={epoch}, step={step_idx}!")
            loss.backward()
            running_loss += float(ce_loss.item())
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
                    print(f"  >>> [eval step {global_step}] unsmoothed val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_model = model.float()
                        save_model.config.use_cache = True
                        save_model.save_pretrained(ckpt_dir, safe_serialization=True)
                        tok.save_pretrained(ckpt_dir)
                        model.to(torch.bfloat16)
                        model.config.use_cache = False
                        entry["saved_best"] = True
                    history.append(entry)

        probe = probe_eval_mini(model, tok, eval_items_s2t, device)
        print(
            f"[Epoch {epoch} eval_mini (+s2t) probe] pos_exact_var={probe['pos_exact_variant_pct']}% | "
            f"neg_exact={probe['neg_exact_pct']}%",
            flush=True,
        )
        for s in probe["samples"][:4]:
            print(f"    {s['id']}: {s['in']} -> {s['pred']} (ref: {s['ref']})", flush=True)
        history.append({"epoch_end": epoch, "probe": probe})

    total_time = time.perf_counter() - t_start
    summary = {
        "arch": "6e3d_v2_1",
        "epochs": args.epochs,
        "lr": args.lr,
        "label_smoothing": args.label_smoothing,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_step,
        "train_time_sec": round(total_time, 1),
        "history": history,
    }
    (LOG_DIR / "bart_6e3d_v2_1_train_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== BART-6e3d V2.1 SFT Complete in {total_time/60:.1f}m | best_val_loss={best_val_loss:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
