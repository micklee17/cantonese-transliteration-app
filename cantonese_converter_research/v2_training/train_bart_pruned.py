#!/usr/bin/env python3
"""Stage 2B.2: Full-Parameter SFT for Pruned fnlp/bart-base-chinese (6E+3D and/or 4E+2D).

Usage:
  python train_bart_pruned.py --arch 6e3d --epochs 7
  python train_bart_pruned.py --arch 4e2d --epochs 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BartForConditionalGeneration, BertTokenizer, get_cosine_schedule_with_warmup

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
DATA_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
LOG_DIR = V2_DIR / "logs"

MAX_SRC_LEN = 64
MAX_TGT_LEN = 64
LR = 5e-5
WARMUP_RATIO = 0.05
MICRO_BATCH = 32
GRAD_ACCUM = 2  # effective_batch_size = 64
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
EVAL_EVERY_STEPS = 250
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class BartSeq2SeqDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: BertTokenizer) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        eos_id = tok.sep_token_id
        for r in rows:
            enc_ids = tok.encode(
                r["src"],
                add_special_tokens=True,
                truncation=True,
                max_length=MAX_SRC_LEN,
            )
            # Target labels start directly with first target token and end with [SEP] (eos_id=102).
            # Since decoder_start_token_id=102, step 0 predicts tgt[0] directly (minimum TTFT).
            tgt_ids = tok.encode(
                r["tgt"],
                add_special_tokens=False,
                truncation=True,
                max_length=MAX_TGT_LEN - 1,
            ) + [eos_id]
            self.samples.append((enc_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


@dataclass
class Seq2SeqCollator:
    pad_token_id: int

    def __call__(self, batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        raw_src = max(len(x[0]) for x in batch)
        raw_tgt = max(len(x[1]) for x in batch)
        max_src = min(MAX_SRC_LEN, ((raw_src + 15) // 16) * 16)
        max_tgt = min(MAX_TGT_LEN, ((raw_tgt + 15) // 16) * 16)
        input_ids = []
        attention_mask = []
        labels = []
        for enc, tgt in batch:
            ps = max_src - len(enc)
            pt = max_tgt - len(tgt)
            input_ids.append(enc + [self.pad_token_id] * ps)
            attention_mask.append([1] * len(enc) + [0] * ps)
            labels.append(tgt + [-100] * pt)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@torch.no_grad()
def evaluate_val_loss(model: BartForConditionalGeneration, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        active = int((labels != -100).sum().item())
        if active > 0:
            total_loss += float(out.loss.item()) * active
            total_tokens += active
    model.train()
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def probe_eval_mini(
    model: BartForConditionalGeneration,
    tok: BertTokenizer,
    eval_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    pos_ok = 0
    pos_tot = 0
    neg_ok = 0
    neg_tot = 0
    samples = []

    for it in eval_items:
        enc = tok(
            it["input"],
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_SRC_LEN,
            return_tensors="pt",
        ).to(device)
        max_new = min(60, max(16, int(len(it["input"]) * 1.8) + 8))
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            num_beams=1,
            do_sample=False,
            no_repeat_ngram_size=0,
        )
        # Clean spacing that BertTokenizer adds between CJK tokens
        pred_raw = tok.decode(gen[0], skip_special_tokens=True)
        pred = "".join(pred_raw.split()) if not any(c.isascii() and c.isalnum() for c in pred_raw) else pred_raw.replace(" ", "")
        # Preserve space only between ASCII alphanumeric sequences if needed
        p_norm = pred.strip(" \t\r\n\"'「」『』.,!?;:，。！？；：")
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {v.strip(" \t\r\n\"'「」『』.,!?;:，。！？；：") for v in it.get("acceptable_variants", [])}
            variants.add(it["reference"].strip(" \t\r\n\"'「」『』.,!?;:，。！？；："))
            if p_norm in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if p_norm == it["input"].strip(" \t\r\n\"'「」『』.,!?;:，。！？；："):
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
    parser.add_argument("--arch", choices=["6e3d", "4e2d"], required=True)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    init_dir = V2_DIR / "checkpoints" / f"bart_init_{args.arch}"
    ckpt_dir = V2_DIR / "checkpoints" / f"bart_{args.arch}_sft_best"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "ROCm/CUDA GPU is required!"
    device = torch.device("cuda:0")
    print(f"[BART-{args.arch}] Device: {torch.cuda.get_device_name(0)} | epochs={args.epochs} | lr={args.lr}")

    tok = BertTokenizer.from_pretrained(init_dir)
    model = BartForConditionalGeneration.from_pretrained(init_dir, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    eval_items = load_jsonl(EVAL_MINI_PATH)

    train_ds = BartSeq2SeqDataset(train_rows, tok)
    val_ds = BartSeq2SeqDataset(val_rows, tok)

    # Sanity check example 0
    ex_enc, ex_tgt = train_ds[0]
    print(f"[Sanity ex0] src={tok.decode(ex_enc)} | tgt_labels={tok.decode(ex_tgt)}")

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
                    entry = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss": round(val_loss, 5),
                        "elapsed_sec": round(time.perf_counter() - t_start, 1),
                    }
                    print(f"  >>> [eval step {global_step}] val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        # Save in float32 for cleanest ONNX export compatibility
                        save_model = model.float()
                        save_model.config.use_cache = True
                        save_model.save_pretrained(ckpt_dir, safe_serialization=True)
                        tok.save_pretrained(ckpt_dir)
                        model.to(torch.bfloat16)
                        model.config.use_cache = False
                        entry["saved_best"] = True
                    history.append(entry)

        probe = probe_eval_mini(model, tok, eval_items, device)
        print(
            f"[Epoch {epoch} eval_mini probe] pos_exact_var={probe['pos_exact_variant_pct']}% | "
            f"neg_exact={probe['neg_exact_pct']}%",
            flush=True,
        )
        for s in probe["samples"][:4]:
            print(f"    {s['id']}: {s['in']} -> {s['pred']} (ref: {s['ref']})")
        history.append({"epoch_end": epoch, "probe": probe})

    total_time = time.perf_counter() - t_start
    summary = {
        "arch": args.arch,
        "epochs": args.epochs,
        "lr": args.lr,
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_step,
        "train_time_sec": round(total_time, 1),
        "history": history,
    }
    (LOG_DIR / f"bart_{args.arch}_train_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== BART-{args.arch} SFT Complete in {total_time/60:.1f}m | best_val_loss={best_val_loss:.4f} ===")


if __name__ == "__main__":
    main()
