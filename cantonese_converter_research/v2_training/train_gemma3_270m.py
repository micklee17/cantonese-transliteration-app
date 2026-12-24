#!/usr/bin/env python3
"""Stage 2A: Full-Parameter SFT (BF16) for Candidate A (unsloth/gemma-3-270m-it).

Features:
- Exact prompt format: <bos><start_of_turn>user\n粵：{src}<end_of_turn>\n<start_of_turn>model\n{tgt}<end_of_turn>
- Single <bos> invariant verified programmatically
- Strict Target-only Loss Masking (-100 for prompt prefix, CE loss only on {tgt}<end_of_turn>)
- attn_implementation="eager" for ROCm stability
- Periodic Val loss evaluation (every 250 steps) + eval_mini greedy probe each epoch
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, Gemma3ForCausalLM, get_cosine_schedule_with_warmup

V2_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = V2_DIR.parent
DATA_DIR = V2_DIR / "data"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
CKPT_DIR = V2_DIR / "checkpoints" / "gemma3_270m_sft_best"
LOG_DIR = V2_DIR / "logs"

MODEL_ID = "unsloth/gemma-3-270m-it"
MAX_SEQ_LEN = 128
LR = 2e-5
WARMUP_RATIO = 0.05
MICRO_BATCH = 16
GRAD_ACCUM = 4  # effective_batch_size = 64
EPOCHS = 3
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


def build_example_tokens(
    tokenizer: Any,
    src: str,
    tgt: str,
    max_len: int = MAX_SEQ_LEN,
) -> tuple[list[int], list[int]]:
    bos_tok = tokenizer.bos_token or "<bos>"
    eot_tok = "<end_of_turn>"
    prompt_str = f"{bos_tok}<start_of_turn>user\n粵：{src}{eot_tok}\n<start_of_turn>model\n"
    target_str = f"{tgt}{eot_tok}"

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt_str + target_str, add_special_tokens=False)

    # Verify exact prefix alignment & single BOS
    assert prompt_ids[0] == tokenizer.bos_token_id, f"Missing BOS: {prompt_ids[:3]}"
    assert len(prompt_ids) < 2 or prompt_ids[1] != tokenizer.bos_token_id, f"Double BOS detected: {prompt_ids[:4]}"
    if full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = tokenizer.encode(target_str, add_special_tokens=False)
        full_ids = prompt_ids + target_ids

    if len(full_ids) > max_len:
        # Never truncate target if avoidable; keep full prompt+target up to max_len
        full_ids = full_ids[:max_len]

    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[min(len(prompt_ids), len(full_ids)) :]
    return full_ids, labels


class SFTDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = MAX_SEQ_LEN) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for r in rows:
            ids, lbls = build_example_tokens(tokenizer, r["src"], r["tgt"], max_len=max_len)
            self.samples.append((ids, lbls))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


@dataclass
class SFTCollator:
    pad_token_id: int

    def __call__(self, batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        raw_max = max(len(x[0]) for x in batch)
        # Snap to 16-token buckets (<= 8 distinct shapes) so ROCm avoids per-length kernel JIT
        max_len = min(MAX_SEQ_LEN, ((raw_max + 15) // 16) * 16)
        input_ids = []
        attention_mask = []
        labels = []
        for ids, lbls in batch:
            pad_n = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbls + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@torch.no_grad()
def evaluate_val_loss(model: Gemma3ForCausalLM, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        active = int((labels[:, 1:] != -100).sum().item())
        if active > 0:
            total_loss += float(out.loss.item()) * active
            total_tokens += active
    model.train()
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def probe_eval_mini(
    model: Gemma3ForCausalLM,
    tokenizer: Any,
    eval_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    bos_tok = tokenizer.bos_token or "<bos>"
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = [i for i in {tokenizer.eos_token_id, eot_id} if i is not None]

    pos_ok = 0
    pos_tot = 0
    neg_ok = 0
    neg_tot = 0
    samples = []

    for it in eval_items:
        prompt = f"{bos_tok}<start_of_turn>user\n粵：{it['input']}<end_of_turn>\n<start_of_turn>model\n"
        enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        max_new = min(64, max(16, int(len(it["input"]) * 1.8) + 8))
        gen = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        out_ids = gen[0][enc["input_ids"].shape[1] :]
        pred = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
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
    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "ROCm/CUDA GPU is required for training!"
    device = torch.device("cuda:0")
    print(f"[Gemma3-270M] Device: {torch.cuda.get_device_name(0)}, bf16={torch.cuda.is_bf16_supported()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "right"

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    eval_items = load_jsonl(EVAL_MINI_PATH)

    print(f"Loaded train={len(train_rows)}, val={len(val_rows)}, eval_mini={len(eval_items)}")

    train_ds = SFTDataset(train_rows, tokenizer, max_len=MAX_SEQ_LEN)
    val_ds = SFTDataset(val_rows, tokenizer, max_len=MAX_SEQ_LEN)

    # Mandatory Target-only Loss Masking sanity print & assertion on example 0
    ex_ids, ex_lbls = train_ds[0]
    active_ids = [tid for tid, l in zip(ex_ids, ex_lbls) if l != -100]
    masked_ids = [tid for tid, l in zip(ex_ids, ex_lbls) if l == -100]
    print("=== LOSS MASKING VERIFICATION (example 0) ===")
    print("  Total tokens :", len(ex_ids))
    print("  Masked prefix:", repr(tokenizer.decode(masked_ids, skip_special_tokens=False)))
    print("  Active target:", repr(tokenizer.decode(active_ids, skip_special_tokens=False)))
    assert len(active_ids) >= 2 and len(masked_ids) >= 5, "Loss masking sanity check failed!"

    collator = SFTCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=MICRO_BATCH, shuffle=True, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=MICRO_BATCH * 2, shuffle=False, collate_fn=collator, num_workers=0)

    model = Gemma3ForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.config.use_cache = False

    # Weight decay exclusion for bias & LayerNorm/RMSNorm
    no_decay = ("bias", "norm", "layernorm", "rmsnorm")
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
    optimizer = torch.optim.AdamW(param_groups, lr=LR, betas=(0.9, 0.999), eps=1e-8)

    steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(total_opt_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    print(f"Training plan: micro_batch={MICRO_BATCH}, grad_accum={GRAD_ACCUM}, eff_batch={MICRO_BATCH*GRAD_ACCUM}")
    print(f"steps_per_epoch={steps_per_epoch}, total_opt_steps={total_opt_steps}, warmup_steps={warmup_steps}")

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start = time.perf_counter()

    # Initial baseline val loss
    init_val = evaluate_val_loss(model, val_loader, device)
    print(f"[step 0] initial val_loss={init_val:.4f}", flush=True)

    model.train()
    for epoch in range(1, EPOCHS + 1):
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
                raise RuntimeError(f"NaN/Inf loss encountered at epoch={epoch}, micro_step={step_idx}!")
            loss.backward()
            running_loss += float(out.loss.item())
            running_steps += 1

            is_accum_boundary = (step_idx % GRAD_ACCUM == 0) or (step_idx == len(train_loader))
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0:
                    avg_tr = running_loss / max(1, running_steps)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [ep {epoch}/{EPOCHS} | step {global_step}/{total_opt_steps}] "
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
                        model.save_pretrained(CKPT_DIR, safe_serialization=True)
                        tokenizer.save_pretrained(CKPT_DIR)
                        entry["saved_best"] = True
                    history.append(entry)

        probe = probe_eval_mini(model, tokenizer, eval_items, device)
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
        "model_id": MODEL_ID,
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_step,
        "train_time_sec": round(total_time, 1),
        "history": history,
    }
    (LOG_DIR / "gemma3_270m_train_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== Gemma-3-270M SFT Complete in {total_time/60:.1f}m | best_val_loss={best_val_loss:.4f} ===")


if __name__ == "__main__":
    main()
