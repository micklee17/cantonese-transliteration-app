#!/usr/bin/env python3
"""Pure PyTorch Seq2Seq DPO (+ NLL anchor) trainer for vocab-pruned text-only T5Gemma-2.

Runs on both CUDA (sctsvr1 A800) and ROCm (RX 9060 XT).
Starts directly from the 18,048-token BF16 checkpoint (`t5gemma2_270m_v2_2_pruned`)
with a frozen reference copy in memory (~810 MB combined BF16 weights!).

Loss:
  L = L_DPO(beta) + alpha * L_NLL(chosen)
where:
  L_DPO = -log sigmoid(beta * ((logp_pi(y_w|x) - logp_ref(y_w|x)) - (logp_pi(y_l|x) - logp_ref(y_l|x))))
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration, get_cosine_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def strip_vision(model: T5Gemma2ForConditionalGeneration) -> None:
    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        if getattr(model.model.encoder, "vision_tower", None) is not None:
            del model.model.encoder.vision_tower
            model.model.encoder.vision_tower = None
        if getattr(model.model.encoder, "multi_modal_projector", None) is not None:
            del model.model.encoder.multi_modal_projector
            model.model.encoder.multi_modal_projector = None
    gc.collect()


class Seq2SeqDpoDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], tok: Any, max_len: int = 64) -> None:
        eos_id = int(tok.eos_token_id)
        self.items: list[tuple[list[int], list[int], list[int]]] = []
        for r in rows:
            s = tok(r["src"], add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
            w = tok(r["chosen"], add_special_tokens=False, truncation=True, max_length=max_len - 2)["input_ids"] + [eos_id]
            l = tok(r["rejected"], add_special_tokens=False, truncation=True, max_length=max_len - 2)["input_ids"] + [eos_id]
            self.items.append((s, w, l))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], list[int]]:
        return self.items[idx]


def make_collate(pad_id: int):
    def pad_2d(seqs: list[list[int]], fill: int) -> torch.Tensor:
        mx = max(len(x) for x in seqs)
        t = torch.full((len(seqs), mx), fill, dtype=torch.long)
        for i, seq in enumerate(seqs):
            t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return t

    def collate(batch: list[tuple[list[int], list[int], list[int]]]) -> dict[str, torch.Tensor]:
        srcs = [b[0] for b in batch]
        chosen = [b[1] for b in batch]
        rejected = [b[2] for b in batch]
        src_ids = pad_2d(srcs, pad_id)
        src_mask = (src_ids != pad_id).long()
        return {
            "input_ids": src_ids,
            "attention_mask": src_mask,
            "chosen_labels": pad_2d(chosen, -100),
            "rejected_labels": pad_2d(rejected, -100),
        }

    return collate


def sequence_logps(
    model: T5Gemma2ForConditionalGeneration,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    avg_by_len: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (sum_or_avg_logp per sample, token_mean_nll)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    logits = out.logits.float()  # [B, T, V]
    mask = labels != -100
    safe_labels = labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask
    lengths = mask.sum(dim=-1).clamp(min=1)
    seq_sum = tok_logp.sum(dim=-1)
    seq_score = seq_sum / lengths if avg_by_len else seq_sum
    nll = -(seq_sum.sum() / lengths.sum())
    return seq_score, nll


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--nll-alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-model", action="store_true", default=True)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise SystemExit("Empty DPO train file")

    tok = AutoTokenizer.from_pretrained(args.base_ckpt)
    ds = Seq2SeqDpoDataset(rows, tok)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(int(tok.pad_token_id)))

    print(f"Loading policy & reference from {args.base_ckpt} onto {device} ({len(ds)} pairs)...", flush=True)
    policy = T5Gemma2ForConditionalGeneration.from_pretrained(
        args.base_ckpt, dtype=torch.bfloat16, attn_implementation="eager"
    )
    strip_vision(policy)
    policy.config.use_cache = False
    policy.to(device).train()

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Verify parameter update delta for smoke tests
    first_param = next(p for p in policy.parameters() if p.requires_grad)
    init_norm = float(first_param.detach().float().norm().item())

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(loader) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_opt_steps // 10), total_opt_steps)

    t0 = time.perf_counter()
    opt_steps = 0
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    history: list[dict[str, float]] = []

    for epoch in range(args.epochs):
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            chosen_labels = batch["chosen_labels"].to(device)
            rejected_labels = batch["rejected_labels"].to(device)

            with torch.no_grad():
                ref_w, _ = sequence_logps(ref_model, input_ids, attention_mask, chosen_labels)
                ref_l, _ = sequence_logps(ref_model, input_ids, attention_mask, rejected_labels)

            pi_w, nll_w = sequence_logps(policy, input_ids, attention_mask, chosen_labels)
            pi_l, _ = sequence_logps(policy, input_ids, attention_mask, rejected_labels)

            logits_diff = (pi_w - ref_w) - (pi_l - ref_l)
            dpo_loss = -F.logsigmoid(args.beta * logits_diff).mean()
            loss = (dpo_loss + args.nll_alpha * nll_w) / args.grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered: {loss}")

            loss.backward()
            micro += 1

            if micro % args.grad_accum == 0 or (args.max_steps > 0 and opt_steps + 1 >= args.max_steps and micro == args.grad_accum):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1
                margin = float((args.beta * logits_diff).mean().item())
                rec = {
                    "step": opt_steps,
                    "epoch": epoch + 1,
                    "dpo_loss": round(float(dpo_loss.item()), 4),
                    "nll_loss": round(float(nll_w.item()), 4),
                    "margin": round(margin, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": scheduler.get_last_lr()[0],
                }
                history.append(rec)
                print(f"  [step {opt_steps}/{total_opt_steps}] {rec}", flush=True)
                if args.max_steps > 0 and opt_steps >= args.max_steps:
                    break
        if args.max_steps > 0 and opt_steps >= args.max_steps:
            break

    # Flush any remaining accumulated gradients if epoch ended mid-accum
    if micro % args.grad_accum != 0 and (args.max_steps == 0 or opt_steps < args.max_steps):
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        opt_steps += 1

    final_norm = float(first_param.detach().float().norm().item())
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"DPO finished in {elapsed}s | opt_steps={opt_steps} | param_norm {init_norm:.6f} -> {final_norm:.6f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dpo_train_log.json").write_text(
        json.dumps({"steps": opt_steps, "elapsed_sec": elapsed, "history": history}, indent=2),
        encoding="utf-8",
    )

    if args.save_model and not args.no_save:
        policy.config.use_cache = True
        policy.save_pretrained(args.output_dir, safe_serialization=True)
        tok.save_pretrained(args.output_dir)
        print(f"Saved DPO checkpoint -> {args.output_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
