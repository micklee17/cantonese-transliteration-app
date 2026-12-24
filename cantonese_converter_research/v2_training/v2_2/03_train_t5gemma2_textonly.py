#!/usr/bin/env python3
"""Stage 1 / Track 2 (V2.2): Text-Only Stripped `jordimas/t5gemma-2-270m-270m` BF16 Full-SFT.

Strips vision submodules (`vision_tower`, `multi_modal_projector` ~417.6M params) BEFORE
initializing AdamW so the 15.8 GB RX 9060 XT fits full BF16 SFT cleanly on `data_v2_1/`
with `label_smoothing=0.0` and `no_repeat_ngram_size=3`.

After training, reloads `checkpoints/t5gemma2_270m_v2_2_sft_best` and runs BF16 inference
(Bare + `HybridCantonesePipelineV22`) on `eval_mini.jsonl` (65) and `data_v2_1/test.jsonl` (1,000),
saving predictions & GPU BF16 latency to `v2_2/t5gemma2_bf16_preds.json`.

Usage:
  PYTHONPATH=/home/mick/ai/t5gemma2_site HSA_ENABLE_DXG_DETECTION=1 HF_HOME=/home/mick/ai/caches/huggingface \
    /home/mick/venvs/cantonese-v2-rocm/bin/python -u v2_2/03_train_t5gemma2_textonly.py --epochs 5 --lr 3e-5
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration, get_cosine_schedule_with_warmup

V2_2_DIR = Path(__file__).resolve().parent
V2_DIR = V2_2_DIR.parent
RESEARCH_DIR = V2_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
LOG_DIR = V2_DIR / "logs"

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_2_DIR))

from evaluate_ab_comparison import bench_summary, load_jsonl, norm_text
from g2p_validator import safe_s2t
from v2_2_utils import HybridCantonesePipelineV22

MODEL_ID = "jordimas/t5gemma-2-270m-270m"
MAX_SRC_LEN = 64
MAX_TGT_LEN = 64
EVAL_EVERY_STEPS = 250
SEED = 42
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_vision_and_count(model: T5Gemma2ForConditionalGeneration) -> dict[str, Any]:
    """Removes `vision_tower` and `multi_modal_projector` and computes unique parameter counts."""
    tot_before = sum({id(p): p.numel() for p in model.parameters()}.values())
    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        if getattr(model.model.encoder, "vision_tower", None) is not None:
            del model.model.encoder.vision_tower
            model.model.encoder.vision_tower = None
        if getattr(model.model.encoder, "multi_modal_projector", None) is not None:
            del model.model.encoder.multi_modal_projector
            model.model.encoder.multi_modal_projector = None
    gc.collect()

    seen: set[int] = set()
    tot_after = emb = 0
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = p.numel()
        tot_after += n
        if "embed_tokens" in name or "lm_head" in name or "out_proj" in name:
            emb += n

    return {
        "total_before_strip": tot_before,
        "vision_stripped_params": tot_before - tot_after,
        "total_text_only_params": tot_after,
        "embedding_params": emb,
        "text_body_params": tot_after - emb,
        "embedding_share_pct": round(100.0 * emb / max(1, tot_after), 2),
    }


def load_textonly_t5gemma2(
    model_path: str | Path,
    device: torch.device | None = None,
) -> tuple[T5Gemma2ForConditionalGeneration, dict[str, Any]]:
    model = T5Gemma2ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    stats = strip_vision_and_count(model)
    if device is not None:
        model = model.to(device)
    return model, stats


class T5Gemma2Seq2SeqDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: Any) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        eos_id = tok.eos_token_id
        assert eos_id is not None, "GemmaTokenizer must define eos_token_id"
        for row in rows:
            src_ids = tok(
                row["src"],
                add_special_tokens=True,
                truncation=True,
                max_length=MAX_SRC_LEN,
            )["input_ids"]
            tgt_ids = tok(
                row["tgt"],
                add_special_tokens=False,
                truncation=True,
                max_length=MAX_TGT_LEN - 2,
            )["input_ids"] + [eos_id]
            self.samples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


class BucketSeq2SeqCollator:
    def __init__(self, pad_token_id: int, max_len: int = 64) -> None:
        self.pad_token_id = pad_token_id
        self.max_len = max_len

    def _bucket(self, n: int) -> int:
        return min(self.max_len, max(16, ((n + 15) // 16) * 16))

    def __call__(self, batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_s = self._bucket(max(len(x[0]) for x in batch))
        max_t = self._bucket(max(len(x[1]) for x in batch))
        bsz = len(batch)

        input_ids = torch.full((bsz, max_s), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_s), dtype=torch.long)
        labels = torch.full((bsz, max_t), -100, dtype=torch.long)

        for i, (s, t) in enumerate(batch):
            sl = min(len(s), max_s)
            tl = min(len(t), max_t)
            input_ids[i, :sl] = torch.tensor(s[:sl], dtype=torch.long)
            attention_mask[i, :sl] = 1
            labels[i, :tl] = torch.tensor(t[:tl], dtype=torch.long)

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


@torch.no_grad()
def evaluate_val_loss(model: T5Gemma2ForConditionalGeneration, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    tot_loss = 0.0
    n_batches = 0
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        tot_loss += float(out.loss.detach().item())
        n_batches += 1
    model.train()
    return tot_loss / max(1, n_batches)


@torch.no_grad()
def generate_one(
    model: T5Gemma2ForConditionalGeneration,
    tok: Any,
    src_text: str,
    device: torch.device,
) -> tuple[str, float, float]:
    enc = tok(
        src_text,
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_SRC_LEN,
        return_tensors="pt",
    ).to(device)
    max_new = min(60, max(16, int(len(src_text) * 1.8) + 8))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen = model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    pred = tok.decode(gen[0], skip_special_tokens=True).strip()
    return pred, total_ms, total_ms


@torch.no_grad()
def probe_eval_mini(
    model: T5Gemma2ForConditionalGeneration,
    tok: Any,
    eval_items_s2t: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    model.eval()
    pos_ok = pos_tot = neg_ok = neg_tot = 0
    samples = []
    for it in eval_items_s2t:
        pred, _, _ = generate_one(model, tok, it["input"], device)
        p_norm = norm_text(pred)
        if it["should_rewrite"]:
            pos_tot += 1
            variants = {norm_text(v) for v in it.get("acceptable_variants", [])}
            variants.add(norm_text(it["reference"]))
            if p_norm in variants:
                pos_ok += 1
        else:
            neg_tot += 1
            if p_norm == norm_text(it["input"]):
                neg_ok += 1
        if len(samples) < 6:
            samples.append({"id": it["id"], "in": it["input"], "ref": it["reference"], "pred": pred})
    model.config.use_cache = prev_cache
    model.train()
    return {
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "neg_exact_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "samples": samples,
    }


def save_bf16_checkpoint(model: T5Gemma2ForConditionalGeneration, tok: Any, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    if model.generation_config is not None:
        model.generation_config.no_repeat_ngram_size = 3
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tok.save_pretrained(ckpt_dir)
    model.config.use_cache = prev_cache


def run_post_train_inference(ckpt_dir: Path, device: torch.device) -> None:
    print(f"\n=== T5Gemma-2 BF16 Post-Train Inference from {ckpt_dir} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model, param_stats = load_textonly_t5gemma2(ckpt_dir, device=device)
    model.config.use_cache = True
    model.eval()

    def infer_fn(s: str) -> tuple[str, float, float]:
        return generate_one(model, tok, s, device)

    eval_mini = load_jsonl(EVAL_MINI_PATH)
    test_v21 = load_jsonl(DATA_V21_DIR / "test.jsonl")

    # Warmup + timed BF16 latency on eval_mini (+safe_s2t)
    bench_inputs = [safe_s2t(it["input"]) for it in eval_mini]
    for q in bench_inputs[:10]:
        infer_fn(q)
    l2_em_recs = [infer_fn(q)[1:] for q in bench_inputs]
    l2_em_lat = bench_summary(l2_em_recs)

    # Bare predictions (safe_s2t input/output guard)
    bare_em_preds = [safe_s2t(infer_fn(safe_s2t(it["input"]))[0]) for it in eval_mini]
    bare_test_preds = []
    for idx, it in enumerate(test_v21):
        bare_test_preds.append(safe_s2t(infer_fn(it["src"])[0]))
        if (idx + 1) % 200 == 0:
            print(f"  [Bare test infer] {idx + 1}/{len(test_v21)}", flush=True)

    # Full Hybrid predictions (L0 + L1 + L2 T5Gemma-2 BF16 + Polarity Guard)
    hyb_em_pipe = HybridCantonesePipelineV22(l2_infer_fn=infer_fn)
    hyb_em_res = [hyb_em_pipe.run_single(it["input"]) for it in eval_mini]
    hyb_em_preds = [x[0] for x in hyb_em_res]
    hyb_em_stages = dict(Counter(x[1] for x in hyb_em_res))

    hyb_test_pipe = HybridCantonesePipelineV22(l2_infer_fn=infer_fn)
    hyb_test_res = []
    for idx, it in enumerate(test_v21):
        hyb_test_res.append(hyb_test_pipe.run_single(it.get("orig_src", it["src"])))
        if (idx + 1) % 200 == 0:
            print(f"  [Hybrid test infer] {idx + 1}/{len(test_v21)}", flush=True)
    hyb_test_preds = [x[0] for x in hyb_test_res]
    hyb_test_stages = dict(Counter(x[1] for x in hyb_test_res))

    hyb_em_lat = bench_summary([(r[2], r[3]) for r in hyb_em_res])
    hyb_test_lat = bench_summary([(r[2], r[3]) for r in hyb_test_res])

    payload = {
        "model_id": MODEL_ID,
        "ckpt_dir": str(ckpt_dir),
        "params": param_stats,
        "precision": "bfloat16",
        "no_repeat_ngram_size": 3,
        "eval_mini": {
            "bare_preds": bare_em_preds,
            "hybrid_preds": hyb_em_preds,
            "hybrid_stages": hyb_em_stages,
            "hybrid_stage_per_item": [r[1] for r in hyb_em_res],
            "polarity_triggers": hyb_em_pipe.polarity_triggers,
            "l2_gpu_bf16_lat": l2_em_lat,
            "hybrid_gpu_bf16_lat": hyb_em_lat,
        },
        "test_1000": {
            "bare_preds": bare_test_preds,
            "hybrid_preds": hyb_test_preds,
            "hybrid_stages": hyb_test_stages,
            "hybrid_stage_per_item": [r[1] for r in hyb_test_res],
            "polarity_triggers": hyb_test_pipe.polarity_triggers,
            "hybrid_gpu_bf16_lat": hyb_test_lat,
        },
    }
    out_path = V2_2_DIR / "t5gemma2_bf16_preds.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved T5Gemma-2 BF16 predictions -> {out_path} | L2 GPU P50={l2_em_lat['total_p50_ms']} ms", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY_STEPS)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    ckpt_dir = V2_DIR / "checkpoints" / "t5gemma2_270m_v2_2_sft_best"
    assert torch.cuda.is_available(), "ROCm/CUDA GPU is required!"
    device = torch.device("cuda:0")

    if args.eval_only:
        run_post_train_inference(ckpt_dir, device)
        return

    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[T5Gemma-2 Text-Only V2.2] Device: {torch.cuda.get_device_name(0)} | epochs={args.epochs} "
        f"| lr={args.lr} | micro_bs={args.micro_batch} | grad_accum={args.grad_accum} "
        f"| eff_bs={args.micro_batch * args.grad_accum} | grad_ckpt={args.grad_ckpt}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model, param_stats = load_textonly_t5gemma2(MODEL_ID, device=device)
    print(f"[T5Gemma-2 Param Audit] {json.dumps(param_stats)}", flush=True)

    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_rows = load_jsonl(DATA_V21_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_V21_DIR / "val.jsonl")
    eval_items_s2t = []
    for it in load_jsonl(EVAL_MINI_PATH):
        cit = dict(it)
        cit["input"] = safe_s2t(it["input"])
        eval_items_s2t.append(cit)

    train_ds = T5Gemma2Seq2SeqDataset(train_rows, tok)
    val_ds = T5Gemma2Seq2SeqDataset(val_rows, tok)

    ex_src, ex_lbl = train_ds[0]
    ex_dec_in = model.prepare_decoder_input_ids_from_labels(torch.tensor([ex_lbl]))[0].tolist()
    print(
        f"[Sanity ex0] rows={len(train_ds)} | src_ids={ex_src[:12]} ({tok.decode(ex_src)}) "
        f"| lbl={ex_lbl[:12]} ({tok.decode(ex_lbl)}) | dec_in={ex_dec_in[:12]}",
        flush=True,
    )

    collator = BucketSeq2SeqCollator(pad_token_id=tok.pad_token_id, max_len=MAX_SRC_LEN)
    train_loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch * 2, shuffle=False, collate_fn=collator, num_workers=0)

    no_decay = ("bias", "layernorm", "layer_norm", "_norm")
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

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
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
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = out.loss / args.grad_accum
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch={epoch}, step={step_idx}!")
            loss.backward()
            running_loss += float(out.loss.detach().item())
            running_steps += 1

            if (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    avg_tr = running_loss / max(1, running_steps)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t_start
                    max_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [ep {epoch}/{args.epochs} | step {global_step}/{total_opt_steps}] "
                        f"train_loss={avg_tr:.4f} lr={lr_now:.2e} vram_peak={max_mem_gb:.2f}GB elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_steps = 0

                if global_step % args.eval_every == 0 or global_step == total_opt_steps:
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
                        save_bf16_checkpoint(model, tok, ckpt_dir)
                        entry["saved_best"] = True
                    history.append(entry)

        probe = probe_eval_mini(model, tok, eval_items_s2t, device)
        print(
            f"[Epoch {epoch} eval_mini (+s2t, ng3) probe] pos_exact_var={probe['pos_exact_variant_pct']}% | "
            f"neg_exact={probe['neg_exact_pct']}%",
            flush=True,
        )
        for s in probe["samples"][:4]:
            print(f"    {s['id']}: {s['in']} -> {s['pred']} (ref: {s['ref']})", flush=True)
        history.append({"epoch_end": epoch, "probe": probe})

    total_time = time.perf_counter() - t_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    summary = {
        "model_id": MODEL_ID,
        "arch": "t5gemma2_270m_270m_textonly_v2_2",
        "params": param_stats,
        "epochs": args.epochs,
        "lr": args.lr,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "grad_ckpt": args.grad_ckpt,
        "label_smoothing": 0.0,
        "no_repeat_ngram_size": 3,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "best_val_loss": round(best_val_loss, 5),
        "total_opt_steps": global_step,
        "train_time_sec": round(total_time, 1),
        "peak_vram_gb": peak_vram_gb,
        "history": history,
    }
    (LOG_DIR / "t5gemma2_270m_v2_2_train_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"=== T5Gemma-2 V2.2 SFT Complete in {total_time/60:.1f}m | best_val_loss={best_val_loss:.4f} | peak_vram={peak_vram_gb}GB ===",
        flush=True,
    )

    del model, optimizer, scheduler, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

    run_post_train_inference(ckpt_dir, device)


if __name__ == "__main__":
    main()
