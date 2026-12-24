#!/usr/bin/env python3
"""Full scientific On-Policy DPO experiment on sctsvr1:
  Stage 0: Benchmark `DeepSeek-V4.1-Flash-1214 (Q8_0, --lazy-mode auto)` on `eval_mini.jsonl` (65 items)
           and save `results/q8_0_benchmark_result.json` using `benchmark_cantonese_teachers.py` protocol.
  Stage 1: Curate `dpo_batch_raw.jsonl` via `DeepSeek-V4.1-Flash-1214 (Q8_0, --lazy-mode auto)` `llama-server`
           with deterministic G2P, polarity, simplified-leak, length, `吓 -> 下` safeguards, AND
           bidirectional position-debiased Judge Margin Filtering (strict teacher win only; also saves
           `dpo_train_unfiltered.jsonl` on the same hash split for ablation).
  Stage 2: Train THREE DPO configs on A800 GPU starting from `base_ckpt_v2_2`:
             - Config A (`dpo_e2_lr5e6`, filtered): epochs=2, lr=5e-6, beta=0.1, nll_alpha=0.10
             - Config B (`dpo_e3_lr3e6`, filtered): epochs=3, lr=3e-6, beta=0.1, nll_alpha=0.15
             - Config C (`dpo_unfiltered_e2_lr5e6`, unfiltered ablation): epochs=2, lr=5e-6, beta=0.1, nll_alpha=0.10
  Stage 3: Evaluate `v2.2.0` baseline + all 3 DPO candidates on BOTH:
             - `eval_mini.jsonl` (65 unseen gold items)
             - `dpo_holdout.jsonl` (unseen held-out strict-win user distribution)
  Stage 4: Position-debiased blind pairwise A/B judge (DeepSeek `Q8_0`, both AB & BA orders)
           comparing BOTH the best gate-passing filtered candidate AND `dpo_unfiltered_e2_lr5e6`
           vs `v2.2.0` on every item where outputs differ.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RESULTS_DIR = HERE / "results"
OUT_DIR = HERE / "curated_data"

sys.path.insert(0, str(HERE))
import benchmark_cantonese_teachers as bct  # noqa: E402
from g2p_validator import G2PValidator, detect_simplified_chars, safe_s2t  # noqa: E402

POLARITY_RULES_SPEC: dict[str, list[str]] = json.loads(
    (DATA_DIR / "l1_l2_deterministic_rules.json").read_text(encoding="utf-8")
).get("polarity_rules", {})


def _mask_tokens(text: str, words: list[str]) -> str:
    out = text
    for w in words:
        out = out.replace(w, "")
    return out


def check_polarity_flip(src: str, pred: str) -> str | None:
    """Exact pure-Python port of v2_2_utils.check_polarity_flip (no onnxruntime dep)."""
    if not src or not pred or not POLARITY_RULES_SPEC:
        return None
    s_norm = safe_s2t(src)
    p_norm = safe_s2t(pred)
    close_s = POLARITY_RULES_SPEC["close_strict"]
    open_s = POLARITY_RULES_SPEC["open_strict"]
    if any(c in s_norm for c in close_s) and not any(o in s_norm for o in open_s):
        if any(o in p_norm for o in open_s) and not any(c in p_norm for c in POLARITY_RULES_SPEC["close_allow"]):
            return "open_close_flip(close->open)"
    if any(o in s_norm for o in open_s) and not any(c in s_norm for c in close_s):
        close_pred_strict = list(close_s) + ["閂門", "閂燈", "閂窗", "閂掣", "閂機", "熄燈", "熄機"]
        if any(c in p_norm for c in close_pred_strict) and not any(o in p_norm for o in POLARITY_RULES_SPEC["open_allow"]):
            return "open_close_flip(open->close)"
    past_s = POLARITY_RULES_SPEC["past_time"]
    fut_s = POLARITY_RULES_SPEC["future_time"]
    morn_s = POLARITY_RULES_SPEC["morning_time"]
    night_s = POLARITY_RULES_SPEC["night_time"]
    if any(t in s_norm for t in past_s) and not any(t in s_norm for t in ("明天", "明早", "明晚", "明日", "聽日", "聽朝", "今朝", "朝早")):
        if any(b in p_norm for b in POLARITY_RULES_SPEC["past_bad_pred"]) and not any(k in p_norm for k in ("昨", "尋", "琴")):
            return "temporal_flip(past->future_or_morning)"
    if any(t in s_norm for t in fut_s) and not any(k in s_norm for k in ("昨", "尋", "琴")):
        if any(t in p_norm for t in past_s) and not any(k in p_norm for k in ("明", "聽")):
            return "temporal_flip(future->past)"
    if any(t in s_norm for t in morn_s) and not any(k in s_norm for k in ("晚", "夜")):
        if any(t in p_norm for t in night_s) and not any(k in p_norm for k in ("早", "朝")):
            return "temporal_flip(morning->night)"
    up_a = POLARITY_RULES_SPEC["up_anchors"]
    dn_a = POLARITY_RULES_SPEC["down_anchors"]
    if any(u in s_norm for u in up_a) and not any(d in s_norm for d in dn_a):
        if any(d in p_norm for d in dn_a) and not any(u in p_norm for u in ("上", "搭", "坐")):
            return "direction_flip(up->down)"
    if any(d in s_norm for d in dn_a) and not any(u in s_norm for u in up_a):
        if any(u in p_norm for u in up_a) and not any(d in p_norm for d in ("落", "下", "出")):
            return "direction_flip(down->up)"
    s_lr = s_norm.replace("左右", "")
    p_lr = p_norm.replace("左右", "")
    if "左" in s_lr and "右" not in s_lr and "右" in p_lr and "左" not in p_lr:
        return "side_flip(left->right)"
    if "右" in s_lr and "左" not in s_lr and "左" in p_lr and "右" not in p_lr:
        return "side_flip(right->left)"
    bs_mask = POLARITY_RULES_SPEC["buy_sell_neutral"]
    s_bs = _mask_tokens(s_norm, bs_mask)
    p_bs = _mask_tokens(p_norm, bs_mask)
    if "買" in s_bs and "賣" not in s_bs and "賣" in p_bs and "買" not in p_bs:
        return "trade_flip(buy->sell)"
    if "賣" in s_bs and "買" not in s_bs and "買" in p_bs and "賣" not in p_bs:
        return "trade_flip(sell->buy)"
    q_markers = ("嗎", "呢", "？", "?", "有沒有", "還有沒有", "有冇", "是不是", "係咪", "會不會", "會唔會", "可不可以", "能不能", "好不好")
    neg_markers = ("冇", "唔", "未", "無", "非", "別", "沒", "休", "莫", "莫須", "咪", "切勿", "禁止", "不能")
    if ("沒有" in s_norm or "沒" in s_norm) and not any(q in s_norm for q in q_markers):
        if not any(n in p_norm for n in neg_markers) and "有" in p_norm:
            return "existence_flip(neg_dropped)"
    if any(a in s_norm for a in ("都有", "已有", "已經有")) and not any(n in s_norm for n in neg_markers) and not any(q in s_norm for q in q_markers):
        if "冇" in p_norm and "有" not in p_norm:
            return "existence_flip(pos_negated)"
    return None

CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")

JUDGE_SYSTEM = (
    "你係一位嚴格嘅香港母語粵語評審。你會見到一句中文原文，同埋兩個粵語改寫答案 A 同 B。\n"
    "請根據「地道香港口語程度、語意忠實度（唔好漏意或反轉否定）、自然度同埋菜名/地名/已是粵語時嘅保留準確度」揀出較好嘅一個。\n"
    "只輸出單一字母：A、B 或 T（平手/難分高下）。唔好加任何解釋或標點。"
)


def norm_text(s: str) -> str:
    return re.sub(r"[\s。？！，、；：,.!?;:~～…\"'“”‘’「」『』（）()]+", "", s.strip())


def corpus_chrf(hyps: list[str], refs: list[str], char_order: int = 6, beta: float = 2.0) -> float:
    p_scores: list[float] = []
    r_scores: list[float] = []
    for n in range(1, char_order + 1):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            hs = re.sub(r"\s+", "", h)
            rs = re.sub(r"\s+", "", r)
            hc = collections.Counter(hs[i : i + n] for i in range(max(0, len(hs) - n + 1)))
            rc = collections.Counter(rs[i : i + n] for i in range(max(0, len(rs) - n + 1)))
            match += sum((hc & rc).values())
            hyp_tot += sum(hc.values())
            ref_tot += sum(rc.values())
        if hyp_tot == 0 and ref_tot == 0:
            continue
        p_scores.append(match / hyp_tot if hyp_tot else 0.0)
        r_scores.append(match / ref_tot if ref_tot else 0.0)
    avg_p = sum(p_scores) / max(1, len(p_scores))
    avg_r = sum(r_scores) / max(1, len(r_scores))
    if avg_p + avg_r == 0:
        return 0.0
    b2 = beta * beta
    return round(100.0 * (1 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r), 2)


TEACHER_MODEL_ID = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:Q8_0"


def start_llama_server(first_gguf: str, port: int = 18093, log_name: str = "llama_server.log") -> tuple[subprocess.Popen[str], Any]:
    server_bin = HERE / "llama.cpp" / "build" / "bin" / "llama-server"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / log_name
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(server_bin),
            "-m",
            first_gguf,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "4096",
            "-ngl",
            "999",
            "--split-mode",
            "layer",
            "--lazy-mode",
            "auto",
            "--jinja",
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for _ in range(300):
        if proc.poll() is not None:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
            log_fh.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}): {tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    try:
                        smi = subprocess.run(
                            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        print(f"[llama-server ready on :{port}, log={log_path.name}] VRAM:\n{smi.stdout.strip()}", flush=True)
                    except Exception:
                        pass
                    return proc, log_fh
        except Exception:
            pass
        time.sleep(2)
    stop_proc(proc, log_fh)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.exists() else ""
    raise RuntimeError(f"llama-server health timeout after 600s: {tail}")


def stop_proc(proc: subprocess.Popen[str] | None, log_fh: Any = None) -> None:
    if proc:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if log_fh is not None:
        try:
            log_fh.flush()
            log_fh.close()
        except Exception:
            pass


def benchmark_teacher_eval_mini(
    port: int,
    eval_mini: list[dict[str, Any]],
    validator: G2PValidator,
    polarity_rules: dict[str, list[str]],
    dl_sec: float | None,
) -> dict[str, Any]:
    print(f"[Stage 0] Benchmarking {TEACHER_MODEL_ID} on eval_mini.jsonl ({len(eval_mini)} items)...", flush=True)
    preds_raw: list[str] = []
    latencies: list[float] = []
    for idx, it in enumerate(eval_mini):
        payload = {
            "model": "local",
            "messages": bct.make_messages(it["input"]),
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode("utf-8"))
        ms = (time.perf_counter() - t0) * 1000.0
        gen_text = resp["choices"][0]["message"]["content"] or ""
        preds_raw.append(gen_text)
        latencies.append(ms)
        if (idx + 1) % 15 == 0 or idx == 0:
            print(f"  [bench Q8_0] {idx + 1}/{len(eval_mini)} ({ms:.0f}ms): {it['input']} -> {bct.clean_model_output(gen_text)}", flush=True)

    raw_metrics = bct.score_predictions(eval_mini, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=False)
    post_metrics = bct.score_predictions(eval_mini, preds_raw, latencies, validator, polarity_rules, apply_safe_s2t_post=True)

    pos_records = [r for r in post_metrics["records"] if r["should_rewrite"]]
    neg_records = [r for r in post_metrics["records"] if not r["should_rewrite"]]
    clean_chrf = corpus_chrf([r["pred"] for r in pos_records], [r["reference"] for r in pos_records])
    neg_verbatim = sum(1 for r in neg_records if r["pred"].strip() == safe_s2t(r["input"]).strip())

    entry = {
        "model_id": TEACHER_MODEL_ID,
        "tag": "deepseek_v4_1_flash_1214_q8_0",
        "backend": "llama_cpp_cuda_lazy_auto",
        "download_sec": dl_sec,
        "clean_cjk_chrf_c6w0": clean_chrf,
        "neg_verbatim_count": neg_verbatim,
        "neg_total": len(neg_records),
        "raw": {k: v for k, v in raw_metrics.items() if k != "records"},
        "safe_s2t_post": {k: v for k, v in post_metrics.items() if k != "records"},
        "records": post_metrics["records"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "q8_0_benchmark_result.json"
    out_file.write_text(
        json.dumps({"deepseek_v4_1_flash_1214_q8_0": entry}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[Stage 0 DONE] Q8_0 exact={entry['safe_s2t_post']['pos_exact_variant_pct']}% | "
        f"clean_cjk_chrF={clean_chrf} | chrF++={entry['safe_s2t_post']['pos_chrf2']} | "
        f"neg_verbatim={neg_verbatim}/{len(neg_records)} | p50={entry['safe_s2t_post']['p50_latency_ms']}ms -> {out_file}",
        flush=True,
    )
    return entry


def chat_complete(port: int, system_prompt: str, user_prompt: str, max_tokens: int = 96) -> str:
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"]["content"] or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    return raw


def curate_with_teacher(
    port: int,
    raw_path: Path,
    validator: G2PValidator,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
    dict[str, int],
    dict[str, list[dict[str, str]]],
]:
    raw_rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: set[str] = set()
    candidates: list[dict[str, str]] = []
    for row in raw_rows:
        inp = str(row.get("input_text", "")).strip()
        out = str(row.get("model_output", "")).strip()
        stage = str(row.get("stage", ""))
        if not inp or not out or not CJK_RE.search(inp) or len(inp) > 64:
            continue
        if stage in {"colloquialCache", "override"}:
            continue
        key = f"{norm_text(inp)}\0{norm_text(out)}"
        if key in seen:
            continue
        seen.add(key)
        candidates.append({"input": inp, "rejected": out})

    print(
        f"[Stage 1] Curating {len(candidates)} unique on-policy candidates with DeepSeek Q8_0 + bidirectional Judge Margin Filter...",
        flush=True,
    )
    train_pairs: list[dict[str, str]] = []
    unfiltered_train_pairs: list[dict[str, str]] = []
    holdout_pairs: list[dict[str, str]] = []
    dropped = {
        "same": 0,
        "simp": 0,
        "g2p": 0,
        "polarity": 0,
        "len": 0,
        "margin_tie": 0,
        "teacher_worse": 0,
    }
    judge_samples: dict[str, list[dict[str, str]]] = {
        "strict_win": [],
        "margin_tie": [],
        "teacher_worse": [],
    }

    for idx, item in enumerate(candidates):
        src_s2t = safe_s2t(item["input"])
        raw_ans = chat_complete(port, bct.SYSTEM_PROMPT, src_s2t, max_tokens=96)
        chosen_clean = bct.clean_model_output(raw_ans).replace("吓", "下")
        chosen = safe_s2t(chosen_clean)
        rejected_s2t = safe_s2t(item["rejected"])
        if not chosen:
            dropped["len"] += 1
            continue
        if norm_text(chosen) == norm_text(rejected_s2t):
            dropped["same"] += 1
            continue
        ratio = len(chosen) / max(1, len(src_s2t))
        if ratio < 0.5 or ratio > 1.8:
            dropped["len"] += 1
            continue
        if detect_simplified_chars(chosen):
            dropped["simp"] += 1
            continue
        ok_g2p, _, _ = validator.check_text(chosen)
        if not ok_g2p:
            dropped["g2p"] += 1
            continue
        if check_polarity_flip(src_s2t, chosen) is not None:
            dropped["polarity"] += 1
            continue

        pair = {"src": src_s2t, "chosen": chosen, "rejected": rejected_s2t}
        bucket = int(hashlib.sha256(src_s2t.encode("utf-8")).hexdigest()[:8], 16) % 100
        split_label = "holdout" if bucket < 20 else "train"
        if bucket >= 20:
            unfiltered_train_pairs.append(pair)

        # Bidirectional position-debiased judge margin filter
        v1 = judge_pair(port, src_s2t, rejected_s2t, chosen)  # A=rejected, B=chosen
        v2 = judge_pair(port, src_s2t, chosen, rejected_s2t)  # A=chosen, B=rejected
        sample_rec = {
            "src": src_s2t,
            "chosen": chosen,
            "rejected": rejected_s2t,
            "ab": v1,
            "ba": v2,
            "split": split_label,
        }
        if v1 == "B" and v2 == "A":
            if bucket < 20:
                holdout_pairs.append(pair)
            else:
                train_pairs.append(pair)
            if len(judge_samples["strict_win"]) < 25:
                judge_samples["strict_win"].append(sample_rec)
            verdict = "strict_win"
        elif v1 == "A" and v2 == "B":
            dropped["teacher_worse"] += 1
            if len(judge_samples["teacher_worse"]) < 25:
                judge_samples["teacher_worse"].append(sample_rec)
            verdict = "teacher_worse"
        else:
            dropped["margin_tie"] += 1
            if len(judge_samples["margin_tie"]) < 25:
                judge_samples["margin_tie"].append(sample_rec)
            verdict = "margin_tie"

        if (idx + 1) % 25 == 0 or idx == 0:
            print(
                f"  [curate {idx+1}/{len(candidates)}] filt_train={len(train_pairs)} unfilt_train={len(unfiltered_train_pairs)} "
                f"hold={len(holdout_pairs)} tie={dropped['margin_tie']} worse={dropped['teacher_worse']} | "
                f"{verdict} ({v1}/{v2}): {src_s2t} -> {chosen} (vs {rejected_s2t})",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("dpo_train.jsonl", train_pairs),
        ("dpo_train_unfiltered.jsonl", unfiltered_train_pairs),
        ("dpo_holdout.jsonl", holdout_pairs),
    ]:
        (OUT_DIR / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(
        f"[Stage 1 DONE] train_filtered={len(train_pairs)}, train_unfiltered={len(unfiltered_train_pairs)}, "
        f"holdout={len(holdout_pairs)}, dropped={dropped}",
        flush=True,
    )
    return train_pairs, unfiltered_train_pairs, holdout_pairs, dropped, judge_samples


def eval_model_gpu(ckpt_dir: Path, eval_mini: list[dict[str, Any]], holdout: list[dict[str, str]], validator: G2PValidator) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = T5Gemma2ForConditionalGeneration.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="eager"
    )
    if getattr(model.model.encoder, "vision_tower", None) is not None:
        model.model.encoder.vision_tower = None
    if getattr(model.model.encoder, "multi_modal_projector", None) is not None:
        model.model.encoder.multi_modal_projector = None
    model = model.to(device).eval()

    def gen_one(inp: str) -> str:
        enc = tok(safe_s2t(inp), add_special_tokens=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, num_beams=1, do_sample=False, no_repeat_ngram_size=3)
        return safe_s2t(tok.decode(out[0], skip_special_tokens=True).strip())

    # 1. eval_mini (65 unseen gold items)
    pos_hyps, pos_refs = [], []
    pos_ok = pos_tot = neg_ok = neg_tot = simp = g2p = pol = 0
    mini_recs = []
    for it in eval_mini:
        inp = it["input"]
        pred = gen_one(inp)
        if detect_simplified_chars(pred):
            simp += 1
        ok_g2p, _, _ = validator.check_text(pred)
        if not ok_g2p:
            g2p += 1
        if check_polarity_flip(safe_s2t(inp), pred) is not None:
            pol += 1
        if it.get("should_rewrite", True):
            pos_tot += 1
            ref = it["reference"].strip()
            variants = {v.strip() for v in it.get("acceptable_variants", [])}
            variants.add(ref)
            hit = pred in variants
            if hit:
                pos_ok += 1
            pos_hyps.append(pred)
            pos_refs.append(ref)
            mini_recs.append({"id": it["id"], "input": inp, "reference": ref, "pred": pred, "exact": hit, "should_rewrite": True})
        else:
            neg_tot += 1
            hit = pred.strip() == safe_s2t(inp).strip()
            if hit:
                neg_ok += 1
            mini_recs.append({"id": it["id"], "input": inp, "reference": it["reference"], "pred": pred, "exact": hit, "should_rewrite": False})

    # 2. dpo_holdout (unseen held-out user distribution)
    h_hyps, h_refs = [], []
    h_ok = h_simp = h_g2p = h_pol = 0
    hold_recs = []
    for r in holdout:
        pred = gen_one(r["src"])
        if detect_simplified_chars(pred):
            h_simp += 1
        ok_g2p, _, _ = validator.check_text(pred)
        if not ok_g2p:
            h_g2p += 1
        if check_polarity_flip(r["src"], pred) is not None:
            h_pol += 1
        exact = norm_text(pred) == norm_text(r["chosen"])
        if exact:
            h_ok += 1
        h_hyps.append(pred)
        h_refs.append(r["chosen"])
        hold_recs.append({"src": r["src"], "chosen": r["chosen"], "rejected_v22": r["rejected"], "pred": pred, "exact": exact})

    del model
    torch.cuda.empty_cache()

    eval_mini_metrics = {
        "n_pos": pos_tot,
        "n_neg": neg_tot,
        "pos_exact_variant_pct": round(100.0 * pos_ok / max(1, pos_tot), 2),
        "pos_chrf_c6w0": corpus_chrf(pos_hyps, pos_refs),
        "neg_preservation_pct": round(100.0 * neg_ok / max(1, neg_tot), 2),
        "simp_leaks": simp,
        "g2p_fails": g2p,
        "polarity_flips": pol,
    }
    holdout_metrics = {
        "n": len(holdout),
        "exact_match_pct": round(100.0 * h_ok / max(1, len(holdout)), 2),
        "chrf_c6w0": corpus_chrf(h_hyps, h_refs),
        "simp_leaks": h_simp,
        "g2p_fails": h_g2p,
        "polarity_flips": h_pol,
    }
    gate_passed = simp == 0 and g2p == 0 and pol == 0 and eval_mini_metrics["neg_preservation_pct"] >= 98.0
    return {
        "eval_mini": eval_mini_metrics,
        "dpo_holdout": holdout_metrics,
        "gate_passed": gate_passed,
        "mini_records": mini_recs,
        "holdout_records": hold_recs,
    }


def judge_pair(port: int, src: str, a_text: str, b_text: str) -> str:
    user = f"原文：{src}\n答案 A：{a_text}\n答案 B：{b_text}"
    raw = chat_complete(port, JUDGE_SYSTEM, user, max_tokens=8).upper().strip()
    for ch in raw:
        if ch in ("A", "B", "T"):
            return ch
    return "T"


def blind_ab_eval(port: int, diffs: list[dict[str, str]], label: str) -> dict[str, Any]:
    wins = losses = ties = 0
    details = []
    for item in diffs:
        src, base_out, dpo_out = item["src"], item["base"], item["dpo"]
        v1 = judge_pair(port, src, base_out, dpo_out)  # A=base, B=dpo
        v2 = judge_pair(port, src, dpo_out, base_out)  # A=dpo, B=base
        if v1 == "B" and v2 == "A":
            outcome = "dpo_win"
            wins += 1
        elif v1 == "A" and v2 == "B":
            outcome = "base_win"
            losses += 1
        else:
            outcome = "tie"
            ties += 1
        details.append({"src": src, "base": base_out, "dpo": dpo_out, "ab": v1, "ba": v2, "outcome": outcome})
    print(f"  [Judge {label}] changed={len(diffs)} | dpo_win={wins}, base_win={losses}, tie={ties}", flush=True)
    return {"n_changed": len(diffs), "dpo_win": wins, "base_win": losses, "tie": ties, "items": details}


def main() -> int:
    meta = json.loads((HERE / "dpo_assets_meta.json").read_text(encoding="utf-8"))
    base_ckpt = Path(meta["base_ckpt"])
    ds_first_gguf = meta["ds_first_gguf"]
    dl_sec = meta.get("dl_sec")
    raw_path = HERE / "dpo_batch_raw.jsonl"
    eval_mini = bct.load_eval_mini(DATA_DIR / "eval_mini.jsonl")
    polarity_rules = bct.load_polarity_rules(DATA_DIR / "l1_l2_deterministic_rules.json")
    validator = G2PValidator(
        trie_path=DATA_DIR / "trie.txt",
        overrides_path=DATA_DIR / "phrase_overrides.json",
        syllable_map_path=DATA_DIR / "jyutping_to_mandarin_pinyin.json",
    )

    port = 18093
    # Stage 0 + Stage 1: Benchmark Q8_0 on eval_mini.jsonl, then curate dpo_batch_raw.jsonl
    proc, log_fh = start_llama_server(ds_first_gguf, port=port, log_name="llama_server_stage01.log")
    try:
        bench_q8 = benchmark_teacher_eval_mini(port, eval_mini, validator, polarity_rules, dl_sec)
        train_pairs, unfiltered_train_pairs, holdout_pairs, dropped, judge_samples = curate_with_teacher(
            port, raw_path, validator
        )
    finally:
        stop_proc(proc, log_fh)
    time.sleep(3)

    if len(train_pairs) < 10:
        raise RuntimeError(f"Too few judge-filtered strict_win train pairs ({len(train_pairs)})")

    # Stage 2: Train 3 DPO configs on A800 GPU (2 filtered + 1 unfiltered ablation)
    configs = [
        {"name": "dpo_e2_lr5e6", "train_file": "dpo_train.jsonl", "epochs": 2, "lr": "5e-6", "beta": "0.1", "nll_alpha": "0.1"},
        {"name": "dpo_e3_lr3e6", "train_file": "dpo_train.jsonl", "epochs": 3, "lr": "3e-6", "beta": "0.1", "nll_alpha": "0.15"},
        {"name": "dpo_unfiltered_e2_lr5e6", "train_file": "dpo_train_unfiltered.jsonl", "epochs": 2, "lr": "5e-6", "beta": "0.1", "nll_alpha": "0.1"},
    ]
    train_logs: dict[str, Any] = {}
    for cfg in configs:
        out_ckpt = HERE / cfg["name"]
        print(f"[Stage 2] Training {cfg['name']} ({cfg['train_file']}) on A800...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(HERE / "02_train_t5gemma2_dpo.py"),
                "--base-ckpt",
                str(base_ckpt),
                "--train-jsonl",
                str(OUT_DIR / cfg["train_file"]),
                "--output-dir",
                str(out_ckpt),
                "--epochs",
                str(cfg["epochs"]),
                "--batch-size",
                "4",
                "--grad-accum",
                "4",
                "--lr",
                cfg["lr"],
                "--beta",
                cfg["beta"],
                "--nll-alpha",
                cfg["nll_alpha"],
            ],
            check=True,
        )
        train_logs[cfg["name"]] = json.loads((out_ckpt / "dpo_train_log.json").read_text(encoding="utf-8"))

    # Stage 3: Evaluate baseline v2.2.0 + all 3 DPO candidates on identical sets
    print("[Stage 3] Evaluating baseline v2.2.0 and all 3 DPO candidates...", flush=True)
    evals: dict[str, Any] = {}
    for name, ckpt in [
        ("baseline_v2_2", base_ckpt),
        ("dpo_e2_lr5e6", HERE / "dpo_e2_lr5e6"),
        ("dpo_e3_lr3e6", HERE / "dpo_e3_lr3e6"),
        ("dpo_unfiltered_e2_lr5e6", HERE / "dpo_unfiltered_e2_lr5e6"),
    ]:
        res = eval_model_gpu(ckpt, eval_mini, holdout_pairs, validator)
        evals[name] = res
        print(f"  [{name}] eval_mini={res['eval_mini']} | dpo_holdout={res['dpo_holdout']} | gate={res['gate_passed']}", flush=True)

    # Pick best gate-passing filtered candidate by holdout chrF + eval_mini chrF
    candidates_ranked = sorted(
        [n for n in ("dpo_e2_lr5e6", "dpo_e3_lr3e6") if evals[n]["gate_passed"]],
        key=lambda n: (evals[n]["dpo_holdout"]["chrf_c6w0"] + evals[n]["eval_mini"]["pos_chrf_c6w0"]),
        reverse=True,
    )
    winner_name = candidates_ranked[0] if candidates_ranked else "dpo_e2_lr5e6"

    # Stage 4: Position-debiased blind A/B judge via DeepSeek Q8_0 (filtered winner AND unfiltered ablation)
    print(
        f"[Stage 4] Restarting llama-server (Q8_0, --lazy-mode auto) for blind A/B judging "
        f"({winner_name} and dpo_unfiltered_e2_lr5e6 vs baseline_v2_2)...",
        flush=True,
    )
    base_res = evals["baseline_v2_2"]
    win_res = evals[winner_name]
    unfilt_res = evals["dpo_unfiltered_e2_lr5e6"]

    def make_diffs(other_res: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        m_diffs = [
            {"src": b["input"], "base": b["pred"], "dpo": w["pred"]}
            for b, w in zip(base_res["mini_records"], other_res["mini_records"])
            if norm_text(b["pred"]) != norm_text(w["pred"])
        ]
        h_diffs = [
            {"src": b["src"], "base": b["pred"], "dpo": w["pred"]}
            for b, w in zip(base_res["holdout_records"], other_res["holdout_records"])
            if norm_text(b["pred"]) != norm_text(w["pred"])
        ]
        return m_diffs, h_diffs

    mini_diffs, hold_diffs = make_diffs(win_res)
    unfilt_mini_diffs, unfilt_hold_diffs = make_diffs(unfilt_res)
    proc2, log_fh2 = start_llama_server(ds_first_gguf, port=port, log_name="llama_server_stage4.log")
    try:
        judge_mini = blind_ab_eval(port, mini_diffs, f"{winner_name}_eval_mini")
        judge_hold = blind_ab_eval(port, hold_diffs, f"{winner_name}_dpo_holdout")
        judge_unfilt_mini = blind_ab_eval(port, unfilt_mini_diffs, "dpo_unfiltered_e2_lr5e6_eval_mini")
        judge_unfilt_hold = blind_ab_eval(port, unfilt_hold_diffs, "dpo_unfiltered_e2_lr5e6_dpo_holdout")
    finally:
        stop_proc(proc2, log_fh2)

    RESULTS_DIR.mkdir(exist_ok=True)
    report = {
        "teacher_model": TEACHER_MODEL_ID,
        "teacher_eval_mini": {
            "exact_variant_pct": bench_q8["safe_s2t_post"]["pos_exact_variant_pct"],
            "clean_cjk_chrf_c6w0": bench_q8["clean_cjk_chrf_c6w0"],
            "pos_chrf2": bench_q8["safe_s2t_post"]["pos_chrf2"],
            "neg_verbatim_count": bench_q8["neg_verbatim_count"],
            "p50_latency_ms": bench_q8["safe_s2t_post"]["p50_latency_ms"],
        },
        "curation": {
            "judge_margin_filter": True,
            "n_train_filtered": len(train_pairs),
            "n_train_unfiltered": len(unfiltered_train_pairs),
            "n_holdout": len(holdout_pairs),
            "dropped": dropped,
            "judge_samples": judge_samples,
        },
        "train_logs": train_logs,
        "selected_candidate": winner_name,
        "evaluations": {
            k: {
                "eval_mini": v["eval_mini"],
                "dpo_holdout": v["dpo_holdout"],
                "gate_passed": v["gate_passed"],
            }
            for k, v in evals.items()
        },
        "blind_judge": {
            "filtered_candidate": winner_name,
            "filtered": {
                "eval_mini": judge_mini,
                "dpo_holdout": judge_hold,
            },
            "unfiltered_candidate": "dpo_unfiltered_e2_lr5e6",
            "unfiltered": {
                "eval_mini": judge_unfilt_mini,
                "dpo_holdout": judge_unfilt_hold,
            },
        },
        "sample_diffs": {
            "eval_mini_all_changed": mini_diffs,
            "dpo_holdout_all_changed": hold_diffs,
            "unfiltered_eval_mini_all_changed": unfilt_mini_diffs,
            "unfiltered_dpo_holdout_all_changed": unfilt_hold_diffs,
        },
    }
    out_file = RESULTS_DIR / "dpo_validation_experiment.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED EXPERIMENT -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
