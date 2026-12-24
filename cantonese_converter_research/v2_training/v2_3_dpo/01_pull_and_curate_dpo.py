#!/usr/bin/env python3
"""Pull opt-in telemetry events and curate On-Policy DPO pairs using a local LLM judge/teacher.

Workflow:
  1. Fetch incremental rows from Cloudflare Worker `/api/export` (or read `--input-jsonl`).
  2. Deduplicate and filter valid CJK utterances.
  3. Run the winning teacher/judge (OpenAI-compatible `llama-server`/vLLM endpoint OR local Transformers model)
     to produce authentic Hong Kong colloquial Cantonese references (`chosen`).
     Recommended winner from `teacher_benchmark_report.md` on `sctsvr1`:
       ./llama.cpp/build/bin/llama-server \\
         -m <path/to/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf> \\
         --host 127.0.0.1 --port 18090 -c 4096 -ngl 999 --split-mode layer --jinja
     Then run this script with:
       --base-url http://127.0.0.1:18090/v1
  4. Validate every `chosen` candidate deterministically (0 simplified leak, 100% G2P,
     no polarity flip, length bounds).
  5. Keep pairs where the deployed model's output (`rejected`) differs materially from `chosen`,
     splitting out a deterministic holdout slice for regression gating.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
REPO_ROOT = V2_DIR.parents[1]

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_DIR / "v2_2"))

from g2p_validator import G2PValidator, detect_simplified_chars, safe_s2t  # noqa: E402
from v2_2_utils import check_polarity_flip  # noqa: E402

CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")

SYSTEM_PROMPT = (
    "你係一位香港母語粵語專家。請將輸入嘅中文句子改寫成自然、地道嘅香港粵語口語（繁體中文）。\n"
    "只輸出改寫後嘅句子，唔好加任何解釋、引號或者拼音。"
    "如果輸入已經係地道香港粵語、菜名或專有名詞，請原樣輸出。"
)


def norm_text(s: str) -> str:
    return re.sub(r"[\s。？！，、；：,.!?;:~～…\"'“”‘’「」『』（）()]+", "", s.strip())


def pull_from_worker(endpoint: str, token: str, since_id: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = since_id
    base = endpoint.rstrip("/")
    while True:
        url = f"{base}/api/export?since_id={cursor}&limit=1000"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": "cantonese-dpo-curator/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8")
        batch = [json.loads(line) for line in body.splitlines() if line.strip()]
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1]["id"])
        if len(batch) < 1000:
            break
    return rows


def call_openai_compat(base_url: str, model: str, text: str, api_key: str = "local") -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    base_payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 96,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {**base_payload, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        req = urllib.request.Request(url, data=json.dumps(base_payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"]["content"] or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[0].strip('"“”\'「」『』') if lines else ""


def load_local_teacher(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    ).eval()

    def infer(text: str) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[-1] :], skip_special_tokens=True)
        gen = re.sub(r"<think>.*?</think>", "", gen, flags=re.DOTALL).strip()
        lines = [ln.strip() for ln in gen.splitlines() if ln.strip()]
        return lines[0].strip('"“”\'「」『』') if lines else ""

    return infer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-url", default=os.environ.get("TELEMETRY_WORKER_URL", ""))
    parser.add_argument("--token-file", type=Path, default=REPO_ROOT / "cloudflare_worker" / ".export_token.local")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--since-id", type=int, default=0)
    parser.add_argument(
        "--base-url",
        default="",
        help="OpenAI-compatible llama-server/vLLM endpoint (e.g. http://127.0.0.1:18090/v1)",
    )
    parser.add_argument(
        "--teacher-model",
        default="unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-Q2_K_XL",
    )
    parser.add_argument("--out-dir", type=Path, default=HERE / "curated_data")
    parser.add_argument("--holdout-pct", type=int, default=10)
    args = parser.parse_args()

    if args.input_jsonl:
        raw_rows = [json.loads(ln) for ln in args.input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        if not args.worker_url:
            raise SystemExit("Provide --worker-url or --input-jsonl")
        token = os.environ.get("EXPORT_TOKEN") or args.token_file.read_text(encoding="utf-8").strip()
        raw_rows = pull_from_worker(args.worker_url, token, since_id=args.since_id)

    print(f"Loaded {len(raw_rows)} raw telemetry rows")
    seen: set[str] = set()
    candidates: list[dict[str, str]] = []
    for row in raw_rows:
        inp = str(row.get("input_text", "")).strip()
        out = str(row.get("model_output", "")).strip()
        if not inp or not out or not CJK_RE.search(inp):
            continue
        if len(inp) > 64:
            continue
        stage = str(row.get("stage", ""))
        # Never let an LLM teacher overwrite verified gold rules/cache entries
        if stage in {"colloquialCache", "override"}:
            continue
        key = f"{norm_text(inp)}\0{norm_text(out)}"
        if key in seen:
            continue
        seen.add(key)
        candidates.append({"input": inp, "rejected": out, "stage": stage})

    print(f"Deduplicated candidates: {len(candidates)}")
    if not candidates:
        return 0

    if args.base_url:
        api_key = os.environ.get("TEACHER_API_KEY", "local")
        teacher_fn = lambda t: call_openai_compat(args.base_url, args.teacher_model, t, api_key)
    else:
        teacher_fn = load_local_teacher(args.teacher_model)

    validator = G2PValidator()
    train_pairs: list[dict[str, str]] = []
    holdout_pairs: list[dict[str, str]] = []
    dropped = {"same": 0, "simp": 0, "g2p": 0, "polarity": 0, "len": 0}

    for item in candidates:
        src_s2t = safe_s2t(item["input"])
        chosen_raw = teacher_fn(src_s2t)
        # Protect HK Cantonese verbal marker `吓` (haa5) from safe_s2t mapping it to `嚇` (scare)
        chosen = safe_s2t(chosen_raw.replace("吓", "下"))
        if not chosen:
            dropped["len"] += 1
            continue
        rejected_s2t = safe_s2t(item["rejected"])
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
        if bucket < args.holdout_pct:
            holdout_pairs.append(pair)
        else:
            train_pairs.append(pair)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("dpo_train.jsonl", train_pairs), ("dpo_holdout.jsonl", holdout_pairs)]:
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Curated train={len(train_pairs)}, holdout={len(holdout_pairs)}, dropped={dropped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
