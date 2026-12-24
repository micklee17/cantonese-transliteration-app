#!/usr/bin/env python3
"""Stage 1.2b: Resumable Flagship Quality Gate & Rewrite Polish Pass (30 pairs/batch).

Inspects raw positive synthesis outputs (`backtrans.jsonl` and `scenarios.jsonl`) and
classifies each `(src, tgt)` pair as:
- keep: already natural, idiomatic HK Cantonese preserving 100% of `src` meaning in HK Traditional orthography
- fix : rewrite `tgt` into genuine native HK spoken Cantonese (eliminating formalisms, semantic omissions, or typos)
- drop: classical poetry, Bible/religious scripture, news/broadcast prose, or broken/nonsensical utterances

Outputs resumable files:
- v2_training/data/raw/polished_backtrans.jsonl
- v2_training/data/raw/polished_scenarios.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

V2_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = V2_DIR / "data" / "raw"

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
POLISH_MODELS = [
    "qwen4-max",
    "qwen3.5-plus",
    "deepseek-v4.1-flash",
    "glm-5.3",
    "kimi-k3.1-pro",
    "qwen3.8-flash",
]

POLISH_SYS = """你是極度嚴謹的香港粵語母語語言學家。任務：審查「書面語/普通話 (src) → 香港粵語口語 (tgt)」語料，確保每一條都達到 5/5 品質。
請對給定的每一批句對 (0..N-1) 判斷並輸出以下三種動作之一：
1. "keep"：原 tgt 已經完整準確保留 src 語義（無漏譯、無幻覺），且為地道自然香港口語及香港繁體正字。
2. "fix" ：原 tgt 語義有小偏差／漏譯、略帶書面腔（如「請記得、時刻表、確實位置、請將、把、但是、然後、附近、服務員、誘人、直行、包裝裝飾」）、或有錯別字（如「兜左、𡁵、渠、重有、既、個喎」）。請將其重寫為最地道自然的香港粵語口語（必須保留 src 全部核心意思，嚴格使用香港繁體正字，如 嘅/咗/喺/唔/冇/畀/嚟/啲/佢/邊度/幾多/埋單/拎走/船期表/呢頭/入面 等），並填入 "tgt"。
3. "drop"：原句屬古詩詞（如「波光裡的艷影」）、聖經經文、新聞/港鐵廣播官腔、語意破碎難以理解的口吃片段、或明顯無意義句子，直接淘汰。

輸出規則：
- 只輸出合法 JSON Array：[{"idx": int, "action": "keep"|"fix"|"drop", "tgt": "..." (僅 action=="fix" 時提供)}]。
- 切勿在 "fix" 時改動 src，也切勿輸出任何簡體字或額外解釋。"""


class PolishPool:
    def __init__(self, models: list[str]) -> None:
        self.models = list(models)
        self.active_idx = 0
        self.exhausted: set[str] = set()
        self.no_thinking_unsupported: set[str] = set()
        self._lock = asyncio.Lock()

    async def current_model(self) -> str:
        async with self._lock:
            while self.active_idx < len(self.models) and self.models[self.active_idx] in self.exhausted:
                self.active_idx += 1
            if self.active_idx >= len(self.models):
                raise RuntimeError("ALL polish models exhausted quota!")
            return self.models[self.active_idx]

    async def mark_exhausted(self, model_name: str, reason: str) -> None:
        async with self._lock:
            if model_name not in self.exhausted:
                self.exhausted.add(model_name)
                print(f"\n[POLISH FAILOVER] {model_name} exhausted ({reason[:100]})", flush=True)
            while self.active_idx < len(self.models) and self.models[self.active_idx] in self.exhausted:
                self.active_idx += 1
            if self.active_idx < len(self.models):
                print(f"[POLISH FAILOVER] Switched to {self.models[self.active_idx]}", flush=True)

    async def mark_no_thinking(self, model_name: str) -> None:
        async with self._lock:
            self.no_thinking_unsupported.add(model_name)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done_batches(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                bid = json.loads(line).get("polish_batch_id")
                if bid:
                    done.add(bid)
            except json.JSONDecodeError:
                continue
    return done


def extract_json_arr(text: str) -> list[dict[str, Any]]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    a, b = s.find("["), s.rfind("]")
    if a == -1 or b == -1:
        raise ValueError(f"No JSON array: {s[:200]}")
    return json.loads(s[a : b + 1])


async def polish_batch(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    pool: PolishPool,
    p_batch_id: str,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    lines = [f"{i}. src=「{r['src']}」 -> tgt=「{r['tgt']}」" for i, r in enumerate(rows)]
    u_prompt = f"請審查並打磨以下 {len(rows)} 條句對：\n" + "\n".join(lines)

    last_err: Exception | None = None
    attempts = 0
    while attempts < 6:
        model_name = await pool.current_model()
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "system", "content": POLISH_SYS}, {"role": "user", "content": u_prompt}],
            "temperature": 0.2,
            "max_tokens": 2200,
        }
        if model_name not in pool.no_thinking_unsupported:
            kwargs["extra_body"] = {"enable_thinking": False}

        async with sem:
            try:
                resp = await client.chat.completions.create(**kwargs)
                arr = extract_json_arr(resp.choices[0].message.content or "")
                by_idx = {int(x["idx"]): x for x in arr if isinstance(x, dict) and "idx" in x}

                kept_rows: list[dict[str, Any]] = []
                stats = {"keep": 0, "fix": 0, "drop": 0}
                for i, orig in enumerate(rows):
                    dec = by_idx.get(i)
                    if not dec:
                        # Fallback keep if single item omitted
                        out = dict(orig)
                        out["polish_batch_id"] = p_batch_id
                        out["polish_action"] = "keep_omitted"
                        kept_rows.append(out)
                        stats["keep"] += 1
                        continue
                    act = str(dec.get("action", "keep")).lower().strip()
                    if act == "drop":
                        stats["drop"] += 1
                        continue
                    out = dict(orig)
                    out["polish_batch_id"] = p_batch_id
                    out["polish_action"] = act
                    out["polish_model"] = model_name
                    if act == "fix":
                        new_tgt = str(dec.get("tgt", "")).strip()
                        if new_tgt:
                            out["tgt"] = new_tgt
                            stats["fix"] += 1
                        else:
                            stats["keep"] += 1
                    else:
                        stats["keep"] += 1
                    kept_rows.append(out)

                # Always ensure checkpoint marker even if all dropped (write 0-row batch? Wait: track via marker record if all dropped)
                if not kept_rows:
                    kept_rows.append({
                        "polish_batch_id": p_batch_id,
                        "polish_action": "all_dropped_marker",
                        "src": "",
                        "tgt": "",
                    })
                return kept_rows, stats
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                status = getattr(exc, "status_code", None)
                if status == 403 or "free quota" in err_str.lower() or "AllocationQuota" in err_str:
                    await pool.mark_exhausted(model_name, err_str)
                    continue
                if (status == 400 or "400" in err_str) and "enable_thinking" in err_str:
                    await pool.mark_no_thinking(model_name)
                    continue
                attempts += 1
                await asyncio.sleep(min(20.0, (2 ** attempts) + random.random()))
    raise RuntimeError(f"Polish batch {p_batch_id} failed: {last_err}")


async def run_polish(
    client: AsyncOpenAI,
    pool: PolishPool,
    src_path: Path,
    dst_path: Path,
    prefix: str,
    concurrency: int,
    batch_size: int = 30,
) -> dict[str, int]:
    rows = load_jsonl(src_path)
    done = load_done_batches(dst_path)
    batches = []
    for idx in range(0, len(rows), batch_size):
        bid = f"{prefix}_{idx // batch_size:04d}"
        if bid not in done:
            batches.append((bid, rows[idx : idx + batch_size]))

    print(f"[{prefix}] total_rows={len(rows)}, total_batches={(len(rows)+batch_size-1)//batch_size}, already_done={len(done)}, pending={len(batches)}")
    if not batches:
        return {"keep": 0, "fix": 0, "drop": 0, "errors": 0}

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    agg = {"keep": 0, "fix": 0, "drop": 0, "errors": 0, "done": 0}
    t0 = time.perf_counter()

    async def worker(bid: str, chunk: list[dict[str, Any]]) -> None:
        try:
            res_rows, st = await polish_batch(client, sem, pool, bid, chunk)
            async with lock:
                with open(dst_path, "a", encoding="utf-8") as f:
                    for r in res_rows:
                        if r.get("polish_action") == "all_dropped_marker":
                            # keep marker only so resume knows batch completed
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        else:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                agg["keep"] += st["keep"]
                agg["fix"] += st["fix"]
                agg["drop"] += st["drop"]
                agg["done"] += 1
                if agg["done"] % 25 == 0 or agg["done"] == len(batches):
                    el = time.perf_counter() - t0
                    rate = agg["done"] / max(0.01, el)
                    eta = (len(batches) - agg["done"]) / max(0.01, rate)
                    print(
                        f"  [{prefix}] {agg['done']}/{len(batches)} | keep={agg['keep']} fix={agg['fix']} drop={agg['drop']} "
                        f"| {rate:.2f} b/s | ETA {eta/60:.1f}m",
                        flush=True,
                    )
        except Exception as exc:
            async with lock:
                agg["errors"] += 1
                print(f"  [ERROR] {bid}: {exc}", flush=True)

    await asyncio.gather(*(worker(bid, ch) for bid, ch in batches))
    return agg


async def async_main(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY missing!")

    client = AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)
    pool = PolishPool(POLISH_MODELS)

    print(f"=== STAGE 1.2b POLISH PASS (models={POLISH_MODELS}, concurrency={args.concurrency}) ===")
    s_bt = await run_polish(
        client, pool,
        RAW_DIR / "backtrans.jsonl",
        RAW_DIR / "polished_backtrans.jsonl",
        "pol_bt",
        args.concurrency,
    )
    s_sc = await run_polish(
        client, pool,
        RAW_DIR / "scenarios.jsonl",
        RAW_DIR / "polished_scenarios.jsonl",
        "pol_sc",
        args.concurrency,
    )
    print("Polish complete:", json.dumps({"backtrans": s_bt, "scenarios": s_sc, "exhausted": sorted(pool.exhausted)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
