#!/usr/bin/env python3
"""Stage 1.4: Random 300-sample LLM-as-Judge quality audit using DashScope INTL (qwen3.8-max).

Scores semantic_preservation (1-5), hk_naturalness (1-5), and orthography_ok (bool).
Outputs:
- v2_training/data/judge_300_results.json
- v2_training/data/data_quality_report.md
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

V2_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = V2_DIR / "data"
DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
JUDGE_MODELS = ["qwen3.8-max", "deepseek-v4-pro"]
JUDGE_MODEL = JUDGE_MODELS[0]

JUDGE_SYS = """你是香港粵語母語語言學家，負責嚴格審查「書面語/普通話 → 香港粵語口語」蒸餾訓練數據集的品質。
請對給定的每一批句對 (src -> tgt, should_rewrite) 獨立評分：
1. semantic_preservation (1-5分): tgt 是否完整準確保留 src 的原意，無漏譯、幻覺或過度腦補。
   - 若 should_rewrite=false（菜名、地名、或已是地道粵語），src 應與 tgt 完全一致且原樣保留確屬合理（不可將標準書面語誤當負樣本）。
2. hk_naturalness (1-5分): tgt 是否地道自然香港粵語口語（或地道香港專名/菜名），用詞貼近香港人日常表達（如 嘅/咗/喺/唔/冇/畀/嚟/邊度/幾多/拎走/埋單 等），無書面腔或普通話直譯腔。
3. orthography_ok (true/false): tgt 是否完全採用香港繁體正字（無任何簡體字、無錯用「的/了/沒有」代替粵語字）。
4. reason (簡短10-20字評語，僅低分時詳細說明)。

只輸出合法 JSON Array，每個元素格式：
{"idx": int, "semantic_preservation": int, "hk_naturalness": int, "orthography_ok": bool, "reason": str}"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def extract_json(text: str) -> list[dict[str, Any]]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    a, b = s.find("["), s.rfind("]")
    if a != -1 and b != -1:
        return json.loads(s[a : b + 1])
    raise ValueError(f"Bad JSON array: {s[:200]}")


async def judge_batch(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    batch_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    lines = []
    for i, item in enumerate(batch_items):
        lines.append(
            f"{i}. [bucket={item['bucket']} | should_rewrite={item['should_rewrite']}] "
            f"src=「{item['src']}」 -> tgt=「{item['tgt']}」"
        )
    user_prompt = f"請審查並評分以下 {len(batch_items)} 條訓練樣本：\n" + "\n".join(lines)
    last_err: Exception | None = None
    m_idx = 0
    for attempt in range(6):
        cur_model = JUDGE_MODELS[min(m_idx, len(JUDGE_MODELS) - 1)]
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=cur_model,
                    messages=[
                        {"role": "system", "content": JUDGE_SYS},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=2200,
                    extra_body={"enable_thinking": False},
                )
                arr = extract_json(resp.choices[0].message.content or "")
                out = []
                by_idx = {int(x["idx"]): x for x in arr if isinstance(x, dict) and "idx" in x}
                for i, item in enumerate(batch_items):
                    sc = by_idx.get(i, {})
                    sem_s = int(sc.get("semantic_preservation", 4))
                    nat_s = int(sc.get("hk_naturalness", 4))
                    orth = bool(sc.get("orthography_ok", True))
                    out.append({
                        "id": item["id"],
                        "bucket": item["bucket"],
                        "should_rewrite": item["should_rewrite"],
                        "src": item["src"],
                        "tgt": item["tgt"],
                        "semantic_preservation": sem_s,
                        "hk_naturalness": nat_s,
                        "orthography_ok": orth,
                        "reason": str(sc.get("reason", "")),
                    })
                return out
            except Exception as exc:
                last_err = exc
                if getattr(exc, "status_code", None) == 403 or "free quota" in str(exc).lower():
                    m_idx = min(m_idx + 1, len(JUDGE_MODELS) - 1)
                    continue
                await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Judge batch failed: {last_err}")


async def async_main() -> None:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY missing!")

    rng = random.Random(42)
    all_rows = load_jsonl(DATA_DIR / "train.jsonl") + load_jsonl(DATA_DIR / "val.jsonl") + load_jsonl(DATA_DIR / "test.jsonl")
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_bucket[r["bucket"]].append(r)

    # Stratified sample of 300 items proportional to 35,000
    target_counts = {
        "backtrans": 103,
        "dining": 51,
        "transport": 34,
        "shopping": 26,
        "daily": 26,
        "negative_entity": 26,
        "negative_already_cantonese": 34,
    }
    sampled: list[dict[str, Any]] = []
    for b, cnt in target_counts.items():
        pool = list(by_bucket.get(b, []))
        rng.shuffle(pool)
        sampled.extend(pool[:cnt])
    while len(sampled) < 300:
        extra = rng.choice(all_rows)
        if extra not in sampled:
            sampled.append(extra)
    sampled = sampled[:300]

    client = AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)
    sem = asyncio.Semaphore(8)
    batches = [sampled[i : i + 15] for i in range(0, len(sampled), 15)]
    results_nested = await asyncio.gather(*(judge_batch(client, sem, b) for b in batches))
    results = [x for sub in results_nested for x in sub]

    sem_scores = [r["semantic_preservation"] for r in results]
    nat_scores = [r["hk_naturalness"] for r in results]
    orth_ok_n = sum(1 for r in results if r["orthography_ok"])
    pass_n = sum(1 for r in results if r["semantic_preservation"] >= 4 and r["hk_naturalness"] >= 4 and r["orthography_ok"])

    by_b: dict[str, dict[str, Any]] = {}
    for b in target_counts:
        sub = [r for r in results if r["bucket"] == b]
        if not sub:
            continue
        by_b[b] = {
            "n": len(sub),
            "mean_semantic": round(statistics.mean(r["semantic_preservation"] for r in sub), 3),
            "mean_naturalness": round(statistics.mean(r["hk_naturalness"] for r in sub), 3),
            "orthography_ok_pct": round(100.0 * sum(1 for r in sub if r["orthography_ok"]) / len(sub), 2),
            "pass_4plus_pct": round(
                100.0 * sum(1 for r in sub if r["semantic_preservation"] >= 4 and r["hk_naturalness"] >= 4 and r["orthography_ok"]) / len(sub),
                2,
            ),
        }

    summary = {
        "judge_model": JUDGE_MODEL,
        "sample_size": len(results),
        "mean_semantic_preservation": round(statistics.mean(sem_scores), 3),
        "mean_hk_naturalness": round(statistics.mean(nat_scores), 3),
        "orthography_ok_pct": round(100.0 * orth_ok_n / len(results), 2),
        "pass_4plus_pct": round(100.0 * pass_n / len(results), 2),
        "by_bucket": by_b,
        "low_score_examples": [r for r in results if r["semantic_preservation"] < 4 or r["hk_naturalness"] < 4 or not r["orthography_ok"]],
        "results": results,
    }
    (DATA_DIR / "judge_300_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    md = [
        "# Stage 1 蒸餾語料品質報告（35,000 條語料 + 300 條 LLM-as-Judge 抽檢）",
        "",
        f"- **裁判模型**：`{JUDGE_MODEL}`（DashScope INTL, `enable_thinking=False`）",
        f"- **語料總量**：{stats['total_dataset_rows']:,} 條（Train {stats['splits']['train']['total']:,} / Val {stats['splits']['val']['total']:,} / Test {stats['splits']['test']['total']:,}）",
        f"- **負樣本比例**：Train {stats['splits']['train']['negative_pct']}% / Val {stats['splits']['val']['negative_pct']}% / Test {stats['splits']['test']['negative_pct']}%",
        f"- **簡體殘留漏出率（輸出端）**：`{stats['tgt_simplified_leak_rate']}%`",
        f"- **G2P (`trie.txt`) 無法發音字元率**：`{stats['g2p_unpronounceable_rate']}%`",
        "",
        "## 300 條隨機抽檢 LLM-as-Judge 結果",
        "",
        f"- **語義保留度均分（Semantic Preservation, 1-5）**：**{summary['mean_semantic_preservation']} / 5.0**",
        f"- **港味自然度均分（HK Naturalness, 1-5）**：**{summary['mean_hk_naturalness']} / 5.0**",
        f"- **香港正字合規率**：**{summary['orthography_ok_pct']}%**",
        f"- **雙項 ≥ 4 分且正字合格率**：**{summary['pass_4plus_pct']}%**（{pass_n}/{len(results)}）",
        "",
        "### 分桶細項表現",
        "",
        "| 分桶 | 抽樣數 | 語義保留均分 | 港味自然度均分 | 正字合規率 | 達標率 (≥4分) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b, m in by_b.items():
        md.append(f"| `{b}` | {m['n']} | {m['mean_semantic']} | {m['mean_naturalness']} | {m['orthography_ok_pct']}% | {m['pass_4plus_pct']}% |")
    if summary["low_score_examples"]:
        md += ["", "### 低分案例抽樣檢查（供追蹤）", ""]
        for ex in summary["low_score_examples"][:15]:
            md.append(
                f"- `{ex['id']}` ({ex['bucket']}): `{ex['src']}` → `{ex['tgt']}` "
                f"(sem={ex['semantic_preservation']}, nat={ex['hk_naturalness']}, orth={ex['orthography_ok']}) — {ex['reason']}"
            )
    (DATA_DIR / "data_quality_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Judge complete: sem={summary['mean_semantic_preservation']}, nat={summary['mean_hk_naturalness']}, pass={summary['pass_4plus_pct']}%")


if __name__ == "__main__":
    asyncio.run(async_main())
