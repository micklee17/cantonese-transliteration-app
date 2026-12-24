#!/usr/bin/env python3
"""Stage 1.4 (V2.1): Synthesize & quality-filter 5,000 complex 15-25 char
word-order inversion and multi-clause sentences using `ALICLOUD_API_KEY`.

Synthesis failover chain:
  qwen3.7-plus -> qwen3.5-plus -> deepseek-v4-pro -> qwen3.8-flash -> deepseek-v4.1-flash
Quality filter (Judge):
  qwen3.8-max -> deepseek-v4-pro (`enable_thinking=False`)

Resumable raw candidate & judge checkpoints allow seamless restart on interruption.
Output: `data_v2_1/polished_inversions_5k.jsonl` (exact 5,000 gold rows).
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

V2_1_DIR = Path(__file__).resolve().parent
V2_DIR = V2_1_DIR.parent
RESEARCH_DIR = V2_DIR.parent
DATA_V21_DIR = V2_DIR / "data_v2_1"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V2_1_DIR))

from g2p_validator import (
    G2PValidator,
    canonicalize_hk_orthography,
    detect_simplified_chars,
    has_mandarin_leakage_in_positive,
    safe_s2t,
)
from llm_client import JUDGE_MODELS, SYNTH_MODELS, FailoverCaller

PUNCT_STRIP = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；：、·"

BANNED_TGT_TERMS = (
    "打包", "打折", "買單", "少糖", "充值", "後備箱", "勺子", "服務員",
    "拼桌", "很擠", "好擠", "小偷", "背包", "修圖", "修照片", "米飯",
    "菜單", "逛商場", "寬敞", "生氣", "靠窗", "小一碼", "洗髮水",
)

PATTERN_SPECS = [
    {
        "name": "comparative_inversion",
        "weight": 0.30,
        "desc": "比較句倒裝（A 比 B 更/多/好/貴/快/大/靜/遠... → A 好/多/貴/快/大/靜/遠過 B...；禁止生硬直譯『A比B好』）",
        "examples": [
            "書面語：地鐵雖然轉線有點麻煩，但肯定比坐巴士快得多。 → 粵語：地鐵轉線雖然係煩少少，不過一定快過搭巴士好多。",
            "書面語：這家店的凍奶茶確實比對面那間香滑很多。 → 粵語：呢間舖頭杯凍奶茶真係香滑過對面嗰間好多。",
            "書面語：週末商場的人流比平日多了好幾倍，非常擁擠。 → 粵語：週末商場人流多過平日幾倍，真係好逼。",
        ],
    },
    {
        "name": "sequential_inversion",
        "weight": 0.25,
        "desc": "先後動作與『先』後置倒裝（先 X 再 Y / 先讓我 X → X 咗先，再 Y / 等我 X 先；動詞後接『先』是關鍵特徵）",
        "examples": [
            "書面語：你先看清楚站牌上的總站名稱，免得坐反方向。 → 粵語：你睇清楚站牌上面個總站名先，費事搭錯方向。",
            "書面語：吃完這頓早餐之後，我們再去銅鑼灣逛商場。 → 粵語：食完呢餐早餐先，我哋再去銅鑼灣行商場啦。",
            "書面語：讓我先嚐嚐這碗湯夠不夠熱，太鹹我就不要了。 → 粵語：等我試下呢碗湯夠唔夠熱先，太鹹我就唔要喇。",
        ],
    },
    {
        "name": "ba_double_object_inversion",
        "weight": 0.23,
        "desc": "把字句與雙賓語倒裝（把 X 遞給我 / 給我一碗 X / 幫我把 X 收進袋子 → 將 X 遞畀我 / 遞支 X 畀我 / 畀碗 X 我；禁止殘留『把』字，受事與與事位置需符粵語習慣）",
        "examples": [
            "書面語：麻煩服務員幫我拿雙筷子和多一個小碗過來。 → 粵語：唔該侍應幫我攞對筷子同多隻碗仔過嚟吖。",
            "書面語：請幫我把行李箱放進出租車的後備箱裡吧。 → 粵語：唔該幫我放個行李箱入的士車尾箱啦。",
            "書面語：如果你不趕時間，把這張八達通順便增值一下。 → 粵語：如果你唔趕時間，順便將張八達通增值埋佢。",
        ],
    },
    {
        "name": "conditional_concessive_question",
        "weight": 0.22,
        "desc": "條件/轉折複句與正反問句（雖然...但是... / 不管...只要... / 如果...就... / 走紅隧嗎 → ...唔...㗎；兼顧香港交通、茶餐廳、購物、醫療、旅遊）",
        "examples": [
            "書面語：只要天氣不太差，就算要轉車我們也搭小巴去西貢。 → 粵語：只要天氣唔係太差，就算要轉車我哋都搭小巴入西貢。",
            "書面語：就算今天全場有折扣，這件外套還是超出我的預算。 → 粵語：就算今日全場有折，呢件褸都仲係超出我預算。",
            "書面語：請問這班巴士去不去機場？經過青馬大橋嗎？ → 粵語：唔該請問呢班巴士去唔去機場？行唔行青馬大橋㗎？",
        ],
    },
]

SUB_TOPICS = [
    "茶餐廳落單/轉飲品/拎走外賣/埋單計數",
    "港鐵/巴士/小巴/的士問路與過海隧道/車廂逼人",
    "商場買衫問尺碼/顏色/有冇折/電子支付/退換貨",
    "超巿買餸/講價/食物保鮮/過期與包裝完好",
    "屋企做家務/開關冷氣/修理電器/執房整理",
    "手機電腦故障/執相美顏/充電/Wi-Fi連線與app設定",
    "朋友約食飯/遲到等位/搭枱/傾偈安慰心情",
    "診所睇醫生/買藥/過敏叮囑/身體疲倦休息",
    "酒店入住/退房/寄放行李/問景點交通",
    "銀行櫃員機/八達通增值/郵局寄件/排隊辦手續",
]

LEXICON_HINTS = [
    "搭枱", "埋單", "拎走", "車尾箱", "增值", "匙羹", "餐牌", "白飯", "餸",
    "行商場", "碌卡", "闊落", "好逼", "賊仔", "背囊", "執相", "細一個碼",
    "有冇折", "洗頭水", "傾偈", "嬲", "尋晚", "好攰", "紅隧", "行唔行",
    "睇下先", "試下先", "差啲", "費事", "唔好意思", "隔籬", "幾多錢",
]

SYNTH_SYS = """你是精通中國內地/港台書面語及道地香港粵語口語的資深語言學家。
任務：按指定語法結構與生活主題，批量創作 25 條「書面語/普通話長句 (`src`) → 道地香港粵語口語 (`tgt`)」高質量平行訓練句。

嚴格規則：
1. 長度控制：`src` 長度必須為 15 至 26 個漢字/標點（多子句複句或長比較句），語氣自然像真實日常會話，不可像翻譯腔教科書。
2. 道地香港粵語 (`tgt`)：
   - 嚴禁簡體字；嚴禁「的、了、在、沒有、什麼、這個、我們、你們、他們、怎麼、為什麼、但是、如果...就(可適當用但忌生硬)」等普通話書面字詞殘留。
   - 正確運用地道港詞與助詞：`嘅、咗、喺、唔、冇、畀、嚟、咗先、過（比較）、晒、啲、嘢、邊度、幾多、點解、咁、仲、好逼、背囊、賊仔、拎走、埋單、餐牌、白飯、匙羹、車尾箱、增值、碌卡、有折、細一個碼、洗頭水、執相、傾偈、嬲、尋晚、好攰、搭枱、行商場、闊落` 等。
   - 必須具體體現題組要求的語序重排或正反問句結構，不可只是逐字換「嘅/咗」。
   - 避免直接抄襲範例句。
3. 風格覆蓋：同一批中約半數 `src` 使用日常大陸書面/普通話表達（如「把...」「比...更」「後備箱/打包/買單/打折/小偷」對應地道港語轉換，均以繁體或自然書面語寫出皆可），半數使用港台新聞/書面繁體表達。

只輸出合法 JSON Array（25 條）：[{"src": str, "tgt": str}]。"""

JUDGE_SYS = """你是極為嚴格的香港粵語語言學審核員，正在挑選最高品質的「書面語 → 香港粵語口語」長句訓練集。
請審核每一對 (src, tgt)：
- sem (1-5)：語義完整忠實度，無漏資訊、無幻覺。
- nat (1-5)：是否道地香港口語（語序重排是否自然如「快過」「做咗先」「遞畀我」，無普通話直譯腔或殘留「打包/打折/買單/服務員/米飯/菜單/後備箱/勺子/小偷/背包/很擠/靠窗座位」等未改寫詞彙）。
- orth_ok (bool)：全繁體香港正字無簡體、無「的/了/在/沒有/什麼/怎麼/把/我們」錯用、問嚇/比我錯字。
- action：
  - "keep"：sem >= 4 且 nat >= 4 且 orth_ok == true；
  - "fix"：語義正確但有個半個用字不夠港味或語序可更順，請直接給出修正後的 `fixed_tgt`；
  - "drop"：語義有誤、過短(<13字)、無意義重複或難以救回。

只輸出合法 JSON Array：[{"idx": int, "sem": int, "nat": int, "orth_ok": bool, "action": "keep"|"fix"|"drop", "fixed_tgt": str}]。"""


def norm_key(s: str) -> str:
    return re.sub(r"\s+", "", s).strip(PUNCT_STRIP)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


async def synthesize_raw_batches(
    target_raw: int,
    raw_path: Path,
    caller: FailoverCaller,
    rng: random.Random,
) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = load_jsonl(raw_path) if raw_path.exists() else []
    print(f"[synth] Existing raw inversion candidates: {len(existing)} (target={target_raw})", flush=True)
    if len(existing) >= target_raw:
        return existing

    needed = target_raw - len(existing)
    n_batches = (needed + 24) // 25
    batch_specs = []
    start_b = len(existing) // 25
    for b in range(n_batches):
        # Pick pattern deterministically proportional to weights
        r_val = ((start_b + b) % 100) / 100.0
        cum = 0.0
        chosen = PATTERN_SPECS[0]
        for spec in PATTERN_SPECS:
            cum += spec["weight"]
            if r_val < cum:
                chosen = spec
                break
        topic = SUB_TOPICS[(start_b + b) % len(SUB_TOPICS)]
        hints = rng.sample(LEXICON_HINTS, 6)
        batch_specs.append((b, chosen, topic, hints))

    async def gen_one(b_idx: int, spec: dict[str, Any], topic: str, hints: list[str]) -> list[dict[str, Any]]:
        ex_str = "\n".join(f"- {e}" for e in spec["examples"])
        u_prompt = (
            f"句型焦點：【{spec['name']}】{spec['desc']}\n"
            f"生活主題：{topic}\n"
            f"可自然融入的道地港詞靈感（按語境選用，毋須硬塞）：{', '.join(hints)}\n"
            f"參考示範風格：\n{ex_str}\n\n"
            f"請創作 25 條互不重複、長度 15–26 字的全新高品質句子對（批次 #{b_idx}）："
        )
        try:
            arr = await caller.chat_json_array(system=SYNTH_SYS, user=u_prompt, temperature=0.85, max_tokens=3600)
        except Exception as exc:
            print(f"[warn] Synth batch {b_idx} failed: {exc}", flush=True)
            return []
        rows = []
        for x in arr:
            src = str(x.get("src", "")).strip()
            tgt = str(x.get("tgt", "")).strip()
            if src and tgt:
                rows.append({"src": src, "tgt": tgt, "pattern": spec["name"], "topic": topic})
        return rows

    # Process in chunks of 40 batches so checkpoint file updates progressively
    for chunk_start in range(0, len(batch_specs), 40):
        chunk = batch_specs[chunk_start : chunk_start + 40]
        res = await asyncio.gather(*(gen_one(bi, sp, tp, hn) for bi, sp, tp, hn in chunk))
        new_rows = [row for sub in res for row in sub]
        if new_rows:
            with raw_path.open("a", encoding="utf-8") as fh:
                for row in new_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            existing.extend(new_rows)
        print(f"[synth] Progress: {len(existing)}/{target_raw} raw candidates", flush=True)
    return existing


async def judge_and_filter(
    raw_rows: list[dict[str, Any]],
    judged_path: Path,
    caller: FailoverCaller,
    validator: G2PValidator,
    forbidden_keys: set[str],
    eval_substrings: list[str],
) -> list[dict[str, Any]]:
    # Build deduplicated pre-screened pool first
    already_judged: dict[str, dict[str, Any]] = {}
    if judged_path.exists():
        for rec in load_jsonl(judged_path):
            already_judged[norm_key(rec["orig_src"])] = rec

    pre_screened: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    drops = Counter()

    for r in raw_rows:
        orig_src = r["src"].strip()
        src = safe_s2t(orig_src)
        tgt = canonicalize_hk_orthography(r["tgt"].strip(), is_positive_target=True, validator=validator)
        sk = norm_key(src)
        osk = norm_key(orig_src)
        tk = norm_key(tgt)
        if not sk or not tk or sk == tk:
            drops["same_or_empty"] += 1
            continue
        if len(orig_src) < 13 or len(orig_src) > 32:
            drops["len_out_of_range"] += 1
            continue
        ratio = len(tgt) / max(1, len(src))
        if not (0.5 <= ratio <= 1.8):
            drops["len_ratio"] += 1
            continue
        if sk in forbidden_keys or osk in forbidden_keys or tk in forbidden_keys or sk in seen_keys:
            drops["overlap_or_dup"] += 1
            continue
        if any(sub in sk or sub in tk for sub in eval_substrings):
            drops["eval_substring_overlap"] += 1
            continue
        seen_keys.add(sk)
        if osk in already_judged:
            continue
        pre_screened.append({
            "orig_src": orig_src,
            "src": src,
            "tgt": tgt,
            "pattern": r.get("pattern", "inversion"),
            "topic": r.get("topic", ""),
        })

    print(
        f"[judge] Raw={len(raw_rows)} | already_judged={len(already_judged)} | "
        f"to_judge={len(pre_screened)} | pre_drops={dict(drops)}",
        flush=True,
    )

    if pre_screened:
        batches = [pre_screened[i : i + 25] for i in range(0, len(pre_screened), 25)]

        async def judge_chunk(b_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            lines = [f"{j}. src=「{r['src']}」 | tgt=「{r['tgt']}」" for j, r in enumerate(b_rows)]
            u_prompt = "請嚴格審核以下長句轉換對：\n" + "\n".join(lines)
            try:
                arr = await caller.chat_json_array(system=JUDGE_SYS, user=u_prompt, temperature=0.0, max_tokens=2800)
            except Exception as exc:
                print(f"[warn] Judge batch failed: {exc}", flush=True)
                return []
            by_j = {int(x["idx"]): x for x in arr if "idx" in x}
            verdicts = []
            for j, r in enumerate(b_rows):
                v = by_j.get(j)
                if not v:
                    continue
                act = str(v.get("action", "drop")).lower()
                sem = int(v.get("sem", 0))
                nat = int(v.get("nat", 0))
                orth_ok = bool(v.get("orth_ok", False))
                final_tgt = r["tgt"]
                if act == "fix" and v.get("fixed_tgt"):
                    final_tgt = canonicalize_hk_orthography(str(v["fixed_tgt"]).strip(), is_positive_target=True, validator=validator)
                verdicts.append({
                    **r,
                    "tgt": final_tgt,
                    "sem": sem,
                    "nat": nat,
                    "orth_ok": orth_ok,
                    "action": act,
                })
            return verdicts

        for ch_start in range(0, len(batches), 32):
            chunk_res = await asyncio.gather(*(judge_chunk(b) for b in batches[ch_start : ch_start + 32]))
            flat = [x for sub in chunk_res for x in sub]
            if flat:
                with judged_path.open("a", encoding="utf-8") as fh:
                    for x in flat:
                        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
                for x in flat:
                    already_judged[norm_key(x["orig_src"])] = x
            print(f"[judge] Judged so far: {len(already_judged)}", flush=True)

    # Final hard validation on all judged rows
    gold: list[dict[str, Any]] = []
    final_seen: set[str] = set()
    final_drops = Counter()
    for x in already_judged.values():
        if x["action"] == "drop" or x["sem"] < 4 or x["nat"] < 4:
            final_drops["judge_rejected"] += 1
            continue
        if x["action"] == "keep" and not x["orth_ok"]:
            final_drops["orth_not_ok"] += 1
            continue
        src = safe_s2t(x["orig_src"])
        tgt = canonicalize_hk_orthography(x["tgt"], is_positive_target=True, validator=validator)
        sk = norm_key(src)
        tk = norm_key(tgt)
        if sk in forbidden_keys or tk in forbidden_keys or sk in final_seen or sk == tk:
            final_drops["dup_or_overlap"] += 1
            continue
        if detect_simplified_chars(src) or detect_simplified_chars(tgt):
            final_drops["simp_leak"] += 1
            continue
        ok_g2p, _, _ = validator.check_text(tgt)
        if not ok_g2p:
            final_drops["g2p_fail"] += 1
            continue
        if has_mandarin_leakage_in_positive(tgt):
            final_drops["mandarin_particle_leak"] += 1
            continue
        if any(term in tgt for term in BANNED_TGT_TERMS):
            final_drops["banned_residual_term"] += 1
            continue
        final_seen.add(sk)
        gold.append({
            "src": src,
            "tgt": tgt,
            "category": x.get("pattern", "inversion"),
            "should_rewrite": True,
            "is_inversion": True,
            "source": "synth_v2_1_inversion",
            "src_style": "s2t_normalized",
        })
    print(f"[judge] Gold verified pool: {len(gold)} | final_drops={dict(final_drops)}", flush=True)
    return gold


async def async_main() -> None:
    DATA_V21_DIR.mkdir(parents=True, exist_ok=True)
    validator = G2PValidator()
    rng = random.Random(20261201)

    # Build strict exclusion set (eval_mini + test + base_train + val)
    eval_items = load_jsonl(RESEARCH_DIR / "eval_mini.jsonl")
    test_rows = load_jsonl(DATA_V21_DIR / "test.jsonl")
    val_rows = load_jsonl(DATA_V21_DIR / "val.jsonl")
    base_train_rows = load_jsonl(DATA_V21_DIR / "base_train.jsonl")

    forbidden: set[str] = set()
    eval_subs: list[str] = []
    for it in eval_items:
        forbidden.add(norm_key(it["input"]))
        forbidden.add(norm_key(safe_s2t(it["input"])))
        forbidden.add(norm_key(it["reference"]))
        for v in it.get("acceptable_variants", []):
            forbidden.add(norm_key(v))
        if len(norm_key(it["input"])) >= 6:
            eval_subs.append(norm_key(safe_s2t(it["input"])))
    for r in test_rows + val_rows + base_train_rows:
        forbidden.add(norm_key(r["src"]))
        forbidden.add(norm_key(r["tgt"]))
        if "orig_src" in r:
            forbidden.add(norm_key(r["orig_src"]))

    synth_caller = FailoverCaller(SYNTH_MODELS, max_concurrency=10)
    judge_caller = FailoverCaller(JUDGE_MODELS, max_concurrency=8)

    raw_path = DATA_V21_DIR / "_raw_inversions_v2_1.jsonl"
    judged_path = DATA_V21_DIR / "_judged_inversions_v2_1.jsonl"

    target_raw = 6000
    gold: list[dict[str, Any]] = []
    for round_idx in range(3):
        raw_rows = await synthesize_raw_batches(target_raw, raw_path, synth_caller, rng)
        gold = await judge_and_filter(raw_rows, judged_path, judge_caller, validator, forbidden, eval_subs)
        if len(gold) >= 5000:
            break
        deficit = 5000 - len(gold)
        print(f"[round {round_idx+1}] Need {deficit} more gold inversions; synthesizing top-up...", flush=True)
        target_raw = len(raw_rows) + max(400, int(deficit * 1.4))

    rng.shuffle(gold)
    selected = gold[:5000]
    for i, r in enumerate(selected):
        r["id"] = f"v21_inv_{i:05d}"

    out_path = DATA_V21_DIR / "polished_inversions_5k.jsonl"
    save_jsonl(out_path, selected)
    pat_counts = Counter(r["category"] for r in selected)
    print(f"\n=== Saved {len(selected)} gold inversions to {out_path} ===", flush=True)
    print("Pattern breakdown:", dict(pat_counts), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
