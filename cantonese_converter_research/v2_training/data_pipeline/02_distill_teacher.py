#!/usr/bin/env python3
"""Stage 1.2: Resumable, concurrent Teacher distillation using DashScope INTL (qwen3.7-plus).

Generates raw synthetic records across 3 tracks:
1. Back-translation (seeds from Common Voice zh-HK, HKCanCor, Tatoeba yue -> Mainland Simplified & TW/HK Written)
2. Scenario forward synthesis (dining 37.5%, transport 25%, shopping 18.75%, daily 18.75%; includes 15-20% complex inversion long sentences)
3. Negative identity mapping (HK dishes/MTR/landmarks + already-colloquial HK Cantonese)

All progress is checkpointed by deterministic `batch_id` in JSONL files under v2_training/data/raw/
so any interruption resumes cleanly without duplicating completed batches.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

V2_DIR = Path(__file__).resolve().parents[1]
SEEDS_DIR = V2_DIR / "data" / "seeds"
RAW_DIR = V2_DIR / "data" / "raw"

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
TEACHER_MODELS = [
    "qwen3.6-plus",
    "qwen3.8-flash",
    "qwen3.5-plus",
    "deepseek-v4.1-flash",
    "glm-5.3",
    "qwen4-max",
]


class TeacherPool:
    """Thread-safe / async-safe multi-model failover pool for DashScope INTL."""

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
                raise RuntimeError("ALL Teacher models in failover pool exhausted free quota!")
            return self.models[self.active_idx]

    async def mark_exhausted(self, model_name: str, reason: str) -> str:
        async with self._lock:
            if model_name not in self.exhausted:
                self.exhausted.add(model_name)
                print(f"\n[FAILOVER] Model {model_name} exhausted/blocked ({reason[:120]}). Switching...", flush=True)
            while self.active_idx < len(self.models) and self.models[self.active_idx] in self.exhausted:
                self.active_idx += 1
            if self.active_idx >= len(self.models):
                raise RuntimeError("ALL Teacher models in failover pool exhausted free quota!")
            nxt = self.models[self.active_idx]
            print(f"[FAILOVER] Now using Teacher model: {nxt}", flush=True)
            return nxt

    async def mark_no_thinking_unsupported(self, model_name: str) -> None:
        async with self._lock:
            self.no_thinking_unsupported.add(model_name)

# Fine-grained sub-topics to maximize diversity across 19k scenario samples
DINING_TOPICS = [
    "茶餐廳早餐常餐特餐沙爹牛麵餐蛋麵轉公仔麵",
    "港式飲品點餐凍檸茶走甜少冰茶走走奶鴛鴦鹹檸七",
    "燒味飯店點餐叉燒燒鵝雙拼飯切雞飯加底多蔥油走汁",
    "點心茶樓飲茶蝦餃燒賣腸粉加茶位加滾水換茶壺",
    "辣度蔥蒜香菜忌口要求唔要辣走青走芫荽走蔥少油少鹽",
    "打包外賣堂食拎走餐具膠袋加膠盒唔使餐具",
    "催單漏單換碟投訴太鹹太凍錯單補送",
    "買單埋單分開計AA制收唔收現金八達通加一服務費",
    "大排檔海鮮小炒問價清蒸時菜例湯煲仔飯",
    "甜品糖水麵包店西多士菠蘿油蛋撻新鮮出爐楊枝甘露",
    "麵檔車仔麵揀餸魚蛋牛腩河粉加腩汁加底",
    "火鍋打邊爐加湯底混醬加料熟未限時",
]

TRANSPORT_TOPICS = [
    "港鐵問路轉線邊個出口近月台方向尾班車",
    "紅色小巴綠色小巴嗌有落前面路口停唔停過海",
    "巴士站問邊架車去到目的地要搭幾多個站幾耐一班",
    "的士上車落車講地址行紅隧定西隧過海打開車尾箱找錢",
    "機場交通機場快綫城巴A線去香港國際機場預留時間",
    "八達通買卡增值退卡餘額不足拍卡過閘",
    "天星小輪渡輪碼頭去中環尖沙咀長洲南丫島船期",
    "行人過路問距離近唔近行過去要幾耐行天橋定隧道",
    "高鐵西九龍站過關羅湖落馬洲口岸過關交通",
    "塞車改道問前面係咪大塞車喺呢度落車行過去",
]

SHOPPING_TOPICS = [
    "服裝鞋履試身室試着換細一碼大一碼仲有冇新貨",
    "揀顏色揀款式有冇其他色全新未拆封陳列品",
    "問價錢問折扣講價平啲得唔得買兩個有冇折特價",
    "付款方式碌卡信用卡八達通支付寶微信PayMe現金",
    "膠袋徵費唔使膠袋自備環保袋分開袋禮物包裝",
    "退貨換貨保養期件嘢爛咗唔啱著有單據退錢",
    "藥房超市買嘢搵貨喺邊條走廊保質期買一送一",
    "店舖營業時間幾點開門幾點收工閂門仲接唔接客",
]

DAILY_TOPICS = [
    "問廁所洗手間喺邊度要唔要鎖匙密碼",
    "語言溝通唔好意思我聽唔明廣東話請講慢啲寫低",
    "道歉感謝借過借借唔好意思真係唔該晒幫手",
    "問時間天氣幾點鐘好熱落大雨帶遮好曬好凍",
    "酒店入住退房寄存行李Wi-Fi密碼換房加毛巾",
    "搵人等朋友我搵緊朋友等陣先即刻過嚟遲到",
    "問路求助迷路唔見咗嘢電話冇電借充電插頭",
    "日常感覺情緒好攰好眼瞓肚餓口渴唔好嬲隨便傾下偈",
    "拍照打卡影相唔該可唔可以幫我哋影張相企邊度好",
    "排隊輪候拎籌號叫號等幾耐係咪呢度排隊",
]

COMPLEX_INVERSION_PATTERNS = [
    "帶「先」後置語序（例：你行先、我飲啖水先、等陣先、食完飯先去）",
    "帶「畀 + 物品 + 對象」雙賓語（例：唔該畀杯凍水我、畀多雙筷子我哋）",
    "帶「比較句 Y過X」（例：呢件衫貴過嗰件好多、搭地鐵快過搭巴士）",
    "帶「動作 + 多/少 + 啲」後置補語（例：幫我落少啲糖、行快啲、講慢啲唔該）",
    "帶「多條從句或條件轉折」長句（15-25字，含如果/雖然/不過/順便/再）",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_done_batch_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                bid = obj.get("batch_id")
                if bid:
                    done.add(bid)
            except json.JSONDecodeError:
                continue
    return done


def extract_json_payload(text: str) -> Any:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    # Find outermost [ ... ] or { ... }
    first_arr = s.find("[")
    first_obj = s.find("{")
    if first_arr == -1 and first_obj == -1:
        raise ValueError(f"No JSON found in output: {s[:200]}")
    if first_arr != -1 and (first_obj == -1 or first_arr < first_obj):
        end = s.rfind("]")
        return json.loads(s[first_arr : end + 1])
    end = s.rfind("}")
    parsed = json.loads(s[first_obj : end + 1])
    if isinstance(parsed, dict):
        for key in ("items", "data", "pairs", "results", "examples"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
    return parsed


async def call_teacher(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    pool: TeacherPool,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2400,
    temperature: float = 0.7,
) -> tuple[Any, dict[str, int], str]:
    last_err: Exception | None = None
    transient_attempts = 0
    while transient_attempts < 6:
        model_name = await pool.current_model()
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if model_name not in pool.no_thinking_unsupported:
            kwargs["extra_body"] = {"enable_thinking": False}

        async with sem:
            try:
                resp = await client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                data = extract_json_payload(content)
                usage = {
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
                }
                return data, usage, model_name
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                status_code = getattr(exc, "status_code", None)
                if status_code == 403 or "free quota has been exhausted" in err_str.lower() or "AllocationQuota" in err_str:
                    await pool.mark_exhausted(model_name, err_str)
                    continue  # Immediate failover without counting transient retries
                if (status_code == 400 or "400" in err_str) and "enable_thinking" in err_str:
                    await pool.mark_no_thinking_unsupported(model_name)
                    continue
                transient_attempts += 1
                wait_s = min(30.0, (2 ** transient_attempts) * 1.0 + random.random())
                await asyncio.sleep(wait_s)
    raise RuntimeError(f"Teacher API failed after retries: {last_err}")


def build_backtrans_batches(seeds: list[dict[str, Any]], rng: random.Random, max_seeds: int = 14800) -> list[dict[str, Any]]:
    # Filter out incomplete fragments (trailing comma, ellipsis, spoken stutters like 啲-啲)
    clean_seeds = []
    for s in seeds:
        t = s["text"].strip()
        if not t or "…" in t or "..." in t or "-" in t or t.endswith(("，", ",", "、", "：", ":")):
            continue
        clean_seeds.append(s)

    # Stratified sample prioritizing HKCanCor (true spoken), Common Voice zh-HK, Tatoeba yue
    by_src: dict[str, list[dict[str, Any]]] = {"hkcancor": [], "common_voice_zh_hk": [], "tatoeba_yue": []}
    for s in clean_seeds:
        by_src.setdefault(s["source"], []).append(s)
    for lst in by_src.values():
        rng.shuffle(lst)

    # Take up to quota per source, then top up from largest pool if needed
    quotas = {"hkcancor": 5200, "common_voice_zh_hk": 6800, "tatoeba_yue": 2600}
    chosen: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for k, lst in by_src.items():
        q = quotas.get(k, 2000)
        chosen.extend(lst[:q])
        leftovers.extend(lst[q:])
    if len(chosen) < max_seeds and leftovers:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: max_seeds - len(chosen)])
    chosen = chosen[:max_seeds]
    rng.shuffle(chosen)

    batches = []
    bs = 20
    for idx in range(0, len(chosen), bs):
        chunk = chosen[idx : idx + bs]
        style = "simplified" if (idx // bs) % 2 == 0 else "traditional_written"
        batches.append({
            "batch_id": f"bt_{idx // bs:04d}",
            "track": "backtrans",
            "src_style": style,
            "seeds": chunk,
        })
    return batches


def build_scenario_batches(rng: random.Random, scale: float = 1.0) -> list[dict[str, Any]]:
    # Target raw counts (~19,200 total -> ~16,000 clean at ratio 30:20:15:15)
    # 7200 dining (288 batches), 4800 transport (192 batches), 3600 shopping (144 batches), 3600 daily (144 batches)
    specs = [
        ("dining", DINING_TOPICS, round(288 * scale)),
        ("transport", TRANSPORT_TOPICS, round(192 * scale)),
        ("shopping", SHOPPING_TOPICS, round(144 * scale)),
        ("daily", DAILY_TOPICS, round(144 * scale)),
    ]
    batches = []
    for domain, topics, n_batches in specs:
        for b in range(n_batches):
            topic = topics[b % len(topics)]
            style = "simplified" if b % 2 == 0 else "traditional_written"
            inversion_focus = COMPLEX_INVERSION_PATTERNS[b % len(COMPLEX_INVERSION_PATTERNS)] if (b % 4 == 0) else ""
            batches.append({
                "batch_id": f"sc_{domain}_{b:04d}",
                "track": "scenario",
                "domain": domain,
                "topic": topic,
                "src_style": style,
                "inversion_focus": inversion_focus,
                "n_items": 25,
            })
    rng.shuffle(batches)
    return batches


def build_negative_synth_batches(rng: random.Random, scale: float = 1.0) -> list[dict[str, Any]]:
    # Synthesize ~3,200 HK entity variations/combos (dishes, MTR, landmarks, malls, streets)
    # and ~2,500 realistic colloquial travel/dining/shopping HK Cantonese phrases (identity mapping)
    entity_themes = [
        "茶餐廳碟頭飯加配組合（例：叉燒滑蛋飯走汁、焗豬扒飯多汁、乾炒牛河少油）",
        "港式飲品冰室特飲加配（例：凍檸茶少甜走冰、熱鴛鴦走糖、鹹檸七少冰）",
        "港式點心粥品粉麵甜品（例：蟹籽燒賣皇、鮮蝦腸粉、皮蛋瘦肉粥、楊枝甘露）",
        "港鐵站名路線出口轉車站（例：港鐵旺角站E2出口、金鐘站轉港島線、機場快綫香港站）",
        "香港地標商場街道街市（例：銅鑼灣崇光百貨、尖沙咀海港城、旺角女人街、深水埗鴨寮街）",
        "香港隧道碼頭醫院大學屋邨（例：紅磡海底隧道、中環三號碼頭、瑪麗醫院、太古城中心）",
    ]
    colloq_themes = [
        "茶餐廳點餐落單地道粵語短句（例：凍檸茶走甜唔該、唔該埋單、呢個餸仲有冇呀）",
        "搭車問路地道粵語短句（例：司機前面有落、請問旺角站喺邊度、去機場搭邊架車好）",
        "買嘢付款地道粵語短句（例：呢件有冇細一個碼、可唔可以試下、收唔收八達通㗎）",
        "日常求助問候地道粵語短句（例：唔好意思借借、我聽唔明請講慢啲、廁所喺邊度呀）",
        "複雜粵語口語倒裝與助詞短句（例：你行先啦我睇多陣先、畀杯凍水我唔該、呢個平過嗰個好多）",
    ]
    batches = []
    n_ent = round(128 * scale)  # 128 * 25 = 3,200
    n_col = round(100 * scale)  # 100 * 25 = 2,500
    for i in range(n_ent):
        batches.append({
            "batch_id": f"neg_ent_{i:04d}",
            "track": "negative_synth",
            "neg_type": "negative_entity",
            "theme": entity_themes[i % len(entity_themes)],
            "n_items": 25,
        })
    for i in range(n_col):
        batches.append({
            "batch_id": f"neg_col_{i:04d}",
            "track": "negative_synth",
            "neg_type": "negative_already_cantonese",
            "theme": colloq_themes[i % len(colloq_themes)],
            "n_items": 25,
        })
    return batches


BACKTRANS_SYS = """你是香港粵語及普通話雙語語言專家。任務：將給定的香港粵語／港式句子（seed）轉化為高質量「書面語/普通話 (src) → 地道香港粵語口語 (tgt)」平行句對。
規則：
1. tgt 必須是地道、自然、日常香港粵語口語，使用香港繁體正字（例如：嘅、咗、喺、唔、冇、畀、嚟、啲、佢、乜嘢/咩、邊度、點樣、睇、搵、拎、瞓、啱、㗎、喎、啦），嚴禁任何簡體字，嚴禁混雜書面語「的、了、在、沒有、什麼、怎麼」。
   - 若原句 seed 本身已為地道香港粵語口語，請保留原意並僅修正為標準香港繁體正字。
   - 若原句 seed 偏書面語或新聞體，請改寫成自然的香港粵語口語。
2. src 必須是與 tgt 語義完全等價的自然標準書面語／普通話。
   - 當指定 style="simplified" 時，src 必須使用【大陸簡體中文】與內地常用表達（例如：这个、什么、打包、多少钱、请问、没、吗）。
   - 當指定 style="traditional_written" 時，src 必須使用【港台繁體標準書面語】（例如：這個、什麼、打包、多少錢、請問、沒有、嗎）。
3. 若某條 seed 只是無意義碎片、純英文、或無法組成完整短句，設 "skip": true。
4. 只輸出合法 JSON Array，每個元素包含 {"idx": int, "src": str, "tgt": str, "skip": bool}。不要任何多餘說明。"""

SCENARIO_SYS = """你是專精香港旅遊與日常生活的粵語母語數據工程師。任務：生成高質量、自然地道且多樣化的「書面語/普通話 (src) → 地道香港粵語口語 (tgt)」平行語料。
規則：
1. 每條長度控制在 5–25 個中文字之間（涵蓋短問句、中等句及 15–25 字複雜多子句或倒裝長句）。
2. tgt 必須是香港人真正會講嘅自然口語，使用標準香港繁體正字：
   - 必須用香港正字：`嘅、咗、喺、唔、冇、畀、嚟、啲、佢、乜嘢/咩、邊度、點樣/點、睇、搵、拎走、埋單、凍飲、少甜、走冰、有落、八達通、碌卡` 等。
   - 語法自然通順，避免生硬重複量詞（如「啲啲」、「級梯」應為「樓梯／梯級」、「密少啲」應為「密啲」）。
   - **絕對禁止**任何簡體字（如「将」必須寫「將」）或書面語代詞/助詞殘留（不可出現 的、了、在、不、沒有、什麼、我們、這個）。
   - 不可只生成孤立菜名或純地名（例：「乾炒牛河」或「尖沙咀」），必須是完整對話或請求句。
3. src 必須與 tgt 語義完全一致，禁止擅自增減資訊：
   - 若指定 style="simplified"，src 必須為【大陸簡體中文】（例如：我想要一杯冰柠檬茶，少放点糖）。
   - 若指定 style="traditional_written"，src 必須為【港台繁體書面語】（例如：我想要一杯冰檸檬茶，少放一點糖）。
4. 保持高度句式多樣性，避免重複開頭（不要每句都「請問」開頭，交替使用陳述句、祈使句、疑問句、感嘆句、條件句）。
5. 只輸出合法 JSON Array，格式：[{"src": "...", "tgt": "...", "is_inversion": true/false}, ...]。不要任何說明。"""

NEG_SYNTH_SYS = """你是香港地道用語與餐飲交通專有名詞數據專家。任務：生成用於「負樣本保護（Identity Mapping：輸入＝輸出）」的標準香港繁體資料。
規則：
1. 嚴格使用香港繁體正字，絕對不可包含任何簡體字。
2. 所有條目都必須「本身就唔應該被改寫」：
   - 若類別為 negative_entity：生成真實香港茶餐廳確實存在嘅菜名/飲品配搭（例：凍檸茶少甜、乾炒牛河加底、叉燒滑蛋飯走汁）、港鐵站名出口（例：港鐵尖沙咀站A1出口）、香港商場地標街道（例：銅鑼灣時代廣場）。純專名短語（2–12字），不加動詞句子，切勿生造不存在的組合詞。
   - 若類別為 negative_already_cantonese：生成地道、自然、日常的香港粵語口語短句（5–22字），必須包含典型粵語用字（如 嘅、咗、喺、唔、冇、畀、嚟、啲、邊度、點樣、幾多、有落、埋單、試下），語氣自然，完全不需再改寫。
3. 禁止重複模板，力求貼近香港真實生活與旅遊情境。
4. 只輸出合法 JSON Array of strings：["條目1", "條目2", ...]。不要任何說明。"""


async def process_batch(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    pool: TeacherPool,
    batch: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    track = batch["track"]
    if track == "backtrans":
        seeds = batch["seeds"]
        style = batch["src_style"]
        style_desc = "大陸簡體中文" if style == "simplified" else "港台繁體書面語"
        lines = [f"{i}. {s['text']}" for i, s in enumerate(seeds)]
        u_prompt = (
            f"目標 src 風格：{style_desc}（style={style}）。\n"
            f"請為以下 {len(seeds)} 條香港句子生成平行句對：\n" + "\n".join(lines)
        )
        data, usage, model_used = await call_teacher(client, sem, pool, BACKTRANS_SYS, u_prompt, max_tokens=2400, temperature=0.45)
        out_rows = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict) or item.get("skip"):
                    continue
                idx = item.get("idx")
                src = str(item.get("src", "")).strip()
                tgt = str(item.get("tgt", "")).strip()
                if not src or not tgt:
                    continue
                seed_meta = seeds[idx] if isinstance(idx, int) and 0 <= idx < len(seeds) else seeds[0]
                out_rows.append({
                    "batch_id": batch["batch_id"],
                    "track": "backtrans",
                    "category": f"backtrans_{seed_meta['source']}",
                    "seed_source": seed_meta["source"],
                    "license": seed_meta["license"],
                    "teacher_model": model_used,
                    "src_style": style,
                    "should_rewrite": True,
                    "is_inversion": False,
                    "src": src,
                    "tgt": tgt,
                })
        return out_rows, usage

    elif track == "scenario":
        style = batch["src_style"]
        style_desc = "大陸簡體中文" if style == "simplified" else "港台繁體標準書面語"
        inv_line = (
            f"\n特別語法要求：本批至少 12 條必須包含【{batch['inversion_focus']}】，長度 15–25 字，並標記 \"is_inversion\": true。"
            if batch["inversion_focus"]
            else "\n請混合短句(5-10字)、中句(10-16字)與多子句長句(16-25字)，若有粵語特殊語序倒裝請標記 \"is_inversion\": true。"
        )
        u_prompt = (
            f"場景領域：{batch['domain']}｜細分主題：{batch['topic']}\n"
            f"目標 src 風格：{style_desc}（style={style}）\n"
            f"生成數量：{batch['n_items']} 條互不重複的真實對話句對。{inv_line}"
        )
        data, usage, model_used = await call_teacher(client, sem, pool, SCENARIO_SYS, u_prompt, max_tokens=2800, temperature=0.7)
        out_rows = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                src = str(item.get("src", "")).strip()
                tgt = str(item.get("tgt", "")).strip()
                if not src or not tgt:
                    continue
                out_rows.append({
                    "batch_id": batch["batch_id"],
                    "track": "scenario",
                    "category": batch["domain"],
                    "topic": batch["topic"],
                    "license": f"synthetic-{model_used}",
                    "teacher_model": model_used,
                    "src_style": style,
                    "should_rewrite": True,
                    "is_inversion": bool(item.get("is_inversion", False)),
                    "src": src,
                    "tgt": tgt,
                })
        return out_rows, usage

    else:  # negative_synth
        u_prompt = (
            f"類別：{batch['neg_type']}\n"
            f"主題：{batch['theme']}\n"
            f"生成 {batch['n_items']} 條互不重複的高質量香港繁體樣本。"
        )
        data, usage, model_used = await call_teacher(client, sem, pool, NEG_SYNTH_SYS, u_prompt, max_tokens=1600, temperature=0.7)
        out_rows = []
        if isinstance(data, list):
            for s in data:
                txt = str(s).strip()
                if not txt:
                    continue
                out_rows.append({
                    "batch_id": batch["batch_id"],
                    "track": "negative",
                    "category": batch["neg_type"],
                    "license": f"synthetic-{model_used}",
                    "teacher_model": model_used,
                    "src_style": "hk_traditional",
                    "should_rewrite": False,
                    "is_inversion": False,
                    "src": txt,
                    "tgt": txt,
                })
        return out_rows, usage


async def run_track(
    client: AsyncOpenAI,
    pool: TeacherPool,
    batches: list[dict[str, Any]],
    out_path: Path,
    concurrency: int,
    label: str,
) -> dict[str, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_batch_ids(out_path)
    pending = [b for b in batches if b["batch_id"] not in done_ids]
    print(f"[{label}] total_batches={len(batches)}, already_done={len(done_ids)}, pending={len(pending)}")
    if not pending:
        return {"rows_written": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"rows_written": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0, "done_batches": 0}
    t0 = time.perf_counter()

    async def worker(b: dict[str, Any]) -> None:
        try:
            rows, usage = await process_batch(client, sem, pool, b)
            async with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                stats["rows_written"] += len(rows)
                stats["prompt_tokens"] += usage["prompt_tokens"]
                stats["completion_tokens"] += usage["completion_tokens"]
                stats["done_batches"] += 1
                if stats["done_batches"] % 25 == 0 or stats["done_batches"] == len(pending):
                    elapsed = time.perf_counter() - t0
                    rate = stats["done_batches"] / max(0.01, elapsed)
                    eta = (len(pending) - stats["done_batches"]) / max(0.01, rate)
                    print(
                        f"  [{label}] {stats['done_batches']}/{len(pending)} batches "
                        f"| rows={stats['rows_written']} | {rate:.2f} batch/s | ETA {eta/60:.1f}m",
                        flush=True,
                    )
        except Exception as exc:
            async with lock:
                stats["errors"] += 1
                print(f"  [ERROR] {label} batch={b['batch_id']}: {exc}", flush=True)

    await asyncio.gather(*(worker(b) for b in pending))
    return stats


async def async_main(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ALICLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ALICLOUD_API_KEY environment variable is missing!")

    client = AsyncOpenAI(base_url=DASHSCOPE_BASE_URL, api_key=api_key, timeout=120.0)
    pool = TeacherPool(TEACHER_MODELS)
    rng = random.Random(42)

    seeds = load_jsonl(SEEDS_DIR / "backtrans_seeds.jsonl")
    if not seeds:
        raise RuntimeError(f"Missing seeds at {SEEDS_DIR / 'backtrans_seeds.jsonl'}. Run 01_fetch_compliant_seeds.py first.")

    bt_batches = build_backtrans_batches(seeds, rng, max_seeds=14800)
    sc_batches = build_scenario_batches(rng, scale=1.0)
    neg_batches = build_negative_synth_batches(rng, scale=1.0)

    if args.smoke_test:
        print("=== SMOKE TEST MODE (1 batch per track) ===")
        bt_test = bt_batches[:1]
        sc_test = sc_batches[:1]
        neg_test = neg_batches[:1]
        smoke_dir = RAW_DIR / "smoke"
        for p in smoke_dir.glob("*.jsonl"):
            p.unlink()
        s1 = await run_track(client, pool, bt_test, smoke_dir / "backtrans.jsonl", 3, "smoke_bt")
        s2 = await run_track(client, pool, sc_test, smoke_dir / "scenarios.jsonl", 3, "smoke_sc")
        s3 = await run_track(client, pool, neg_test, smoke_dir / "negatives.jsonl", 3, "smoke_neg")
        print("Smoke stats:", s1, s2, s3)
        for fname in ("backtrans.jsonl", "scenarios.jsonl", "negatives.jsonl"):
            rows = load_jsonl(smoke_dir / fname)
            print(f"\n--- {fname} ({len(rows)} rows) ---")
            for r in rows[:4]:
                print(f"  [{r['category']}|{r['src_style']}] {r['src']}  ==>  {r['tgt']}")
        return

    print(f"=== FULL DISTILLATION RUN (models={TEACHER_MODELS}, concurrency={args.concurrency}) ===")
    print(f"Planned batches: backtrans={len(bt_batches)}, scenario={len(sc_batches)}, negative_synth={len(neg_batches)}")

    s1 = await run_track(client, pool, bt_batches, RAW_DIR / "backtrans.jsonl", args.concurrency, "backtrans")
    s2 = await run_track(client, pool, sc_batches, RAW_DIR / "scenarios.jsonl", args.concurrency, "scenarios")
    s3 = await run_track(client, pool, neg_batches, RAW_DIR / "negatives.jsonl", args.concurrency, "negatives_synth")

    summary = {"backtrans": s1, "scenarios": s2, "negatives_synth": s3, "exhausted_models": sorted(pool.exhausted)}
    (RAW_DIR / "distill_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DISTILLATION COMPLETE ===")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 batch per track to verify Teacher quality & format")
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
