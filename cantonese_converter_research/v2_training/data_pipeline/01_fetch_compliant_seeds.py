#!/usr/bin/env python3
"""Stage 1.1: Fetch strictly commercially compliant seed corpora & HK entity lists.

Allowed sources ONLY (strictly NO CC BY-NC, NO OpenSubtitles):
1. Mozilla Common Voice zh-HK (CC0-1.0) via fsicoli/common_voice_22_0 transcript TSVs
2. HKCanCor (CC BY 4.0) via AlienKevin/hkcancor parquet splits
3. Tatoeba (CC BY 2.0 FR) yue_sentences.tsv.bz2, cmn_sentences.tsv.bz2, links.tar.bz2
4. Project assets/data/phrase_overrides.json + curated Traditional HK entities/menus/MTR

Outputs under v2_training/data/seeds/:
- backtrans_seeds.jsonl      (clean 5-25 char HK Cantonese sentences from CV-zhHK, HKCanCor, Tatoeba yue)
- tatoeba_pairs.jsonl        (direct linked cmn->yue pairs if clean & compliant)
- hk_entities.jsonl          (Traditional HK dishes, drinks, MTR, districts, landmarks, combos)
- already_cantonese_pool.jsonl (verified colloquial HK Cantonese sentences for negative identity pool)
- seeds_manifest.json        (counts, provenance, licenses, overlap stats)
"""

from __future__ import annotations

import bz2
import csv
import io
import json
import os
import re
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

V2_DIR = Path(__file__).resolve().parents[1]
RESEARCH_DIR = V2_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
sys.path.insert(0, str(V2_DIR))

from g2p_validator import (
    G2PValidator,
    canonicalize_hk_orthography,
    detect_simplified_chars,
    is_cjk_ideograph,
)

SEEDS_DIR = V2_DIR / "data" / "seeds"
DOWNLOADS_DIR = V2_DIR / "data" / "downloads"
EVAL_MINI_PATH = RESEARCH_DIR / "eval_mini.jsonl"
PHRASE_OVERRIDES_PATH = REPO_ROOT / "assets" / "data" / "phrase_overrides.json"

PUNCT_STRIP_CHARS = " \t\r\n\"'“”‘’「」『』.,!?;:，。！？；：、·"

# High-signal HK colloquial markers (for selecting authentic colloquial Cantonese utterances)
CANTONESE_MARKERS = set("嘅咗喺唔冇畀嚟啲佢睇邊點乜咁仲緊㗎喎咩啱攞搵拎瞓唞嬲氹啩囉喇嘞噃啫咋係咪")
# Characters strongly indicating written Mandarin rather than colloquial HK Cantonese
WRITTEN_ONLY_MARKERS = set("這那哪誰麼什嗎吧會說讀買賣幫熱湯飯嗎")

# Curated Traditional HK entities (MTR stations, lines, landmarks, districts, dishes, dim sum, drinks)
CURATED_HK_DISHES = [
    "乾炒牛河", "濕炒牛河", "星洲炒米", "揚州炒飯", "福建炒飯", "西炒飯", "生炒牛肉飯",
    "叉燒飯", "燒鵝飯", "油雞飯", "燒肉飯", "叉燒燒鵝雙拼飯", "切雞叉燒飯", "四寶飯",
    "海南雞飯", "沙薑雞飯", "蔥油雞扒飯", "豬扒飯", "焗豬扒飯", "粟米斑腩飯", "滑蛋蝦仁飯",
    "滑蛋牛肉飯", "芙蓉蛋飯", "鹹魚雞粒炒飯", "梅菜扣肉飯", "蒸肉餅飯", "北菇蒸雞飯",
    "鳳爪排骨飯", "臘味煲仔飯", "窩蛋牛肉煲仔飯", "白鱔煲仔飯", "排骨煲仔飯", "滑雞煲仔飯",
    "黯然銷魂飯", "常餐", "特餐", "沙爹牛肉麵", "五香肉丁公仔麵", "餐蛋麵", "火腿通粉",
    "鮮蝦雲吞麵", "淨雲吞", "牛腩麵", "牛腩河", "牛筋腩撈麵", "柱侯牛腩麵", "魚蛋粉",
    "魚蛋河", "魚片頭河", "炸醬麵", "蝦子撈麵", "雙丸河粉", "豬潤麵", "水餃麵",
    "菠蘿油", "菠蘿包", "雞尾包", "餐包", "奶醬多", "占醬多", "西多士", "花生醬西多士",
    "公司三文治", "蛋治", "腿蛋治", "餐肉蛋治", "鮮牛油多士", "奶油豬仔包", "豬扒包",
    "蛋撻", "酥皮蛋撻", "曲奇皮蛋撻", "老婆餅", "皮蛋酥", "雞批", "叉燒酥", "椰撻",
    "蝦餃", "蝦餃皇", "蟹籽燒賣", "燒賣皇", "叉燒包", "奶黃包", "流沙包", "蓮蓉包",
    "馬拉糕", "腸粉", "鮮蝦腸粉", "叉燒腸粉", "牛肉腸粉", "炸兩", "布拉腸粉",
    "豉汁蒸鳳爪", "豉汁蒸排骨", "山竹牛肉球", "鮮竹卷", "煎釀三寶", "蘿蔔糕", "芋頭糕",
    "馬蹄糕", "糯米雞", "珍珠雞", "春卷", "腐皮卷", "鹹水角", "蛋散", "皮蛋瘦肉粥",
    "艇仔粥", "及第粥", "生滾魚片粥", "碎牛粥", "柴魚花生粥", "豬紅粥", "白粥", "油炸鬼",
    "凍檸茶", "熱檸茶", "凍奶茶", "熱奶茶", "絲襪奶茶", "港式奶茶", "鴛鴦", "凍鴛鴦",
    "熱鴛鴦", "凍檸水", "熱檸水", "凍檸樂", "熱檸樂加薑", "鹹檸七", "咸檸七", "凍好立克",
    "熱好立克", "凍阿華田", "熱阿華田", "凍華田", "滾水蛋", "茶走", "啡走", "齋啡",
    "紅豆冰", "菠蘿冰", "雜果冰", "杏仁霜", "燉奶", "雙皮奶", "薑汁撞奶", "楊枝甘露",
    "芒果西米露", "芝麻糊", "合桃糊", "杏仁糊", "紅豆沙", "綠豆沙", "番薯糖水", "腐竹雞蛋糖水",
    "豆腐花", "龜苓膏", "雞蛋仔", "格仔餅", "咖喱魚蛋", "碗仔翅", "生菜魚肉", "車仔麵",
    "盆菜", "避風塘炒蟹", "豉椒炒蜆", "椒鹽鮮魷", "咕嚕肉", "生炒骨", "西蘭花炒帶子",
    "清蒸石斑", "白灼蝦", "蒜蓉粉絲蒸扇貝", "椒鹽豆腐", "啫啫雞煲", "羊腩煲", "打邊爐",
    "清湯腩", "崩沙腩", "瑞士雞翼", "鹵水拼盤", "乳鴿", "片皮鴨", "燒乳豬", "白切雞",
]

CURATED_HK_DISH_MODIFIERS = [
    "凍檸茶少甜", "凍檸茶走甜", "凍檸茶少冰", "凍檸茶走冰", "凍奶茶少甜", "凍奶茶走冰",
    "熱奶茶走糖", "凍鴛鴦少甜", "凍鴛鴦走冰", "絲襪奶茶少甜", "乾炒牛河加底", "乾炒牛河少油",
    "叉燒飯加蛋", "叉燒飯走汁", "燒鵝飯加底", "海南雞飯多蔥油", "雲吞麵加菜", "牛腩河走青",
    "沙爹牛肉麵轉公仔麵", "常餐轉凍檸茶", "菠蘿油加凍奶茶", "西多士走糖漿", "車仔麵加豬紅蘿蔔",
]

CURATED_HK_PLACES = [
    # Major districts & hubs
    "香港", "九龍", "新界", "港島", "香港島", "大嶼山", "離島", "維多利亞港", "維港",
    "中環", "上環", "西環", "堅尼地城", "金鐘", "灣仔", "銅鑼灣", "天后", "炮台山", "北角",
    "鰂魚涌", "太古", "西灣河", "筲箕灣", "杏花邨", "柴灣", "小西灣", "香港仔", "鴨脷洲",
    "黃竹坑", "海洋公園", "淺水灣", "赤柱", "山頂", "太平山頂", "蘭桂坊", "蘇豪區",
    "尖沙咀", "尖東", "佐敦", "油麻地", "旺角", "旺角東", "太子", "大角咀", "奧運",
    "深水埗", "長沙灣", "荔枝角", "美孚", "石硤尾", "九龍塘", "樂富", "黃大仙", "鑽石山",
    "彩虹", "九龍灣", "牛頭角", "觀塘", "藍田", "油塘", "紅磡", "何文田", "土瓜灣",
    "宋皇臺", "啟德", "九龍城", "慈雲山", "西九龍", "高鐵西九龍站", "柯士甸",
    "荃灣", "荃灣西", "大窩口", "葵興", "葵芳", "荔景", "青衣", "欣澳", "東涌", "機場",
    "香港國際機場", "博覽館", "沙田", "大圍", "車公廟", "沙田圍", "第一城", "石門",
    "馬鞍山", "烏溪沙", "火炭", "馬場", "大學", "大埔墟", "太和", "粉嶺", "上水",
    "羅湖", "落馬洲", "元朗", "朗屏", "天水圍", "兆康", "屯門", "錦上路", "將軍澳",
    "坑口", "寶琳", "調景嶺", "康城", "西貢", "清水灣", "南丫島", "長洲", "坪洲", "梅窩",
    "大澳", "愉景灣", "昂坪", "迪士尼", "香港迪士尼樂園",
    # MTR prefixes & lines
    "港鐵", "港鐵中環站", "港鐵金鐘站", "港鐵灣仔站", "港鐵銅鑼灣站", "港鐵尖沙咀站",
    "港鐵旺角站", "港鐵太子站", "港鐵深水埗站", "港鐵九龍塘站", "港鐵觀塘站", "港鐵紅磡站",
    "港鐵沙田站", "港鐵大圍站", "港鐵元朗站", "港鐵屯門站", "港鐵羅湖站", "港鐵落馬洲站",
    "港鐵機場站", "港鐵青衣站", "港鐵東涌站", "港鐵香港站", "港鐵九龍站", "港鐵柯士甸站",
    "港鐵會展站", "港鐵啟德站", "港鐵將軍澳站", "港鐵鰂魚涌站", "港鐵北角站",
    "荃灣線", "觀塘線", "港島線", "南港島線", "將軍澳線", "東涌線", "迪士尼線",
    "機場快線", "機場快綫", "東鐵線", "屯馬線", "輕鐵",
    # Malls, landmarks, tunnels, ferries, transport cards
    "八達通", "天星小輪", "天星碼頭", "中環碼頭", "尖沙咀碼頭", "山頂纜車", "昂坪纜車",
    "紅磡海底隧道", "紅隧", "東區海底隧道", "東隧", "西區海底隧道", "西隧", "青馬大橋",
    "時代廣場", "銅鑼灣時代廣場", "海港城", "尖沙咀海港城", "朗豪坊", "旺角朗豪坊",
    "太古廣場", "置地廣場", "國際金融中心", "圓方", "又一城", "新城市廣場", "沙田新城市廣場",
    "東薈城", "青衣城", "德福廣場", "希慎廣場", "崇光百貨", "太古城中心", "皇室堡",
    "香港會議展覽中心", "金紫荊廣場", "星光大道", "香港藝術館", "香港故宮文化博物館",
    "西九文化區", "大館", "女人街", "廟街", "波鞋街", "金魚街", "花墟", "男人街",
    "重慶大廈", "半島酒店", "香港大學", "中文大學", "科技大學", "理工大學",
    "瑪麗醫院", "伊利沙伯醫院", "威爾斯親王醫院", "香港電車", "叮叮車", "城巴", "九巴",
]

# General non-entity words in phrase_overrides.json that should NOT go into negative_entity
GENERIC_OVERRIDE_SKIP = {
    "聽完", "請你", "請問", "行街", "銀行", "音樂", "快樂", "重複", "重要",
    "成長", "長短", "便宜", "方便", "學校", "校對", "唔該", "多謝", "乾坤",
    "走冰", "少冰", "少甜", "走甜", "走青",
}


def norm_key(s: str) -> str:
    return s.strip().strip(PUNCT_STRIP_CHARS)


def count_cjk(s: str) -> int:
    return sum(1 for ch in s if is_cjk_ideograph(ch))


def clean_text_basic(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    # Remove spaces strictly between CJK characters
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf])\s+(?=[\u4e00-\u9fff\u3400-\u4dbf])", "", s)
    return s.strip()


def load_eval_mini_inputs() -> set[str]:
    if not EVAL_MINI_PATH.exists():
        return set()
    blocked: set[str] = set()
    for line in EVAL_MINI_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        blocked.add(norm_key(obj["input"]))
        blocked.add(norm_key(obj["reference"]))
        for v in obj.get("acceptable_variants", []):
            blocked.add(norm_key(v))
    return blocked


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return dest


def fetch_common_voice_zh_hk() -> list[dict[str, Any]]:
    """Fetches Common Voice zh-HK text transcripts (CC0-1.0) from fsicoli/common_voice_22_0."""
    repo_id = "fsicoli/common_voice_22_0"
    files = [
        "transcript/zh-HK/validated.tsv",
        "transcript/zh-HK/validated_sentences.tsv",
        "transcript/zh-HK/train.tsv",
        "transcript/zh-HK/dev.tsv",
        "transcript/zh-HK/test.tsv",
        "transcript/zh-HK/other.tsv",
    ]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel in files:
        try:
            local = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset")
        except Exception as exc:
            print(f"[warn] CV skip {rel}: {exc}")
            continue
        with open(local, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                sent = r.get("sentence") or r.get("text") or ""
                sent = clean_text_basic(sent)
                if not sent:
                    continue
                k = norm_key(sent)
                if k in seen:
                    continue
                seen.add(k)
                rows.append({"text": sent, "source": "common_voice_zh_hk", "license": "CC0-1.0", "file": rel})
    print(f"[CV zh-HK] extracted {len(rows)} unique sentences")
    return rows


def reconstruct_hkcancor_utterance(row: dict[str, Any]) -> str:
    # Inspect common HKCanCor schemas: might have 'tokens' (list of str or list of list) or 'sentence'/'text'
    for col in ("sentence", "text", "utterance", "cantonese", "yue"):
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            return clean_text_basic(val)
    tokens = row.get("tokens") or row.get("words") or row.get("segmentation")
    if isinstance(tokens, list) and tokens:
        parts: list[str] = []
        for t in tokens:
            if isinstance(t, str):
                parts.append(t)
            elif isinstance(t, dict):
                w = t.get("word") or t.get("token") or t.get("text") or ""
                if w:
                    parts.append(str(w))
            elif isinstance(t, (list, tuple)) and t:
                parts.append(str(t[0]))
        # Join carefully: keep space only between ASCII words
        out = ""
        for p in parts:
            if not p:
                continue
            if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
                out += " " + p
            else:
                out += p
        return clean_text_basic(out)
    # Fallback: check conversation turns list
    turns = row.get("turns") or row.get("conversation")
    if isinstance(turns, list):
        return ""
    return ""


def fetch_hkcancor() -> list[dict[str, Any]]:
    """Fetches HKCanCor (CC BY 4.0) from AlienKevin/hkcancor."""
    repo_id = "AlienKevin/hkcancor"
    splits = [
        "data/train-00000-of-00001.parquet",
        "data/validation-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel in splits:
        local = hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset")
        table = pq.read_table(local)
        cols = table.column_names
        if rel == splits[0]:
            print(f"[HKCanCor] schema columns: {cols}")
            sample = table.slice(0, 2).to_pylist()
            print(f"[HKCanCor] sample row keys/vals: {str(sample[0])[:240]}")
        for rec in table.to_pylist():
            # Handle either flat utterances or nested 'turns'/'dialog'
            if "turns" in rec and isinstance(rec["turns"], list):
                candidates = rec["turns"]
            elif "utterances" in rec and isinstance(rec["utterances"], list):
                candidates = rec["utterances"]
            else:
                candidates = [rec]
            for item in candidates:
                text = reconstruct_hkcancor_utterance(item) if isinstance(item, dict) else str(item)
                text = clean_text_basic(text)
                if not text:
                    continue
                k = norm_key(text)
                if k in seen:
                    continue
                seen.add(k)
                rows.append({"text": text, "source": "hkcancor", "license": "CC-BY-4.0"})
    print(f"[HKCanCor] extracted {len(rows)} unique utterances")
    return rows


def fetch_tatoeba() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetches Tatoeba (CC BY 2.0 FR) yue sentences & cmn-yue pairs."""
    yue_bz2 = download_file(
        "https://downloads.tatoeba.org/exports/per_language/yue/yue_sentences.tsv.bz2",
        DOWNLOADS_DIR / "yue_sentences.tsv.bz2",
    )
    cmn_bz2 = download_file(
        "https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2",
        DOWNLOADS_DIR / "cmn_sentences.tsv.bz2",
    )
    links_tbz2 = download_file(
        "https://downloads.tatoeba.org/exports/links.tar.bz2",
        DOWNLOADS_DIR / "links.tar.bz2",
    )

    yue_map: dict[str, str] = {}
    with bz2.open(yue_bz2, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                sid, lang, txt = parts[0], parts[1], clean_text_basic(parts[2])
                if lang == "yue" and txt:
                    yue_map[sid] = txt

    cmn_map: dict[str, str] = {}
    with bz2.open(cmn_bz2, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                sid, lang, txt = parts[0], parts[1], clean_text_basic(parts[2])
                if lang == "cmn" and txt:
                    cmn_map[sid] = txt

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    print("[Tatoeba] scanning links.tar.bz2 for cmn<->yue links...")
    with tarfile.open(links_tbz2, "r:bz2") as tf:
        for member in tf:
            if not member.isfile():
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            for raw in io.TextIOWrapper(fobj, encoding="utf-8", errors="replace"):
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) < 2:
                    continue
                a, b = parts[0], parts[1]
                if a in yue_map and b in cmn_map:
                    pair = (cmn_map[b], yue_map[a])
                elif b in yue_map and a in cmn_map:
                    pair = (cmn_map[a], yue_map[b])
                else:
                    continue
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    pairs.append({
                        "src": pair[0],
                        "tgt": pair[1],
                        "source": "tatoeba_pair",
                        "license": "CC-BY-2.0-FR",
                    })

    yue_rows = [
        {"text": txt, "source": "tatoeba_yue", "license": "CC-BY-2.0-FR"}
        for txt in dict.fromkeys(yue_map.values())
    ]
    print(f"[Tatoeba] yue_single={len(yue_rows)}, cmn<->yue pairs={len(pairs)}")
    return yue_rows, pairs


def is_clean_cantonese_seed(text: str, validator: G2PValidator, blocked: set[str]) -> tuple[bool, str]:
    """Validates and normalizes a seed utterance (5-25 CJK chars, HK Traditional, G2P-valid)."""
    if not text:
        return False, ""
    if norm_key(text) in blocked:
        return False, ""
    # Skip URLs, weird symbols, excessive ASCII/numbers
    if re.search(r"https?://|[@#*_`\[\]{}<>|\\]", text):
        return False, ""
    cjk_n = count_cjk(text)
    if cjk_n < 5 or cjk_n > 25:
        return False, ""
    # Require majority CJK
    if cjk_n / max(1, len(text.replace(" ", ""))) < 0.7:
        return False, ""

    # Canonicalize HK orthography (without rewriting Mandarin particles in case seed was pure written)
    canon = canonicalize_hk_orthography(text, is_positive_target=False, validator=validator)
    if detect_simplified_chars(canon):
        return False, ""
    ok, _, _ = validator.check_text(canon)
    if not ok:
        return False, ""
    if norm_key(canon) in blocked:
        return False, ""
    return True, canon


def build_hk_entities(validator: G2PValidator, blocked: set[str]) -> list[dict[str, Any]]:
    raw_entities: list[tuple[str, str]] = []

    # 1. From project phrase_overrides.json (Traditional entries only, skip generic polyphones)
    overrides = json.loads(PHRASE_OVERRIDES_PATH.read_text(encoding="utf-8"))
    for phrase in overrides.keys():
        if phrase in GENERIC_OVERRIDE_SKIP:
            continue
        if detect_simplified_chars(phrase):
            continue
        raw_entities.append((phrase, "phrase_overrides"))

    # 2. Curated HK dishes, modifiers, places/MTR/landmarks
    for item in CURATED_HK_DISHES:
        raw_entities.append((item, "curated_hk_dish"))
    for item in CURATED_HK_DISH_MODIFIERS:
        raw_entities.append((item, "curated_hk_dish_mod"))
    for item in CURATED_HK_PLACES:
        raw_entities.append((item, "curated_hk_place"))

    entities: list[dict[str, Any]] = []
    seen: set[str] = set()
    for text, src_tag in raw_entities:
        text = clean_text_basic(text)
        k = norm_key(text)
        if not text or k in seen or k in blocked:
            continue
        if detect_simplified_chars(text):
            continue
        ok, missing, unmapped = validator.check_text(text)
        if not ok:
            print(f"[warn] entity failed G2P: {text} missing={missing} unmapped={unmapped}")
            continue
        seen.add(k)
        entities.append({
            "src": text,
            "tgt": text,
            "category": "negative_entity",
            "source": src_tag,
            "license": "project-curated-CC0",
        })
    print(f"[Entities] curated verified HK entities={len(entities)}")
    return entities


def main() -> None:
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    validator = G2PValidator()
    blocked = load_eval_mini_inputs()
    print(f"Blocked eval_mini keys: {len(blocked)}")

    cv_raw = fetch_common_voice_zh_hk()
    hkc_raw = fetch_hkcancor()
    tat_yue_raw, tat_pairs_raw = fetch_tatoeba()

    backtrans_seeds: list[dict[str, Any]] = []
    already_cantonese_pool: list[dict[str, Any]] = []
    seen_seeds: set[str] = set()

    source_stats: dict[str, dict[str, int]] = {
        "common_voice_zh_hk": {"raw": len(cv_raw), "clean": 0, "colloquial": 0},
        "hkcancor": {"raw": len(hkc_raw), "clean": 0, "colloquial": 0},
        "tatoeba_yue": {"raw": len(tat_yue_raw), "clean": 0, "colloquial": 0},
    }

    for rec in hkc_raw + cv_raw + tat_yue_raw:
        ok, canon = is_clean_cantonese_seed(rec["text"], validator, blocked)
        if not ok:
            continue
        k = norm_key(canon)
        if k in seen_seeds:
            continue
        seen_seeds.add(k)

        src_name = rec["source"]
        source_stats[src_name]["clean"] += 1

        # Score colloquial HK authenticity (must contain HK Cantonese marker chars, no written-only Mandarin chars)
        marker_hits = sum(1 for ch in canon if ch in CANTONESE_MARKERS)
        written_hits = sum(1 for ch in canon if ch in WRITTEN_ONLY_MARKERS)
        is_colloquial = marker_hits >= 1 and written_hits == 0

        item = {
            "text": canon,
            "source": src_name,
            "license": rec["license"],
            "cjk_len": count_cjk(canon),
            "marker_hits": marker_hits,
            "is_colloquial": is_colloquial,
        }
        backtrans_seeds.append(item)
        if is_colloquial:
            source_stats[src_name]["colloquial"] += 1
            already_cantonese_pool.append(item)

    # Clean Tatoeba cmn<->yue pairs
    clean_tat_pairs: list[dict[str, Any]] = []
    seen_tat_src: set[str] = set()
    for p in tat_pairs_raw:
        s = clean_text_basic(p["src"])
        ok_t, t = is_clean_cantonese_seed(p["tgt"], validator, blocked)
        if not ok_t:
            continue
        if count_cjk(s) < 5 or count_cjk(s) > 25:
            continue
        sk = norm_key(s)
        if sk in blocked or sk in seen_tat_src or sk == norm_key(t):
            continue
        # Require tgt to actually look Cantonese (not identical written Chinese)
        if sum(1 for ch in t if ch in CANTONESE_MARKERS) < 1:
            continue
        seen_tat_src.add(sk)
        clean_tat_pairs.append({
            "src": s,
            "tgt": t,
            "source": "tatoeba_pair",
            "license": "CC-BY-2.0-FR",
        })

    entities = build_hk_entities(validator, blocked)

    def write_jsonl(path: Path, data: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(SEEDS_DIR / "backtrans_seeds.jsonl", backtrans_seeds)
    write_jsonl(SEEDS_DIR / "already_cantonese_pool.jsonl", already_cantonese_pool)
    write_jsonl(SEEDS_DIR / "tatoeba_pairs.jsonl", clean_tat_pairs)
    write_jsonl(SEEDS_DIR / "hk_entities.jsonl", entities)

    manifest = {
        "sources": source_stats,
        "backtrans_seeds_total": len(backtrans_seeds),
        "already_cantonese_pool_total": len(already_cantonese_pool),
        "tatoeba_clean_pairs_total": len(clean_tat_pairs),
        "hk_entities_total": len(entities),
        "compliance_note": "Strictly CC0-1.0 (Common Voice zh-HK), CC-BY-4.0 (HKCanCor), CC-BY-2.0-FR (Tatoeba), and project assets. Zero CC-BY-NC or OpenSubtitles.",
    }
    (SEEDS_DIR / "seeds_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== SEEDS MANIFEST ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
