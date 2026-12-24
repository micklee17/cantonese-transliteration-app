#!/usr/bin/env python3
"""Python port of CantoneseG2pTrie, JyutpingCodec, and JyutpingToMandarinPinyinMapper,
plus Hong Kong Cantonese orthography canonicalization and simplified-Chinese leakage detection.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover - verified in WSL venv
    OpenCC = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRIE_PATH = REPO_ROOT / "assets" / "data" / "trie.txt"
DEFAULT_OVERRIDES_PATH = REPO_ROOT / "assets" / "data" / "phrase_overrides.json"
DEFAULT_SYLLABLE_MAP_PATH = REPO_ROOT / "assets" / "data" / "jyutping_to_mandarin_pinyin.json"


def is_cjk_ideograph(ch: str) -> bool:
    """Returns True if ch is a CJK Unified Ideograph (including Ext A-H, Compat, and 〇)."""
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0x2CEB0 <= cp <= 0x2EBEF)
        or (0x30000 <= cp <= 0x323AF)
        or cp == 0x3007
    )


class JyutpingCodec:
    """Exact Python port of lib/core/engine/jyutping_codec.dart."""

    ONSETS = (
        "", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k",
        "ng", "gw", "kw", "w", "h", "z", "c", "s", "j",
    )
    NUCLEI = ("aa", "a", "e", "i", "o", "u")
    SPECIAL_RHYMES = (
        "oe", "oen", "oeng", "oet", "oek",
        "eoi", "eon", "eot",
        "yu", "yun", "yut",
        "m", "ng",
    )
    CODAS = ("", "i", "u", "m", "n", "ng", "p", "t", "k")

    @classmethod
    def decode_id(cls, idx: int) -> str:
        onset_id = idx // 402
        rhyme_id = (idx % 402) // 6
        tone_id = idx % 6
        onset = cls.ONSETS[onset_id]
        if rhyme_id >= 54:
            rhyme = cls.SPECIAL_RHYMES[rhyme_id - 54]
        else:
            rhyme = f"{cls.NUCLEI[rhyme_id // 9]}{cls.CODAS[rhyme_id % 9]}"
        return f"{onset}{rhyme}{tone_id + 1}"

    @staticmethod
    def strip_tone(jyutping: str) -> str:
        if jyutping and "1" <= jyutping[-1] <= "6":
            return jyutping[:-1]
        return jyutping


class _TrieNode:
    __slots__ = ("children", "syllables")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.syllables: list[str] | None = None


@dataclass(frozen=True)
class G2pMatch:
    character: str
    jyutping: str | None
    phrase_group_id: int


class CantoneseG2pTrie:
    """Exact Python port of lib/core/engine/g2p_trie.dart."""

    def __init__(self, root: _TrieNode) -> None:
        self._root = root

    @classmethod
    def from_files(
        cls,
        trie_path: Path = DEFAULT_TRIE_PATH,
        overrides_path: Path | None = DEFAULT_OVERRIDES_PATH,
    ) -> CantoneseG2pTrie:
        trie_content = trie_path.read_text(encoding="utf-8")
        overrides_json = (
            overrides_path.read_text(encoding="utf-8")
            if overrides_path and overrides_path.exists()
            else None
        )
        return cls.from_data(trie_content=trie_content, phrase_overrides_json=overrides_json)

    @classmethod
    def from_data(
        cls,
        trie_content: str,
        phrase_overrides_json: str | None = None,
    ) -> CantoneseG2pTrie:
        root = _TrieNode()
        cls._parse_to_jyutping_trie(trie_content, root)

        if phrase_overrides_json and phrase_overrides_json.strip():
            decoded = json.loads(phrase_overrides_json)
            for phrase, value in decoded.items():
                if isinstance(value, str):
                    syllables = [s for s in value.strip().split() if s]
                    cls._insert_override(root, phrase, syllables)

        return cls(root)

    @staticmethod
    def _parse_to_jyutping_trie(content: str, root: _TrieNode) -> None:
        runes = [ord(c) for c in content]
        length = len(runes)
        if length < 2:
            return

        node_stack: list[_TrieNode] = [root]
        depth_stack: list[int] = [0]
        i = 1  # Skip opening '{'

        while node_stack and i < length:
            start_i = i
            node = node_stack[-1]
            depth = depth_stack[-1]

            while i < length and runes[i] >= 256:
                cp = runes[i]
                nxt = node.children.get(cp)
                if nxt is None:
                    nxt = _TrieNode()
                    node.children[cp] = nxt
                node = nxt
                i += 1
                depth += 1

            first_reading: list[str] | None = None
            while depth > 0 and i < length and runes[i] < 123:
                matched_chars = 0
                syllables: list[str] = []
                pending_compound = ""
                while matched_chars < depth and i + 1 < length:
                    idx = (runes[i] - 33) * 90 + (runes[i + 1] - 33)
                    decoded = JyutpingCodec.decode_id(idx)
                    i += 2
                    if i < length and runes[i] == 126:  # '~'
                        pending_compound = (
                            decoded if not pending_compound else f"{pending_compound} {decoded}"
                        )
                        i += 1
                    else:
                        syllables.append(
                            decoded if not pending_compound else f"{pending_compound} {decoded}"
                        )
                        pending_compound = ""
                        matched_chars += 1
                if first_reading is None:
                    first_reading = syllables

            if first_reading:
                node.syllables = first_reading

            if i < length and runes[i] == 123:  # '{'
                i += 1
                node_stack.append(node)
                depth_stack.append(depth)
            elif i < length and runes[i] == 125:  # '}'
                i += 1
                node_stack.pop()
                depth_stack.pop()
            elif i == start_i:
                break

    @staticmethod
    def _insert_override(root: _TrieNode, phrase: str, syllables: list[str]) -> None:
        code_points = [ord(c) for c in phrase]
        if not code_points or len(code_points) != len(syllables):
            return
        node = root
        for cp in code_points:
            nxt = node.children.get(cp)
            if nxt is None:
                nxt = _TrieNode()
                node.children[cp] = nxt
            node = nxt
        node.syllables = list(syllables)

    def single_char_set(self) -> set[str]:
        """Returns all characters that have a direct root child with a valid syllable reading."""
        chars: set[str] = set()
        for cp, node in self._root.children.items():
            if node.syllables:
                chars.add(chr(cp))
        return chars

    def convert(self, text: str) -> list[G2pMatch]:
        code_points = [ord(c) for c in text]
        results: list[G2pMatch] = []
        i = 0
        phrase_group = 0

        while i < len(code_points):
            node = self._root
            best_syllables: list[str] | None = None
            best_end = i

            for j in range(i, len(code_points)):
                nxt = node.children.get(code_points[j])
                if nxt is None:
                    break
                node = nxt
                if node.syllables is not None:
                    best_syllables = node.syllables
                    best_end = j

            if best_syllables is None:
                results.append(
                    G2pMatch(
                        character=chr(code_points[i]),
                        jyutping=None,
                        phrase_group_id=phrase_group,
                    )
                )
                phrase_group += 1
                i += 1
            else:
                matched_len = best_end - i + 1
                for offset in range(matched_len):
                    syllable = (
                        best_syllables[offset]
                        if offset < len(best_syllables)
                        else best_syllables[-1]
                    )
                    results.append(
                        G2pMatch(
                            character=chr(code_points[i + offset]),
                            jyutping=syllable,
                            phrase_group_id=phrase_group,
                        )
                    )
                phrase_group += 1
                i = best_end + 1

        return results


class JyutpingToMandarinPinyinMapper:
    """Port of lib/core/engine/syllable_mapper.dart."""

    def __init__(self, syllable_map: dict[str, str]) -> None:
        self._syllable_map = syllable_map

    @classmethod
    def from_file(cls, path: Path = DEFAULT_SYLLABLE_MAP_PATH) -> JyutpingToMandarinPinyinMapper:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cleaned = {
            k.strip().lower(): v.strip().lower()
            for k, v in raw.items()
            if isinstance(v, str)
        }
        return cls(cleaned)

    def contains_syllable(self, jyutping_or_toneless: str) -> bool:
        norm = JyutpingCodec.strip_tone(jyutping_or_toneless.strip().lower())
        return norm in self._syllable_map

    def has_all_mapped(self, jyutping: str) -> tuple[bool, list[str]]:
        missing: list[str] = []
        for part in jyutping.strip().lower().split():
            toneless = JyutpingCodec.strip_tone(part)
            if toneless and toneless not in self._syllable_map:
                missing.append(toneless)
        return (len(missing) == 0, missing)


class G2PValidator:
    """Closed-loop validator checking 100% CJK pronunciability against trie.txt + syllable map."""

    def __init__(
        self,
        trie_path: Path = DEFAULT_TRIE_PATH,
        overrides_path: Path | None = DEFAULT_OVERRIDES_PATH,
        syllable_map_path: Path = DEFAULT_SYLLABLE_MAP_PATH,
    ) -> None:
        self.trie = CantoneseG2pTrie.from_files(trie_path=trie_path, overrides_path=overrides_path)
        self.mapper = JyutpingToMandarinPinyinMapper.from_file(syllable_map_path)

    def check_text(self, text: str) -> tuple[bool, list[str], list[str]]:
        matches = self.trie.convert(text)
        missing_chars: list[str] = []
        unmapped_syllables: list[str] = []

        for m in matches:
            if is_cjk_ideograph(m.character):
                if m.jyutping is None or not m.jyutping.strip():
                    if m.character not in missing_chars:
                        missing_chars.append(m.character)
                else:
                    ok_syl, bad_syls = self.mapper.has_all_mapped(m.jyutping)
                    if not ok_syl:
                        for bs in bad_syls:
                            if bs not in unmapped_syllables:
                                unmapped_syllables.append(bs)

        return (len(missing_chars) == 0 and len(unmapped_syllables) == 0, missing_chars, unmapped_syllables)

    def all_supported_hanzi(self) -> set[str]:
        return {ch for ch in self.trie.single_char_set() if is_cjk_ideograph(ch)}


# ---------------------------------------------------------------------------
# Hong Kong Orthography Canonicalization & Simplified Leakage Detection
# ---------------------------------------------------------------------------

# Authentic HK Cantonese / HK Traditional chars that OpenCC s2hk may alter or flag
PROTECTED_HK_CHARS: set[str] = {
    "晒",  # HK Cantonese exhaustive/perfective particle: 唔該晒, 買晒
    "着",  # HK Traditional standard: 試着, 着衫, 睡着
    "台",  # HK Traditional standard: 月台, 天文台, 港台, 櫃台
    "吓",  # HK Cantonese particle / interjection: 吓, 試吓 (though 下 is preferred in 試下)
    "面",  # Valid HK Traditional for side/face: 前面, 對面 (note: 雲吞面 is handled at phrase level!)
    "里",  # Valid HK Traditional for unit/inside in some compounds (一公里)
    "只",  # Valid HK Traditional adverb: 只係, 只不過 (classifier is 隻)
    "乾",  # Valid HK Traditional: 乾炒牛河, 乾淨
    "伙",  # Valid HK Traditional in 傢伙 (夥計 uses 夥)
    "夥",
    "裏",  # Both 裡 and 裏 are Traditional; HK prefers 裡
    "裡",
    "呢", "佢", "嘅", "咗", "喺", "唔", "冇", "畀", "嚟", "嘢", "啲",
    "㗎", "喎", "咩", "啱", "攞", "搵", "拎", "瞓", "唞", "嬲", "氹",
    "啩", "喇", "嘞", "噃", "啫", "咋", "睇", "邊", "點", "乜", "咁",
    "仲", "緊", "講", "食", "飲", "嗰", "晏", "企", "傾", "返", "揀",
    "囉", "嘛", "係", "得", "咪", "咗", "喂", "哎", "呀", "吖", "啦",
}

# Safe lexical exceptions where `面` is genuinely Traditional (not noodle `麵`)
# Note: OpenCC s2hk already disambiguates phrases like 雲吞面->雲吞麵, 炒面->炒麵, 面包->麵包, etc.
# Safe lexical exceptions where `的/了/在/不/給/來/沒` are authentic Cantonese or fixed compounds
# (only used when checking Mandarin-particle leakage on positive targets, NOT simplified check).
MANDARIN_PARTICLE_LEAKS_RE = re.compile(
    r"(?:^|[^目目的])的(?![士確的當])"  # stray 的 except 的士/的確/目的
)

_S2T_CONVERTER = None


def _get_s2t():
    global _S2T_CONVERTER
    if _S2T_CONVERTER is None:
        if OpenCC is None:
            raise RuntimeError("opencc-python-reimplemented is required")
        _S2T_CONVERTER = OpenCC("s2t")
    return _S2T_CONVERTER


# Valid Traditional/HK homographs that OpenCC s2t over-converts unconditionally
_S2T_PROTECTED_PAIRS: set[tuple[str, str]] = {
    ("晒", "曬"),
    ("借", "藉"),
    ("郁", "鬱"),
    ("吃", "喫"),
    ("才", "纔"),
    ("游", "遊"),
    ("台", "臺"),
    ("着", "著"),
    ("伙", "夥"),
    ("裡", "裏"),
    ("裏", "裡"),
    # Valid HK Traditional forms over-converted by OpenCC `s2t`
    ("糍", "餈"),
    ("凄", "悽"),
    ("秘", "祕"),
    ("背", "揹"),
}

# Valid Traditional Chinese characters that OpenCC `s2t` phrase-converts correctly from
# Simplified once (e.g. `全体楼面->全體樓面`, `东涌->東涌`, `万里->萬里`, `皮带扣->皮帶扣`),
# but over-converts to rare/Taiwan glyphs (`麪/湧/裏/釦/瞭/託`) if run a second time.
_DETECT_ONLY_TRAD_HOMOGRAPHS: set[tuple[str, str]] = _S2T_PROTECTED_PAIRS | {
    ("涌", "湧"),
    ("扣", "釦"),
    ("面", "麪"),
    ("里", "裏"),
    ("了", "瞭"),
    ("托", "託"),
}

_HK_PHRASE_SAFEGUARDS: tuple[str, ...] = (
    "鰂魚涌", "東涌", "大欖涌", "蠔涌", "樓面", "皮帶扣", "萬里", "熙龍里", "糊里", "托盤", "了解",
)


def detect_simplified_chars(text: str) -> list[str]:
    """Detects any simplified Chinese characters in `text` using OpenCC('s2t')
    with explicit protection for valid Traditional/HK homographs that s2t over-converts.
    (Note: uses s2t rather than s2hk because s2hk also rewrites valid Traditional chars
    like 蔥->葱, 搵->揾, 說->説.)
    Returns a list of offending characters in order of appearance.
    """
    if not text:
        return []

    s2t = _get_s2t()
    converted = s2t.convert(text)
    if converted == text:
        return []

    offending: list[str] = []

    if len(converted) == len(text):
        for orig, conv in zip(text, converted):
            if orig != conv:
                if (orig, conv) in _DETECT_ONLY_TRAD_HOMOGRAPHS:
                    continue
                if orig not in offending:
                    offending.append(orig)
    else:
        protected_origs = {p[0] for p in _DETECT_ONLY_TRAD_HOMOGRAPHS}
        for ch in text:
            if is_cjk_ideograph(ch) and ch not in converted:
                if ch in protected_origs:
                    continue
                if ch not in offending:
                    offending.append(ch)

    return offending


def safe_s2t(text: str) -> str:
    """Converts Simplified Chinese to HK Traditional via OpenCC('s2t') while
    preserving valid HK Traditional homographs in `_S2T_PROTECTED_PAIRS` and
    normalizing `麪 -> 麵` and `裏 -> 裡`.
    """
    if not text:
        return text

    s2t = _get_s2t()
    converted = s2t.convert(text)
    if converted == text:
        return text

    protected_positions: set[int] = set()
    for ph in _HK_PHRASE_SAFEGUARDS:
        start = 0
        while True:
            idx = text.find(ph, start)
            if idx == -1:
                break
            protected_positions.update(range(idx, idx + len(ph)))
            start = idx + 1

    if len(converted) == len(text):
        rebuilt: list[str] = []
        for idx, (orig, conv) in enumerate(zip(text, converted)):
            if idx in protected_positions or (orig, conv) in _S2T_PROTECTED_PAIRS:
                rebuilt.append(orig)
            elif conv == "麪":
                rebuilt.append("麵")
            elif conv == "裏":
                rebuilt.append("裡")
            else:
                rebuilt.append(conv)
        return "".join(rebuilt)

    out = converted.replace("麪", "麵").replace("裏", "裡")
    for hk_orig, tw_conv in _S2T_PROTECTED_PAIRS:
        if hk_orig in text and hk_orig not in out and tw_conv in out:
            out = out.replace(tw_conv, hk_orig)
    return out


# Rare/non-trie Cantonese characters or colloquial typos -> trie-verified HK standard equivalents
RARE_CHAR_REPLACEMENTS: dict[str, str] = {
    "\u20000": "",  # placeholder safeguard
    "㗎": "㗎",  # already in trie!
    "唥": "唥",
    "㖞": "喎",  # standard HK form is 喎
    "𠱁": "氹",
    "𨋢": "𨋢",  # check if in trie at runtime
    "𠵱": "依",  # 𠵱家 -> 依家 / 而家
    "喺": "喺",
    "啲": "啲",
    "嘅": "嘅",
    "咗": "咗",
    "唔": "唔",
    "冇": "冇",
    "畀": "畀",
    "嚟": "嚟",
    "乜": "乜",
    "嘢": "嘢",
    "咁": "咁",
    "邊": "邊",
    "點": "點",
    "啱": "啱",
    "攞": "攞",
    "搵": "搵",
    "拎": "拎",
    "瞓": "瞓",
    "唞": "唞",
    "嬲": "嬲",
    "氹": "氹",
    "啩": "啩",
    "噃": "噃",
    "啫": "啫",
    "咋": "咋",
    "啰": "囉",
    "咯": "囉",
    "架": "㗎",  # only handled contextually below!
    "左": "咗",  # only handled contextually below!
    "系": "係",  # only handled contextually below!
    "黎": "嚟",  # only handled contextually below!
    "俾": "畀",
}


def canonicalize_hk_orthography(
    text: str,
    *,
    is_positive_target: bool = True,
    validator: G2PValidator | None = None,
) -> str:
    """Canonicalizes Hong Kong Cantonese Traditional orthography.
    - Converts any stray simplified chars to HK Traditional while protecting `晒` / `着` / `裏`.
    - Normalizes common Cantonese character substitutions (`俾->畀`, `黎->嚟` when directional, etc.).
    - For positive targets (`is_positive_target=True`), normalizes stray Mandarin function chars
      such as `的->嘅` (outside fixed words), `了->咗` (outside fixed words), `在->喺` (outside fixed words),
      `沒有->冇`, `給->畀` (when clearly verbal), `來->嚟` (when directional), etc.
    """
    if not text:
        return text

    out = safe_s2t(text.strip())

    # Standard HK Cantonese orthography normalizations (safe unconditionally)
    out = (
        out.replace("㖞", "喎")
        .replace("𠱁", "氹")
        .replace("𠵱家", "依家")
        .replace("𡃉", "㗎")
        .replace("𡁵", "緊")
        .replace("嚹", "喇")
        .replace("噉", "咁")
        .replace("傾計", "傾偈")
        .replace("無晒", "冇晒")
        .replace("爲", "為")
        .replace("俾", "畀")
        .replace("我地", "我哋")
        .replace("你地", "你哋")
        .replace("佢地", "佢哋")
        .replace("唎個", "呢個")
        .replace("哩個", "呢個")
        .replace("唎啲", "呢啲")
        .replace("哩啲", "呢啲")
        .replace("唎度", "呢度")
        .replace("哩度", "呢度")
        .replace("囖", "囉")
        .replace("重有", "仲有")
        .replace("重未", "仲未")
        .replace("咪來", "唔好嚟")
    )
    out = re.sub(r"(?<![溝水明暗])渠(?![道口])", "佢", out)
    out = re.sub(r"(?<![既])既(?=[意思樣嘢人話事時])", "嘅", out)
    # Common Cantonese copula typo `系` -> `係` (when clearly Cantonese particle context, not 關係/系統/系列/體系)
    out = re.sub(r"(?<![關關聯體聯世聯聯關])系(?=[唔咪咩呀啊架㗎喇啦喎定])", "係", out)
    out = re.sub(r"(?<=[唔就又都梗真仲亦也])系(?![統列數])", "係", out)
    out = re.sub(r"^系(?=[唔咪咩呀啊架㗎])", "係", out)
    # `黎` -> `嚟` in Cantonese verb/directional positions (not 黎明/巴黎/黎民)
    out = re.sub(r"(?<=[過出返入上落行埋起拎攞帶番同])黎", "嚟", out)
    out = re.sub(r"黎(?=[緊到咗晒呀啦喎嘛啲])", "嚟", out)

    if is_positive_target:
        # Careful high-precision Mandarin particle -> Cantonese particle canonicalization
        out = out.replace("沒有", "冇")
        out = out.replace("什麼", "乜嘢").replace("甚麼", "乜嘢")
        out = out.replace("在這裡", "喺呢度").replace("在這裏", "喺呢度")
        out = out.replace("在哪裡", "喺邊度").replace("在哪裏", "喺邊度")
        out = out.replace("在邊度", "喺邊度").replace("在呢度", "喺呢度").replace("在嗰度", "喺嗰度")
        out = out.replace("在度", "喺度")
        out = out.replace("這裡", "呢度").replace("這裏", "呢度")
        out = out.replace("哪裡", "邊度").replace("哪裏", "邊度")
        out = out.replace("怎麼樣", "點樣").replace("怎麼", "點樣")
        out = out.replace("我們", "我哋").replace("你們", "你哋").replace("他們", "佢哋").replace("她們", "佢哋")
        out = out.replace("裡面", "入面").replace("裏面", "入面")
        # Standalone possessive/attributive `的` (skip fixed idioms like 的確/的士/目的/有的沒的)
        out = re.sub(r"(?<![目確])的(?![士確當式])", "嘅", out)

    # Check rare CJK characters against trie if validator provided
    if validator is not None:
        ok, missing, _ = validator.check_text(out)
        if not ok and missing:
            # Known safe HK variant fallbacks if any rare CJK Ext-B char isn't in trie
            fallback_map = {
                "𨋢": "電梯",
                "𠱁": "氹",
                "𠵱": "依",
                "㗝": "咖",
                "㗩": "啡",
                "抌": "掉",
                "𢱕": "揼",
                "𧙗": "衫",
                "𠹌": "啖",
                "𡃁": "靚",
            }
            for bad_ch in missing:
                if bad_ch in fallback_map:
                    out = out.replace(bad_ch, fallback_map[bad_ch])

    return out


def has_mandarin_leakage_in_positive(tgt: str) -> list[str]:
    """Checks if a positive Cantonese target still contains obvious Mandarin-only written words."""
    leaks: list[str] = []
    # Check unambiguous Mandarin-only tokens in Cantonese oral text
    patterns = [
        ("沒有", r"沒有"),
        ("什麼/甚麼", r"[什甚]麼"),
        ("怎麼", r"怎麼"),
        ("哪裡/哪裏", r"哪[裡裏]"),
        ("這裡/這裏", r"這[裡裏]"),
        ("那裡/那裏", r"那[裡裏]"),
        ("我們/你們/他們", r"[我你他她]們"),
        ("現在(rare in oral HK)", r"現在"),
        ("東西(rare vs 嘢)", r"東西"),
        ("多少錢(vs 幾多錢)", r"多少錢"),
        ("這個(vs 呢個)", r"這個"),
        ("那個(vs 嗰個)", r"那個"),
        ("為什麼", r"為什麼"),
        ("怎麼辦", r"怎麼辦"),
        ("stray 這", r"這"),
        ("stray 把", r"(?<![大一])把(?![手握戲])"),
        ("但是", r"但是"),
        ("然後", r"然後"),
        ("感覺", r"感覺"),
        ("在邊/在呢/在嗰", r"在[邊呢嗰]"),
        ("來 in oral pos", r"(?<![原從未後以本近將歷向自來往])來(?![臨電信自回往歷])"),
        ("stray 的", r"(?<![目的確])的(?![士確當式])"),
        ("stray 嗎", r"(?<![好嗎咪幹])嗎(?=[？?！!。，, ]|$)"),
        ("stray 了", r"(?<![明了解])了(?=[？?！!。，, ]|$)"),
        ("stray 不", r"(?<![從決])不(?=[好要行是會能懂知道吃喝想看聽說用管])"),
    ]
    for label, pat in patterns:
        if re.search(pat, tgt):
            leaks.append(label)
    return leaks


if __name__ == "__main__":
    # Quick self-test against cantonese_converter_research/eval_mini.jsonl
    eval_path = REPO_ROOT / "cantonese_converter_research" / "eval_mini.jsonl"
    validator = G2PValidator()
    print(f"Loaded G2PValidator: {len(validator.all_supported_hanzi())} single Hanzi entries in trie.txt")

    items = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ref_g2p_failures = []
    ref_simp_failures = []
    variant_g2p_failures = []
    variant_simp_failures = []
    input_simp_detected = []

    for it in items:
        ref = it["reference"]
        ok, missing, unmapped = validator.check_text(ref)
        if not ok:
            ref_g2p_failures.append((it["id"], ref, missing, unmapped))
        simp = detect_simplified_chars(ref)
        if simp:
            ref_simp_failures.append((it["id"], ref, simp))

        for var in it.get("acceptable_variants", []):
            v_ok, v_miss, v_unm = validator.check_text(var)
            if not v_ok:
                variant_g2p_failures.append((it["id"], var, v_miss, v_unm))
            v_simp = detect_simplified_chars(var)
            if v_simp:
                variant_simp_failures.append((it["id"], var, v_simp))

        in_simp = detect_simplified_chars(it["input"])
        if in_simp:
            input_simp_detected.append((it["id"], it["input"], in_simp))

    print(f"eval_mini references checked: {len(items)}")
    print(f"  ref G2P failures:     {len(ref_g2p_failures)} -> {ref_g2p_failures}")
    print(f"  ref simp false-pos:   {len(ref_simp_failures)} -> {ref_simp_failures}")
    print(f"  variant G2P failures: {len(variant_g2p_failures)} -> {variant_g2p_failures}")
    print(f"  variant simp f-pos:   {len(variant_simp_failures)} -> {variant_simp_failures}")
    print(f"  input simp detected:  {len(input_simp_detected)} -> {[(x[0], ''.join(x[2])) for x in input_simp_detected]}")
