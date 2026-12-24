/**
 * Exact TypeScript port of `lib/core/engine/v2_2_deterministic_rules.dart`.
 */

export const DEFAULT_PROTECTED_PAIRS = new Set<string>([
  '伙\0夥', '借\0藉', '凄\0悽', '台\0臺', '吃\0喫', '才\0纔', '晒\0曬', '游\0遊',
  '着\0著', '秘\0祕', '糍\0餈', '背\0揹', '裏\0裡', '裡\0裏', '郁\0鬱',
]);

export const DEFAULT_HK_PHRASE_SAFEGUARDS: readonly string[] = [
  '鰂魚涌', '東涌', '大欖涌', '蠔涌', '樓面', '皮帶扣',
  '萬里', '熙龍里', '糊里', '托盤', '了解',
];

export const DEFAULT_L1_HK_LEXICAL_POSTGUARD: ReadonlyArray<readonly [string, string]> = [
  ['服務員，買單', '唔該，埋單'],
  ['服務員,買單', '唔該，埋單'],
  ['侍應，買單', '唔該，埋單'],
  ['幫我打包', '幫我拎走'],
  ['打包盒', '外賣盒'],
  ['打包', '拎走'],
  ['買單', '埋單'],
  ['少糖', '少甜'],
  ['後備箱', '車尾箱'],
  ['充值', '增值'],
  ['勺子', '匙羹'],
  ['兩勺', '兩羹'],
  ['一勺', '一羹'],
  ['拼桌', '搭枱'],
  ['冰檸檬茶', '凍檸茶'],
  ['冰檸茶', '凍檸茶'],
  ['逛商場', '行商場'],
  ['刷信用卡', '碌信用卡'],
  ['洗髮水', '洗頭水'],
  ['小一碼', '細一個碼'],
  ['米飯', '白飯'],
  ['菜單', '餐牌'],
  ['寬敞', '闊落'],
  ['生氣', '嬲'],
  ['小偷', '賊仔'],
  ['背包', '背囊'],
  ['修照片', '執相'],
  ['修圖', '執相'],
  ['服務員', '侍應'],
];

export class SafeS2tConverter {
  private readonly chars: Map<string, string>;
  private readonly phrases: Map<string, string>;
  private readonly protectedPairs: Set<string>;
  private readonly hkPhraseSafeguardRunes: string[][];
  private readonly maxLenByFirstChar = new Map<string, number>();

  constructor(
    chars: Record<string, string>,
    phrases: Record<string, string>,
    protectedPairs: Set<string> = DEFAULT_PROTECTED_PAIRS,
    hkPhraseSafeguards: readonly string[] = DEFAULT_HK_PHRASE_SAFEGUARDS,
  ) {
    this.chars = new Map(Object.entries(chars));
    this.phrases = new Map(Object.entries(phrases));
    this.protectedPairs = new Set(protectedPairs);

    for (const key of this.phrases.keys()) {
      const runes = Array.from(key);
      if (runes.length < 2) continue;
      const first = runes[0]!;
      const cur = this.maxLenByFirstChar.get(first) ?? 0;
      if (runes.length > cur) {
        this.maxLenByFirstChar.set(first, runes.length);
      }
    }

    this.hkPhraseSafeguardRunes = hkPhraseSafeguards
      .map((ph) => Array.from(ph))
      .filter((r) => r.length > 0);
  }

  static fromJsonString(tableJson: string, rules?: V22DeterministicRules): SafeS2tConverter {
    const decoded = JSON.parse(tableJson) as {
      chars?: Record<string, unknown>;
      phrases?: Record<string, unknown>;
    };
    const chars: Record<string, string> = {};
    const phrases: Record<string, string> = {};

    if (decoded.chars) {
      for (const [k, v] of Object.entries(decoded.chars)) {
        if (typeof v === 'string') chars[k] = v;
      }
    }
    if (decoded.phrases) {
      for (const [k, v] of Object.entries(decoded.phrases)) {
        if (typeof v === 'string') phrases[k] = v;
      }
    }

    return new SafeS2tConverter(
      chars,
      phrases,
      rules?.safeS2tProtectedPairs,
      rules?.hkPhraseSafeguards,
    );
  }

  convert(text: string): string {
    if (!text) return text;
    const origRunes = Array.from(text);
    const n = origRunes.length;
    const convertedRunes: string[] = [];

    let i = 0;
    while (i < n) {
      const first = origRunes[i]!;
      const maxLen = this.maxLenByFirstChar.get(first) ?? 0;
      let matched = false;

      if (maxLen >= 2) {
        const upper = Math.min(maxLen, n - i);
        for (let len = upper; len >= 2; len--) {
          const candidate = origRunes.slice(i, i + len).join('');
          const rep = this.phrases.get(candidate);
          if (rep !== undefined) {
            for (const ch of Array.from(rep)) convertedRunes.push(ch);
            i += len;
            matched = true;
            break;
          }
        }
      }

      if (!matched) {
        const rep = this.chars.get(first);
        if (rep !== undefined) {
          for (const ch of Array.from(rep)) convertedRunes.push(ch);
        } else {
          convertedRunes.push(first);
        }
        i += 1;
      }
    }

    const converted = convertedRunes.join('');
    if (converted === text) return text;

    const protectedPositions = new Set<number>();
    for (const phraseRunes of this.hkPhraseSafeguardRunes) {
      const pLen = phraseRunes.length;
      if (pLen > n) continue;
      for (let start = 0; start <= n - pLen; start++) {
        let ok = true;
        for (let offset = 0; offset < pLen; offset++) {
          if (origRunes[start + offset] !== phraseRunes[offset]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          for (let offset = 0; offset < pLen; offset++) {
            protectedPositions.add(start + offset);
          }
        }
      }
    }

    if (convertedRunes.length === origRunes.length) {
      const rebuilt: string[] = [];
      for (let idx = 0; idx < n; idx++) {
        const orig = origRunes[idx]!;
        const conv = convertedRunes[idx]!;
        if (
          protectedPositions.has(idx) ||
          this.protectedPairs.has(`${orig}\0${conv}`)
        ) {
          rebuilt.push(orig);
        } else if (conv === '麪') {
          rebuilt.push('麵');
        } else if (conv === '裏') {
          rebuilt.push('裡');
        } else {
          rebuilt.push(conv);
        }
      }
      return rebuilt.join('');
    }

    let out = converted.replaceAll('麪', '麵').replaceAll('裏', '裡');
    for (const pair of this.protectedPairs) {
      const [hkOrig, twConv] = pair.split('\0') as [string, string];
      if (text.includes(hkOrig) && !out.includes(hkOrig) && out.includes(twConv)) {
        out = out.replaceAll(twConv, hkOrig);
      }
    }
    return out;
  }
}

export interface PolarityRuleLists {
  readonly closeStrict: readonly string[];
  readonly closeAllow: readonly string[];
  readonly openStrict: readonly string[];
  readonly openAllow: readonly string[];
  readonly pastTime: readonly string[];
  readonly pastBadPred: readonly string[];
  readonly futureTime: readonly string[];
  readonly morningTime: readonly string[];
  readonly nightTime: readonly string[];
  readonly upAnchors: readonly string[];
  readonly downAnchors: readonly string[];
  readonly buySellNeutral: readonly string[];
}

const DEFAULT_POLARITY: PolarityRuleLists = {
  closeStrict: ['關門', '關機', '關燈', '關閉', '關掉', '關上', '關窗', '關掣', '關冷氣', '關空調', '關暖氣', '關火', '關水', '關電視', '關電腦', '關起來'],
  closeAllow: ['關', '閂', '熄', '收工', '收舖', '收檔', '停'],
  openStrict: ['開門', '開機', '開燈', '打開', '開啟', '開窗', '開冷氣', '開空調', '開暖氣', '開火', '開水', '開電視', '開電腦', '開掣', '著燈'],
  openAllow: ['開', '打', '著'],
  pastTime: ['昨晚', '昨天', '昨日', '昨早', '昨午', '尋晚', '尋日', '琴晚', '琴日'],
  pastBadPred: ['朝晚', '聽日', '聽朝', '聽晚', '明天', '明日', '明早', '明晚', '明朝', '今朝', '今晚'],
  futureTime: ['明天', '明日', '明早', '明晚', '聽日', '聽朝', '聽晚'],
  morningTime: ['早上', '早晨', '清早', '明早', '今早'],
  nightTime: ['夜晚', '晚上', '今晚', '尋晚', '昨晚'],
  upAnchors: ['上車', '上樓', '上去', '上來', '上嚟', '上街'],
  downAnchors: ['落車', '落樓', '落去', '落來', '落嚟', '下車', '下樓', '下去', '下來'],
  buySellNeutral: ['買賣', '外賣', '燒賣', '賣點', '賣相', '賣力', '非賣'],
};

const CANTONESE_CLOSE_EXTRA = ['閂門', '閂燈', '閂窗', '閂掣', '閂機', '熄燈', '熄機'];
const PAST_SRC_EXCLUSIONS = ['明天', '明早', '明晚', '明日', '聽日', '聽朝', '今朝', '朝早'];
const PAST_MARKERS = ['昨', '尋', '琴'];
const FUTURE_MARKERS = ['明', '聽'];
const NIGHT_MARKERS = ['晚', '夜'];
const MORNING_MARKERS = ['早', '朝'];
const UP_PRED_ALLOW = ['上', '搭', '坐'];
const DOWN_PRED_ALLOW = ['落', '下', '出'];
const QUESTION_MARKERS = ['嗎', '呢', '？', '?', '有沒有', '還有沒有', '有冇', '是不是', '係咪', '會不會', '會唔會', '可不可以', '能不能', '好不好'];
const NEGATION_MARKERS = ['冇', '唔', '未', '無', '非', '別', '沒', '休', '莫', '莫須', '咪', '切勿', '禁止', '不能'];
const POSITIVE_EXIST_ANCHORS = ['都有', '已有', '已經有'];

function containsAny(text: string, patterns: readonly string[]): boolean {
  for (const p of patterns) {
    if (text.includes(p)) return true;
  }
  return false;
}

function maskTokens(text: string, words: readonly string[]): string {
  let out = text;
  for (const w of words) {
    out = out.replaceAll(w, '');
  }
  return out;
}

export class PolarityGuard {
  private readonly lists: PolarityRuleLists;

  constructor(lists: PolarityRuleLists = DEFAULT_POLARITY) {
    this.lists = lists;
  }

  static fromJsonMap(raw: Record<string, unknown>): PolarityGuard {
    const pick = (key: string, fb: readonly string[]): readonly string[] => {
      const val = raw[key];
      return Array.isArray(val) ? val.map((e) => String(e)) : fb;
    };
    return new PolarityGuard({
      closeStrict: pick('close_strict', DEFAULT_POLARITY.closeStrict),
      closeAllow: pick('close_allow', DEFAULT_POLARITY.closeAllow),
      openStrict: pick('open_strict', DEFAULT_POLARITY.openStrict),
      openAllow: pick('open_allow', DEFAULT_POLARITY.openAllow),
      pastTime: pick('past_time', DEFAULT_POLARITY.pastTime),
      pastBadPred: pick('past_bad_pred', DEFAULT_POLARITY.pastBadPred),
      futureTime: pick('future_time', DEFAULT_POLARITY.futureTime),
      morningTime: pick('morning_time', DEFAULT_POLARITY.morningTime),
      nightTime: pick('night_time', DEFAULT_POLARITY.nightTime),
      upAnchors: pick('up_anchors', DEFAULT_POLARITY.upAnchors),
      downAnchors: pick('down_anchors', DEFAULT_POLARITY.downAnchors),
      buySellNeutral: pick('buy_sell_neutral', DEFAULT_POLARITY.buySellNeutral),
    });
  }

  checkFlip(src: string, pred: string, safeS2t?: SafeS2tConverter | null): string | null {
    if (!src || !pred) return null;
    const sNorm = safeS2t ? safeS2t.convert(src) : src;
    const pNorm = safeS2t ? safeS2t.convert(pred) : pred;
    const L = this.lists;

    if (containsAny(sNorm, L.closeStrict) && !containsAny(sNorm, L.openStrict)) {
      if (containsAny(pNorm, L.openStrict) && !containsAny(pNorm, L.closeAllow)) {
        return 'open_close_flip(close->open)';
      }
    }
    if (containsAny(sNorm, L.openStrict) && !containsAny(sNorm, L.closeStrict)) {
      const closePredStrict = [...L.closeStrict, ...CANTONESE_CLOSE_EXTRA];
      if (containsAny(pNorm, closePredStrict) && !containsAny(pNorm, L.openAllow)) {
        return 'open_close_flip(open->close)';
      }
    }

    if (containsAny(sNorm, L.pastTime) && !containsAny(sNorm, PAST_SRC_EXCLUSIONS)) {
      if (containsAny(pNorm, L.pastBadPred) && !containsAny(pNorm, PAST_MARKERS)) {
        return 'temporal_flip(past->future_or_morning)';
      }
    }
    if (containsAny(sNorm, L.futureTime) && !containsAny(sNorm, PAST_MARKERS)) {
      if (containsAny(pNorm, L.pastTime) && !containsAny(pNorm, FUTURE_MARKERS)) {
        return 'temporal_flip(future->past)';
      }
    }
    if (containsAny(sNorm, L.morningTime) && !containsAny(sNorm, NIGHT_MARKERS)) {
      if (containsAny(pNorm, L.nightTime) && !containsAny(pNorm, MORNING_MARKERS)) {
        return 'temporal_flip(morning->night)';
      }
    }

    if (containsAny(sNorm, L.upAnchors) && !containsAny(sNorm, L.downAnchors)) {
      if (containsAny(pNorm, L.downAnchors) && !containsAny(pNorm, UP_PRED_ALLOW)) {
        return 'direction_flip(up->down)';
      }
    }
    if (containsAny(sNorm, L.downAnchors) && !containsAny(sNorm, L.upAnchors)) {
      if (containsAny(pNorm, L.upAnchors) && !containsAny(pNorm, DOWN_PRED_ALLOW)) {
        return 'direction_flip(down->up)';
      }
    }

    const sLr = sNorm.replaceAll('左右', '');
    const pLr = pNorm.replaceAll('左右', '');
    if (sLr.includes('左') && !sLr.includes('右') && pLr.includes('右') && !pLr.includes('左')) {
      return 'side_flip(left->right)';
    }
    if (sLr.includes('右') && !sLr.includes('左') && pLr.includes('左') && !pLr.includes('右')) {
      return 'side_flip(right->left)';
    }

    const sBs = maskTokens(sNorm, L.buySellNeutral);
    const pBs = maskTokens(pNorm, L.buySellNeutral);
    if (sBs.includes('買') && !sBs.includes('賣') && pBs.includes('賣') && !pBs.includes('買')) {
      return 'trade_flip(buy->sell)';
    }
    if (sBs.includes('賣') && !sBs.includes('買') && pBs.includes('買') && !pBs.includes('賣')) {
      return 'trade_flip(sell->buy)';
    }

    if ((sNorm.includes('沒有') || sNorm.includes('沒')) && !containsAny(sNorm, QUESTION_MARKERS)) {
      if (!containsAny(pNorm, NEGATION_MARKERS) && pNorm.includes('有')) {
        return 'existence_flip(neg_dropped)';
      }
    }
    if (
      containsAny(sNorm, POSITIVE_EXIST_ANCHORS) &&
      !containsAny(sNorm, NEGATION_MARKERS) &&
      !containsAny(sNorm, QUESTION_MARKERS)
    ) {
      if (pNorm.includes('冇') && !pNorm.includes('有')) {
        return 'existence_flip(pos_negated)';
      }
    }

    return null;
  }
}

export class V22DeterministicRules {
  readonly bosTokenId: number;
  readonly eosTokenId: number;
  readonly padTokenId: number;
  readonly noRepeatNgramSize: number;
  readonly maxSrcTokens: number;
  readonly minLengthRatio: number;
  readonly maxLengthRatio: number;
  readonly safeS2tProtectedPairs: Set<string>;
  readonly hkPhraseSafeguards: readonly string[];
  readonly l1HkLexicalPostguard: ReadonlyArray<readonly [string, string]>;
  readonly polarityGuard: PolarityGuard;

  constructor(params?: Partial<V22DeterministicRules>) {
    this.bosTokenId = params?.bosTokenId ?? 2;
    this.eosTokenId = params?.eosTokenId ?? 1;
    this.padTokenId = params?.padTokenId ?? 0;
    this.noRepeatNgramSize = params?.noRepeatNgramSize ?? 3;
    this.maxSrcTokens = params?.maxSrcTokens ?? 64;
    this.minLengthRatio = params?.minLengthRatio ?? 0.5;
    this.maxLengthRatio = params?.maxLengthRatio ?? 1.8;
    this.safeS2tProtectedPairs = params?.safeS2tProtectedPairs ?? DEFAULT_PROTECTED_PAIRS;
    this.hkPhraseSafeguards = params?.hkPhraseSafeguards ?? DEFAULT_HK_PHRASE_SAFEGUARDS;
    this.l1HkLexicalPostguard = params?.l1HkLexicalPostguard ?? DEFAULT_L1_HK_LEXICAL_POSTGUARD;
    this.polarityGuard = params?.polarityGuard ?? new PolarityGuard();
  }

  static fromJsonString(jsonContent: string): V22DeterministicRules {
    const decoded = JSON.parse(jsonContent) as Record<string, unknown>;
    const decoding = (decoded.decoding_params as Record<string, unknown>) ?? {};
    const bounds = Array.isArray(decoding.length_ratio_bounds)
      ? decoding.length_ratio_bounds
      : [];

    const rawPairs = decoded.safe_s2t_protected_pairs;
    const protectedPairs = Array.isArray(rawPairs)
      ? new Set<string>(
          rawPairs
            .filter((item): item is [string, string] => Array.isArray(item) && item.length >= 2)
            .map((item) => `${String(item[0])}\0${String(item[1])}`),
        )
      : DEFAULT_PROTECTED_PAIRS;

    const rawSafeguards = decoded.hk_phrase_safeguards;
    const safeguards = Array.isArray(rawSafeguards)
      ? rawSafeguards.map((e) => String(e))
      : DEFAULT_HK_PHRASE_SAFEGUARDS;

    const rawPostguard = decoded.l1_hk_lexical_postguard;
    const postguard: Array<readonly [string, string]> = Array.isArray(rawPostguard)
      ? rawPostguard
          .filter((item): item is [string, string] => Array.isArray(item) && item.length >= 2)
          .map((item) => [String(item[0]), String(item[1])] as const)
      : [...DEFAULT_L1_HK_LEXICAL_POSTGUARD];

    const rawPolarity = decoded.polarity_rules as Record<string, unknown> | undefined;
    const polarityGuard = rawPolarity
      ? PolarityGuard.fromJsonMap(rawPolarity)
      : new PolarityGuard();

    return new V22DeterministicRules({
      bosTokenId: typeof decoding.bos_token_id === 'number' ? decoding.bos_token_id : 2,
      eosTokenId: typeof decoding.eos_token_id === 'number' ? decoding.eos_token_id : 1,
      padTokenId: typeof decoding.pad_token_id === 'number' ? decoding.pad_token_id : 0,
      noRepeatNgramSize:
        typeof decoding.no_repeat_ngram_size === 'number' ? decoding.no_repeat_ngram_size : 3,
      maxSrcTokens: typeof decoding.max_src_tokens === 'number' ? decoding.max_src_tokens : 64,
      minLengthRatio: typeof bounds[0] === 'number' ? bounds[0] : 0.5,
      maxLengthRatio: typeof bounds[1] === 'number' ? bounds[1] : 1.8,
      safeS2tProtectedPairs: protectedPairs,
      hkPhraseSafeguards: safeguards,
      l1HkLexicalPostguard: postguard,
      polarityGuard,
    });
  }

  applyL1HkLexicalPostguard(text: string): string {
    let out = text;
    for (const [oldWord, newWord] of this.l1HkLexicalPostguard) {
      if (out.includes(oldWord)) {
        out = out.replaceAll(oldWord, newWord);
      }
    }
    return out.replaceAll('拎走外賣', '拎走').replaceAll('埋單埋單', '埋單');
  }
}
