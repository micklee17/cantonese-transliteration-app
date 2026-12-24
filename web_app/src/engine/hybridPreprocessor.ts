import type {
  LocalCantoneseModelRunner,
  PreprocessOutcome,
  PreprocessStage,
  TextPreprocessor,
} from './types.ts';
import {
  SafeS2tConverter,
  V22DeterministicRules,
} from './v22DeterministicRules.ts';

const CANTONESE_MARKER_CHARS = new Set(
  Array.from('嘅咗喺啲佢睇畀嚟唔冇嘢邊點乜咁仲緊晒㗎喎咩啱攞搵'),
);

const WRITTEN_SINGLE_CHAR_MARKERS = [
  '的', '了', '在', '這', '这', '嗎', '吗', '沒', '没',
  '給', '给', '很', '怎', '哪', '誰', '谁', '啥', '咱', '您',
];

const WRITTEN_COMPOUND_MARKERS = [
  '什麼', '什么', '這裡', '这里', '我們', '我们', '哪裡', '哪里', '那裡', '那里',
  '這兒', '这儿', '那兒', '那儿', '哪兒', '哪儿', '你們', '你们', '他們', '他们',
  '她們', '她们', '多少', '為什麼', '为什么', '怎麼樣', '怎么样', '現在', '现在',
  '一點', '一点', '有點', '有点', '慢點', '慢点', '快點', '快点', '多點', '多点',
  '少點', '少点', '早點', '早点', '幾點', '几点', '點餐', '点餐', '點菜', '点菜',
  '點單', '点单', '點一個', '点一个', '加點', '加点', '點鐘', '点钟', '景點', '景点',
  '甜點', '甜点', '這邊', '这边', '那邊', '那边', '哪邊', '哪边', '旁邊', '旁边',
  '左邊', '左边', '右邊', '右边', '前邊', '前边', '後邊', '后边', '裡邊', '里边',
  '外邊', '外边', '不要緊', '不要紧', '要緊', '要紧', '緊急', '紧急', '趕緊', '赶紧',
  '緊張', '紧张', '防晒', '防曬', '不是', '不要', '沒有', '没有', '不能', '不會', '不会',
  '不用', '結賬', '结账', '買單', '买单', '服務員', '服务员', '幫我拿', '帮我拿',
  '幫我打包', '帮我打包', '打包帶走', '打包带走', '讓我', '让我', '讓一讓', '让一让',
];

const TRAILING_PUNCT_RE = /([。？！，、；：.,!?;:~～…]+)$/;
const PUNCT_SPACE_RE = /\s*([,.;:!?])\s*/g;
const LEADING_MENU_CODE_RE = /^\s*(?:[A-Za-z]?\d+[.)、:：\-\s]+)/;
const MENU_PAREN_RE = /\([^)]{1,12}\)|（[^）]{1,12}）/g;
const PRICE_RE = /(?:HK\$|MOP\$|RMB|CNY|\$|￥|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|蚊|港幣|港币|塊|块)/gi;
const NON_CJK_NOISE_RE = /[A-Za-z0-9\s.,!?;:()[\]{}/\\+\-*$￥¥。？！，、；：「」『』（）【】—–\-·•]+/g;
const CJK_CHAR_RE = /[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]/;

function toHalfwidthAsciiSymbols(input: string): string {
  const out: string[] = [];
  for (const ch of Array.from(input)) {
    const cp = ch.codePointAt(0)!;
    if (
      (cp >= 0xff10 && cp <= 0xff19) ||
      (cp >= 0xff21 && cp <= 0xff3a) ||
      (cp >= 0xff41 && cp <= 0xff5a) ||
      cp === 0xff04 || cp === 0xff05 || cp === 0xff08 || cp === 0xff09 ||
      cp === 0xff0b || cp === 0xff0d || cp === 0xff0e || cp === 0xff0f
    ) {
      out.push(String.fromCodePoint(cp - 0xfee0));
    } else {
      out.push(ch);
    }
  }
  return out.join('');
}

function normalizeBase(input: string): string {
  let s = input.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
  s = s.replaceAll('\u3000', ' ');
  s = s.replace(/[ \t]+/g, ' ');
  s = toHalfwidthAsciiSymbols(s);
  if (s.includes('\n')) {
    s = s.split('\n').map((ln) => ln.trim()).join('\n');
  }
  return s.trim();
}

function normalizeForLookup(input: string): string {
  const base = normalizeBase(input);
  if (!base) return '';
  const buf: string[] = [];
  for (const ch of Array.from(base)) {
    const cp = ch.codePointAt(0)!;
    if (cp >= 0xff01 && cp <= 0xff5e) {
      buf.push(String.fromCodePoint(cp - 0xfee0));
    } else if (cp === 0x3002) {
      buf.push('.');
    } else if (cp === 0x3001) {
      buf.push(',');
    } else {
      buf.push(ch);
    }
  }
  return buf.join('').replace(PUNCT_SPACE_RE, '$1').toLowerCase().trim();
}

function splitTrailingPunctuation(text: string): { core: string; trailing: string } {
  const match = text.match(TRAILING_PUNCT_RE);
  if (!match || match.index === undefined) {
    return { core: text, trailing: '' };
  }
  return {
    core: text.slice(0, match.index).trimEnd(),
    trailing: match[1] ?? '',
  };
}

function stripMenuNoise(text: string): string {
  return text
    .replace(LEADING_MENU_CODE_RE, '')
    .replace(MENU_PAREN_RE, '')
    .replace(PRICE_RE, '')
    .replace(NON_CJK_NOISE_RE, '')
    .trim();
}

export class HybridCantonesePreprocessor implements TextPreprocessor {
  private readonly whitelist: ReadonlySet<string>;
  private readonly colloquialCache: ReadonlyMap<string, string>;
  readonly deterministicRules: V22DeterministicRules;
  readonly safeS2t: SafeS2tConverter | null;
  modelRunner: LocalCantoneseModelRunner | null;

  constructor(opts: {
    whitelistPhrases: Iterable<string>;
    colloquialCache: Record<string, string>;
    modelRunner?: LocalCantoneseModelRunner | null;
    deterministicRules?: V22DeterministicRules;
    safeS2t?: SafeS2tConverter | null;
  }) {
    const wl = new Set<string>();
    for (const p of opts.whitelistPhrases) {
      const n = normalizeForLookup(p);
      if (n) wl.add(n);
    }
    this.whitelist = wl;

    const cache = new Map<string, string>();
    for (const [k, v] of Object.entries(opts.colloquialCache)) {
      const nk = normalizeForLookup(k);
      const tv = v.trim();
      if (nk && tv) cache.set(nk, tv);
    }
    this.colloquialCache = cache;
    this.modelRunner = opts.modelRunner ?? null;
    this.deterministicRules = opts.deterministicRules ?? new V22DeterministicRules();
    this.safeS2t = opts.safeS2t ?? null;
  }

  static fromJsonStrings(opts: {
    phraseOverridesJson: string;
    colloquialCacheJson: string;
    deterministicRulesJson?: string;
    safeS2tTableJson?: string;
    modelRunner?: LocalCantoneseModelRunner | null;
  }): HybridCantonesePreprocessor {
    const whitelist: string[] = [];
    if (opts.phraseOverridesJson.trim()) {
      const decoded = JSON.parse(opts.phraseOverridesJson) as Record<string, unknown>;
      for (const key of Object.keys(decoded)) {
        const trimmed = key.trim();
        if (trimmed) whitelist.push(trimmed);
      }
    }

    const cache: Record<string, string> = {};
    if (opts.colloquialCacheJson.trim()) {
      const decoded = JSON.parse(opts.colloquialCacheJson) as Record<string, unknown>;
      for (const [k, v] of Object.entries(decoded)) {
        if (typeof v === 'string' && k.trim() && v.trim()) {
          cache[k.trim()] = v.trim();
        }
      }
    }

    const rules = opts.deterministicRulesJson?.trim()
      ? V22DeterministicRules.fromJsonString(opts.deterministicRulesJson)
      : new V22DeterministicRules();
    const safeS2t = opts.safeS2tTableJson?.trim()
      ? SafeS2tConverter.fromJsonString(opts.safeS2tTableJson, rules)
      : null;

    return new HybridCantonesePreprocessor({
      whitelistPhrases: whitelist,
      colloquialCache: cache,
      deterministicRules: rules,
      safeS2t,
      modelRunner: opts.modelRunner ?? null,
    });
  }

  get whitelistCount(): number {
    return this.whitelist.size;
  }

  get cacheCount(): number {
    return this.colloquialCache.size;
  }

  isWhitelisted(input: string): boolean {
    const normalized = normalizeBase(input);
    if (!normalized) return false;
    if (this.whitelist.has(normalizeForLookup(normalized))) return true;
    const split = splitTrailingPunctuation(normalized);
    if (split.core && this.whitelist.has(normalizeForLookup(split.core))) return true;
    const stripped = stripMenuNoise(normalized);
    if (stripped && CJK_CHAR_RE.test(stripped) && this.whitelist.has(normalizeForLookup(stripped))) {
      return true;
    }
    return false;
  }

  isPureCantonese(input: string): boolean {
    const normalized = normalizeBase(input);
    if (!normalized) return false;
    let hasMarker = false;
    for (const ch of Array.from(normalized)) {
      if (CANTONESE_MARKER_CHARS.has(ch)) {
        hasMarker = true;
        break;
      }
    }
    if (!hasMarker) return false;

    const masked = normalized.replaceAll('的士', '');
    for (const marker of WRITTEN_SINGLE_CHAR_MARKERS) {
      if (masked.includes(marker)) return false;
    }
    for (const marker of WRITTEN_COMPOUND_MARKERS) {
      if (masked.includes(marker)) return false;
    }
    return true;
  }

  private applySafeS2t(text: string): string {
    return this.safeS2t ? this.safeS2t.convert(text) : text;
  }

  private runSyncSingle(normalized: string): PreprocessOutcome {
    if (this.isWhitelisted(normalized)) {
      return { text: normalized, stage: 'whitelist' };
    }
    if (this.isPureCantonese(normalized)) {
      return { text: normalized, stage: 'pureCantonese' };
    }

    const exactHit = this.colloquialCache.get(normalizeForLookup(normalized));
    if (exactHit !== undefined) {
      return { text: exactHit, stage: 'colloquialCache' };
    }

    const split = splitTrailingPunctuation(normalized);
    if (split.trailing && split.core) {
      const coreHit = this.colloquialCache.get(normalizeForLookup(split.core));
      if (coreHit !== undefined) {
        const alreadyEndsWithPunct = TRAILING_PUNCT_RE.test(coreHit);
        return {
          text: alreadyEndsWithPunct ? coreHit : `${coreHit}${split.trailing}`,
          stage: 'colloquialCache',
        };
      }
    }

    return { text: normalized, stage: 'passthrough' };
  }

  preprocessSync(input: string): PreprocessOutcome {
    const normalized = normalizeBase(input);
    if (!normalized) return { text: '', stage: 'empty' };

    const whole = this.runSyncSingle(normalized);
    if (whole.stage !== 'passthrough') return whole;

    if (normalized.includes('\n')) {
      const lines = normalized.split('\n');
      const out: string[] = [];
      let matchedStage: PreprocessStage = 'passthrough';
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          out.push('');
          continue;
        }
        const outcome = this.runSyncSingle(line);
        out.push(outcome.text);
        if (outcome.stage === 'colloquialCache') {
          matchedStage = 'colloquialCache';
        } else if (
          matchedStage === 'passthrough' &&
          (outcome.stage === 'whitelist' || outcome.stage === 'pureCantonese')
        ) {
          matchedStage = outcome.stage;
        }
      }
      return { text: out.join('\n'), stage: matchedStage };
    }

    return whole;
  }

  async preprocess(input: string): Promise<PreprocessOutcome> {
    const normalized = normalizeBase(input);
    if (!normalized) return { text: '', stage: 'empty' };

    const wholeSync = this.runSyncSingle(normalized);
    if (wholeSync.stage !== 'passthrough') return wholeSync;

    if (normalized.includes('\n')) {
      const lines = normalized.split('\n');
      const outLines: string[] = [];
      let anyModel: PreprocessStage | null = null;
      let anyCache = false;
      let anyWhitelist = false;
      let anyPure = false;

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          outLines.push('');
          continue;
        }
        const lineSync = this.runSyncSingle(line);
        if (lineSync.stage !== 'passthrough') {
          outLines.push(lineSync.text);
          if (lineSync.stage === 'colloquialCache') anyCache = true;
          else if (lineSync.stage === 'whitelist') anyWhitelist = true;
          else if (lineSync.stage === 'pureCantonese') anyPure = true;
        } else {
          const l2 = await this.runL2WithGuard(line);
          outLines.push(l2.text);
          if (l2.stage === 'localModel' || l2.stage === 'cloudModel') {
            anyModel = l2.stage;
          }
        }
      }

      const stage: PreprocessStage =
        anyModel ??
        (anyCache
          ? 'colloquialCache'
          : anyWhitelist
            ? 'whitelist'
            : anyPure
              ? 'pureCantonese'
              : 'passthrough');
      return { text: outLines.join('\n'), stage };
    }

    return this.runL2WithGuard(normalized);
  }

  private async runL2WithGuard(normalized: string): Promise<PreprocessOutcome> {
    const runner = this.modelRunner;
    if (!runner) {
      return { text: normalized, stage: 'passthrough' };
    }
    const status = runner.getStatus();
    if (status.status !== 'ready') {
      return { text: normalized, stage: 'passthrough' };
    }

    const srcS2t = this.applySafeS2t(normalized);
    try {
      const candidate = await runner.rewrite(srcS2t);
      if (!candidate) return { text: srcS2t, stage: 'passthrough' };

      const cleaned = normalizeBase(candidate);
      if (!cleaned) return { text: srcS2t, stage: 'passthrough' };

      const inLen = Array.from(srcS2t).length;
      const outLen = Array.from(cleaned).length;
      const minLen = Math.max(1, Math.floor(inLen * this.deterministicRules.minLengthRatio));
      const maxLen = inLen * this.deterministicRules.maxLengthRatio;
      if (outLen < minLen || outLen > maxLen) {
        return {
          text: this.deterministicRules.applyL1HkLexicalPostguard(srcS2t),
          stage: 'passthrough',
        };
      }

      let finalTxt = this.applySafeS2t(cleaned);
      if (finalTxt !== srcS2t) {
        finalTxt = this.deterministicRules.applyL1HkLexicalPostguard(finalTxt);
      }

      const flip = this.deterministicRules.polarityGuard.checkFlip(
        srcS2t,
        finalTxt,
        this.safeS2t,
      );
      if (flip !== null) {
        return {
          text: this.applySafeS2t(
            this.deterministicRules.applyL1HkLexicalPostguard(srcS2t),
          ),
          stage: 'passthrough',
        };
      }

      return {
        text: finalTxt,
        stage: status.backend === 'cloud' ? 'cloudModel' : 'localModel',
      };
    } catch {
      return { text: srcS2t, stage: 'passthrough' };
    }
  }
}
