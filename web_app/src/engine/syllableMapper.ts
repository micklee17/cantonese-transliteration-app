import { stripJyutpingTone } from './jyutpingCodec.ts';

/**
 * Stage 2: Maps toneless Cantonese Jyutping syllables to intuitive Mandarin
 * Pinyin phonetic approximations using `jyutping_to_mandarin_pinyin.json`.
 */
export class JyutpingToMandarinPinyinMapper {
  private readonly syllableMap: ReadonlyMap<string, string>;

  private constructor(syllableMap: Map<string, string>) {
    this.syllableMap = syllableMap;
  }

  static fromJsonString(jsonString: string): JyutpingToMandarinPinyinMapper {
    const raw = JSON.parse(jsonString) as Record<string, unknown>;
    const map = new Map<string, string>();
    for (const [key, value] of Object.entries(raw)) {
      if (typeof value === 'string') {
        map.set(key.trim().toLowerCase(), value.trim().toLowerCase());
      }
    }
    return new JyutpingToMandarinPinyinMapper(map);
  }

  get syllableCount(): number {
    return this.syllableMap.size;
  }

  containsSyllable(tonelessJyutping: string): boolean {
    return this.syllableMap.has(tonelessJyutping.trim().toLowerCase());
  }

  mapJyutping(jyutping: string): string {
    const trimmed = jyutping.trim().toLowerCase();
    if (!trimmed) return '';

    if (trimmed.includes(' ')) {
      return trimmed
        .split(/\s+/)
        .filter((p) => p.length > 0)
        .map((p) => this.mapSingleSyllable(p))
        .join(' ');
    }
    return this.mapSingleSyllable(trimmed);
  }

  private mapSingleSyllable(single: string): string {
    const normalized = stripJyutpingTone(single);
    if (!normalized) return '';
    const exact = this.syllableMap.get(normalized);
    if (exact !== undefined) return exact;
    return this.fallbackApproximate(normalized);
  }

  private fallbackApproximate(toneless: string): string {
    let s = toneless;
    if (s.startsWith('j')) {
      s = s.startsWith('jyu') ? s.slice(1) : `y${s.slice(1)}`;
    } else if (s.startsWith('gw')) {
      s = `gu${s.slice(2)}`;
    } else if (s.startsWith('kw')) {
      s = `ku${s.slice(2)}`;
    }

    if (
      s.length > 1 &&
      (s.endsWith('p') || s.endsWith('t') || s.endsWith('k'))
    ) {
      s = s.slice(0, -1);
    }

    return s
      .replaceAll('aau', 'ao')
      .replaceAll('au', 'ao')
      .replaceAll('aa', 'a')
      .replaceAll('eoi', 'ui')
      .replaceAll('eon', 'un')
      .replaceAll('oeng', 'eng')
      .replaceAll('ung', 'ong');
  }
}
