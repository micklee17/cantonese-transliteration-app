import { CantoneseG2pTrie } from './g2pTrie.ts';
import { HybridCantonesePreprocessor } from './hybridPreprocessor.ts';
import { JyutpingToMandarinPinyinMapper } from './syllableMapper.ts';
import { CantoneseTransliterationPipeline } from './transliterationPipeline.ts';
import type { LocalCantoneseModelRunner } from './types.ts';

function dataUrl(file: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const cleanBase = base.endsWith('/') ? base : `${base}/`;
  return `${cleanBase}data/${file}`;
}

export async function loadCantonesePipeline(
  modelRunner?: LocalCantoneseModelRunner | null,
): Promise<CantoneseTransliterationPipeline> {
  const [
    trieContent,
    phraseOverridesJson,
    syllableMapJson,
    colloquialCacheJson,
    deterministicRulesJson,
    safeS2tTableJson,
  ] = await Promise.all([
    fetch(dataUrl('trie.txt')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load trie.txt (${r.status})`);
      return r.text();
    }),
    fetch(dataUrl('phrase_overrides.json')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load phrase_overrides.json (${r.status})`);
      return r.text();
    }),
    fetch(dataUrl('jyutping_to_mandarin_pinyin.json')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load jyutping_to_mandarin_pinyin.json (${r.status})`);
      return r.text();
    }),
    fetch(dataUrl('colloquial_cache.json')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load colloquial_cache.json (${r.status})`);
      return r.text();
    }),
    fetch(dataUrl('l1_l2_deterministic_rules.json')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load l1_l2_deterministic_rules.json (${r.status})`);
      return r.text();
    }),
    fetch(dataUrl('safe_s2t_table.json')).then((r) => {
      if (!r.ok) throw new Error(`Failed to load safe_s2t_table.json (${r.status})`);
      return r.text();
    }),
  ]);

  const g2pTrie = CantoneseG2pTrie.fromData(trieContent, phraseOverridesJson);
  const syllableMapper = JyutpingToMandarinPinyinMapper.fromJsonString(syllableMapJson);
  const preprocessor = HybridCantonesePreprocessor.fromJsonStrings({
    phraseOverridesJson,
    colloquialCacheJson,
    deterministicRulesJson,
    safeS2tTableJson,
    modelRunner: modelRunner ?? null,
  });

  return new CantoneseTransliterationPipeline({
    g2pTrie,
    syllableMapper,
    preprocessor,
  });
}
