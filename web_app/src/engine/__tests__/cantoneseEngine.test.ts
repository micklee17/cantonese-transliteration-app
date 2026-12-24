import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { CantoneseG2pTrie } from '../g2pTrie.ts';
import { HybridCantonesePreprocessor } from '../hybridPreprocessor.ts';
import { JyutpingToMandarinPinyinMapper } from '../syllableMapper.ts';
import { CantoneseTransliterationPipeline } from '../transliterationPipeline.ts';
import { formattedPronunciation } from '../types.ts';

const dataDir = path.resolve(process.cwd(), '..', 'assets', 'data');
const read = (name: string) => fs.readFileSync(path.join(dataDir, name), 'utf-8');

const trie = CantoneseG2pTrie.fromData(read('trie.txt'), read('phrase_overrides.json'));
const mapper = JyutpingToMandarinPinyinMapper.fromJsonString(read('jyutping_to_mandarin_pinyin.json'));
const preprocessor = HybridCantonesePreprocessor.fromJsonStrings({
  phraseOverridesJson: read('phrase_overrides.json'),
  colloquialCacheJson: read('colloquial_cache.json'),
  deterministicRulesJson: read('l1_l2_deterministic_rules.json'),
  safeS2tTableJson: read('safe_s2t_table.json'),
});
const pipeline = new CantoneseTransliterationPipeline({
  g2pTrie: trie,
  syllableMapper: mapper,
  preprocessor,
});

describe('Cantonese Transliteration Engine parity', () => {
  it('covers >600 legal toneless Cantonese syllables', () => {
    expect(mapper.syllableCount).toBeGreaterThan(600);
  });

  it('maps entering-tone codas (-p/-t/-k) consistently', () => {
    expect(mapper.mapJyutping('bat1')).toBe('ba');
    expect(mapper.mapJyutping('bat')).toBe('ba');
    expect(mapper.mapJyutping('sat6')).toBe('sa');
    expect(mapper.mapJyutping('dik1')).toBe('di');
    expect(mapper.mapJyutping('sik6')).toBe('si');
    expect(mapper.mapJyutping('gwok3')).toBe('guo');
    expect(mapper.mapJyutping('jyut6')).toBe('yu');
  });

  it('matches core specification phrases in Traditional and Simplified', () => {
    expect(formattedPronunciation(pipeline.transliterateSync('聽完的人 請你扮傻', false))).toBe(
      'ting yun di yan cing nei ban so',
    );
    expect(formattedPronunciation(pipeline.transliterateSync('听完的人 请你扮傻', false))).toBe(
      'ting yun di yan cing nei ban so',
    );
    expect(formattedPronunciation(pipeline.transliterateSync('乾炒牛河'))).toBe('gon cao ngao ho');
    expect(formattedPronunciation(pipeline.transliterateSync('干炒牛河'))).toBe('gon cao ngao ho');
    expect(formattedPronunciation(pipeline.transliterateSync('凍檸茶'))).toBe('dong ning ca');
    expect(formattedPronunciation(pipeline.transliterateSync('冻柠茶'))).toBe('dong ning ca');
    expect(formattedPronunciation(pipeline.transliterateSync('鮮蝦雲吞麵'))).toBe('sin ha wan tan min');
    expect(formattedPronunciation(pipeline.transliterateSync('鲜虾云吞面'))).toBe('sin ha wan tan min');
    expect(formattedPronunciation(pipeline.transliterateSync('絲襪奶茶'))).toBe('si ma nai ca');
    expect(formattedPronunciation(pipeline.transliterateSync('叉燒包'))).toBe('ca siu bao');
    expect(formattedPronunciation(pipeline.transliterateSync('菠蘿油'))).toBe('bo lo yao');
  });

  it('runs L0 whitelist / pure Cantonese guards and L1 colloquial cache', () => {
    expect(preprocessor.isWhitelisted('楊枝甘露')).toBe(true);
    expect(preprocessor.isPureCantonese('我頭先已經食咗飯喇，唔該晒。')).toBe(true);
    expect(preprocessor.isPureCantonese('我今天在這裡吃咗飯')).toBe(false);
    const hit = preprocessor.preprocessSync('這個多少錢');
    expect(hit.stage).toBe('colloquialCache');
    expect(hit.text).toBe('呢個幾多錢');
  });

  it('protects HK homographs in SafeS2t and catches polarity flips', () => {
    expect(preprocessor.safeS2t?.convert('唔該晒，試着下')).toBe('唔該晒，試着下');
    expect(preprocessor.safeS2t?.convert('东涌地铁站')).toBe('東涌地鐵站');
    expect(
      preprocessor.deterministicRules.polarityGuard.checkFlip(
        '請在下一個紅綠燈左轉。',
        '唔該喺下一個紅綠燈右轉。',
        preprocessor.safeS2t,
      ),
    ).toBe('side_flip(left->right)');
    expect(
      preprocessor.deterministicRules.polarityGuard.checkFlip(
        '不要辣，幫我打包',
        '唔要辣，幫我拎走',
        preprocessor.safeS2t,
      ),
    ).toBeNull();
  });

  it('handles CJK Extension B surrogate pairs cleanly', () => {
    const res = pipeline.transliterateSync('搭𨋢', false);
    expect(res.tokens.map((t) => t.character)).toEqual(['搭', '𨋢']);
    expect(res.tokens[1]?.isCjk).toBe(true);
  });
});
