import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/g2p_trie.dart';
import 'package:cantonese_transliteration_app/core/engine/syllable_mapper.dart';
import 'package:cantonese_transliteration_app/core/engine/text_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/transliteration_pipeline.dart';
import 'package:cantonese_transliteration_app/core/models/transliteration_mode.dart';
import 'package:flutter_test/flutter_test.dart';

class _MockColloquialPreprocessor implements TextPreprocessor {
  @override
  Future<String> preprocess(String input) async => preprocessSync(input);

  @override
  String preprocessSync(String input) =>
      input.replaceAll('這個多少錢', '呢個幾多錢');
}

void main() {
  late CantoneseTransliterationPipeline pipeline;

  setUpAll(() {
    final trieData = File('assets/data/trie.txt').readAsStringSync();
    final overridesJson =
        File('assets/data/phrase_overrides.json').readAsStringSync();
    final mappingJson =
        File('assets/data/jyutping_to_mandarin_pinyin.json').readAsStringSync();

    final trie = CantoneseG2pTrie.fromData(
      trieContent: trieData,
      phraseOverridesJson: overridesJson,
    );
    final mapper = JyutpingToMandarinPinyinMapper.fromJsonString(mappingJson);
    pipeline = CantoneseTransliterationPipeline(
      g2pTrie: trie,
      syllableMapper: mapper,
    );
  });

  group('Static syllable mapping coverage', () {
    test('contains more than 600 legal toneless Cantonese syllables', () {
      expect(pipeline.syllableMapper.syllableCount, greaterThan(600));
    });

    test('handles entering-tone codas (-p/-t/-k) consistently', () {
      final mapper = pipeline.syllableMapper;
      expect(mapper.mapJyutping('bat1'), 'ba');
      expect(mapper.mapJyutping('bat'), 'ba');
      expect(mapper.mapJyutping('sat1'), 'sa');
      expect(mapper.mapJyutping('sat6'), 'sa');
      expect(mapper.mapJyutping('dik1'), 'di');
      expect(mapper.mapJyutping('sik6'), 'si');
      expect(mapper.mapJyutping('mat6'), 'ma');
      expect(mapper.mapJyutping('sap6'), 'sa');
      expect(mapper.mapJyutping('gwok3'), 'guo');
      expect(mapper.mapJyutping('jyut6'), 'yu');
    });
  });

  group('Core specification examples (Traditional & Simplified)', () {
    test('transliterates "聽完的人 請你扮傻" accurately', () {
      final trad = pipeline.transliterateSync('聽完的人 請你扮傻');
      expect(
        trad.formattedPronunciation(),
        'ting yun di yan cing nei ban so',
      );

      final simp = pipeline.transliterateSync('听完的人 请你扮傻');
      expect(
        simp.formattedPronunciation(),
        'ting yun di yan cing nei ban so',
      );
    });

    test('transliterates common Hong Kong restaurant menu items accurately', () {
      // 乾炒牛河 (Traditional & Simplified)
      expect(
        pipeline.transliterateSync('乾炒牛河').formattedPronunciation(),
        'gon cao ngao ho',
      );
      expect(
        pipeline.transliterateSync('干炒牛河').formattedPronunciation(),
        'gon cao ngao ho',
      );

      // 凍檸茶 (Traditional & Simplified)
      expect(
        pipeline.transliterateSync('凍檸茶').formattedPronunciation(),
        'dong ning ca',
      );
      expect(
        pipeline.transliterateSync('冻柠茶').formattedPronunciation(),
        'dong ning ca',
      );

      // 鮮蝦雲吞麵 (Traditional & Simplified)
      expect(
        pipeline.transliterateSync('鮮蝦雲吞麵').formattedPronunciation(),
        'sin ha wan tan min',
      );
      expect(
        pipeline.transliterateSync('鲜虾云吞面').formattedPronunciation(),
        'sin ha wan tan min',
      );

      // Other high-frequency dining phrases
      expect(
        pipeline.transliterateSync('絲襪奶茶').formattedPronunciation(),
        'si ma nai ca',
      );
      expect(
        pipeline.transliterateSync('叉燒包').formattedPronunciation(),
        'ca siu bao',
      );
      expect(
        pipeline.transliterateSync('菠蘿油').formattedPronunciation(),
        'bo lo yao',
      );
      expect(
        pipeline.transliterateSync('唔該埋單').formattedPronunciation(),
        'm goi mai dan',
      );
    });
  });

  group('Polyphone disambiguation via longest-match Trie', () {
    test('distinguishes 乾 in 乾炒牛河 (gon1) vs 乾坤 (kin4)', () {
      final beefHo = pipeline.transliterateSync('乾炒牛河');
      final universe = pipeline.transliterateSync('乾坤');

      expect(beefHo.tokens.first.jyutping, 'gon1');
      expect(beefHo.tokens.first.mandarinPinyin, 'gon');

      expect(universe.tokens.first.jyutping, 'kin4');
      expect(universe.tokens.first.mandarinPinyin, 'kin');
      expect(universe.formattedPronunciation(), 'kin kun');
    });

    test('distinguishes 行 in 行街 (haang4) vs 銀行 (hong4)', () {
      final walk = pipeline.transliterateSync('行街');
      final bank = pipeline.transliterateSync('銀行');

      expect(walk.tokens[0].jyutping, 'haang4');
      expect(walk.tokens[0].mandarinPinyin, 'hang');

      expect(bank.tokens[1].jyutping, 'hong4');
      expect(bank.tokens[1].mandarinPinyin, 'hong');
    });

    test('distinguishes 樂 in 音樂 (ngok6) vs 快樂 (lok6)', () {
      final music = pipeline.transliterateSync('音樂');
      final happy = pipeline.transliterateSync('快樂');

      expect(music.tokens[1].jyutping, 'ngok6');
      expect(music.tokens[1].mandarinPinyin, 'ngo');

      expect(happy.tokens[1].jyutping, 'lok6');
      expect(happy.tokens[1].mandarinPinyin, 'lo');
    });

    test('distinguishes 長 in 成長 (zoeng2) vs 長短 (coeng4)', () {
      final grow = pipeline.transliterateSync('成長');
      final length = pipeline.transliterateSync('長短');

      expect(grow.tokens[1].jyutping, 'zoeng2');
      expect(length.tokens[0].jyutping, 'coeng4');
    });

    test('distinguishes 校 in 學校 (haau6) vs 校對 (gaau3)', () {
      final school = pipeline.transliterateSync('學校');
      final proofread = pipeline.transliterateSync('校對');

      expect(school.tokens[1].jyutping, 'haau6');
      expect(proofread.tokens[0].jyutping, 'gaau3');
    });
  });

  group('Mixed text alignment and V2 extensibility', () {
    test('preserves punctuation, prices, and whitespace with per-char alignment',
        () {
      final result = pipeline.transliterateSync('乾炒牛河 \$68！');
      expect(result.tokens.length, 9);
      expect(result.tokens[0].character, '乾');
      expect(result.tokens[0].isCjk, isTrue);
      expect(result.tokens[4].character, ' ');
      expect(result.tokens[4].isCjk, isFalse);
      expect(result.tokens[5].character, '\$');
      expect(result.tokens[5].isCjk, isFalse);
      expect(result.formattedPronunciation(), 'gon cao ngao ho');
    });

    test('supports Jyutping output mode for V2 toggle', () {
      final result = pipeline.transliterateSync('乾炒牛河');
      expect(
        result.formattedPronunciation(mode: TransliterationMode.jyutping),
        'gon1 caau2 ngau4 ho4',
      );
    });

    test('supports injected TextPreprocessor for V2 colloquial Cantonese rewrite',
        () async {
      final v2Pipeline = CantoneseTransliterationPipeline(
        g2pTrie: pipeline.g2pTrie,
        syllableMapper: pipeline.syllableMapper,
        preprocessor: _MockColloquialPreprocessor(),
      );

      final result = await v2Pipeline.transliterate('這個多少錢');
      expect(result.sourceText, '這個多少錢');
      expect(result.processedText, '呢個幾多錢');
      expect(result.tokens.length, 5);
      expect(result.formattedPronunciation(), isNotEmpty);
    });
  });
}
