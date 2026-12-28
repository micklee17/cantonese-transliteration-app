import 'dart:convert';
import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/g2p_trie.dart';
import 'package:cantonese_transliteration_app/core/engine/hybrid_cantonese_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/local_cantonese_model_runner.dart';
import 'package:cantonese_transliteration_app/core/engine/syllable_mapper.dart';
import 'package:cantonese_transliteration_app/core/engine/transliteration_pipeline.dart';
import 'package:flutter_test/flutter_test.dart';

class _SpyModelRunner implements LocalCantoneseModelRunner {
  _SpyModelRunner(this._handler);

  final Future<String?> Function(String input) _handler;
  final List<String> calls = <String>[];

  @override
  Future<String?> rewrite(String input) {
    calls.add(input);
    return _handler(input);
  }
}

bool _isCjkRune(int cp) {
  return (cp >= 0x3400 && cp <= 0x4DBF) ||
      (cp >= 0x4E00 && cp <= 0x9FFF) ||
      (cp >= 0xF900 && cp <= 0xFAFF) ||
      (cp >= 0x20000 && cp <= 0x2CEAF);
}

void main() {
  late String trieContent;
  late String overridesJson;
  late String cacheJson;
  late String mappingJson;
  late HybridCantonesePreprocessor preprocessor;
  late CantoneseTransliterationPipeline pipeline;

  setUpAll(() {
    trieContent = File('assets/data/trie.txt').readAsStringSync();
    overridesJson = File('assets/data/phrase_overrides.json').readAsStringSync();
    cacheJson = File('assets/data/colloquial_cache.json').readAsStringSync();
    mappingJson =
        File('assets/data/jyutping_to_mandarin_pinyin.json').readAsStringSync();

    preprocessor = HybridCantonesePreprocessor.fromJsonStrings(
      phraseOverridesJson: overridesJson,
      colloquialCacheJson: cacheJson,
    );
    pipeline = CantoneseTransliterationPipeline(
      g2pTrie: CantoneseG2pTrie.fromData(
        trieContent: trieContent,
        phraseOverridesJson: overridesJson,
      ),
      syllableMapper: JyutpingToMandarinPinyinMapper.fromJsonString(mappingJson),
      preprocessor: preprocessor,
    );
  });

  group('Normalization & L0 Whitelist Guard', () {
    test('trims whitespace and normalizes full/halfwidth symbols', () {
      expect(preprocessor.preprocessSync('  这个多少钱  '), '呢個幾多錢');
      expect(preprocessor.preprocessSync('　乾炒牛河　＄６８　'), '乾炒牛河 \$68');
      expect(
        preprocessor.preprocessSync('不要辣, 帮我打包!'),
        '唔要辣，幫我拎走!',
      );
    });

    test('preserves whitelisted dishes, drinks, MTR stations, and landmarks',
        () async {
      final spy = _SpyModelRunner((input) async => '不應改寫');
      final guarded = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: spy,
      );

      const protectedSamples = <String>[
        '乾炒牛河',
        '凍檸茶',
        '鮮蝦雲吞麵',
        '鰂魚涌',
        '油麻地',
        '尖沙咀',
        '太平山頂',
        '乾炒牛河 \$68',
        '1. 凍檸茶 (+\$3)',
        'A1 鮮蝦雲吞麵 HK\$52',
        '燒鵝飯 (例) \$65',
      ];

      for (final sample in protectedSamples) {
        final outcome = await guarded.preprocessDetailed(sample);
        expect(
          outcome.stage,
          PreprocessStage.whitelist,
          reason: '"$sample" must be protected by L0 whitelist',
        );
        expect(outcome.text, sample);
      }
      expect(spy.calls, isEmpty);
    });
  });

  group('L0 Pure Cantonese Guard & Mixed-Sentence Anti-False-Positive', () {
    test('passes through pure Cantonese sentences without calling L2',
        () async {
      final spy = _SpyModelRunner((input) async => '不應改寫');
      final guarded = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: spy,
      );

      const pureCantonese = <String>[
        '佢喺度睇緊書',
        '唔該幫我攞啲紙巾',
        '點解佢冇嚟㗎',
        '呢間餐廳好唔好食喎',
        '搵唔搵到啱嘅嘢咩',
        '唔該幫我截架的士',
      ];

      for (final sentence in pureCantonese) {
        final outcome = await guarded.preprocessDetailed(sentence);
        expect(
          outcome.stage,
          PreprocessStage.pureCantonese,
          reason: '"$sentence" should be recognized as pure Cantonese',
        );
        expect(outcome.text, sentence);
      }
      expect(spy.calls, isEmpty);
    });

    test('does NOT prematurely intercept mixed written+colloquial sentences',
        () async {
      // Mixed sentences present in L1 cache should rewrite via L1 rather than L0
      final mixedHit1 = preprocessor.preprocessDetailedSync('佢在這裡睇書');
      expect(mixedHit1.stage, PreprocessStage.colloquialCache);
      expect(mixedHit1.text, '佢喺度睇書');

      final mixedHit2 = preprocessor.preprocessDetailedSync('佢買了啲嘢');
      expect(mixedHit2.stage, PreprocessStage.colloquialCache);
      expect(mixedHit2.text, '佢買咗啲嘢');

      final mixedHit3 = preprocessor.preprocessDetailedSync('唔该，这个多少钱');
      expect(mixedHit3.stage, PreprocessStage.colloquialCache);
      expect(mixedHit3.text, '唔該，呢個幾多錢');

      // Mixed sentences absent from L1 must reach L2 instead of being stopped at L0
      final spy = _SpyModelRunner((input) async => '我想睇下餐牌');
      final withL2 = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: spy,
      );

      final missed1 = await withL2.preprocessDetailed('我想睇一下的菜單');
      expect(missed1.stage, PreprocessStage.localModel);
      expect(missed1.text, '我想睇下餐牌');

      final missed2 = await withL2.preprocessDetailed('佢睇緊什麼');
      expect(missed2.stage, PreprocessStage.localModel);
      expect(spy.calls, <String>['我想睇一下的菜單', '佢睇緊什麼']);
    });
  });

  group('L1 High-Frequency Colloquial Cache', () {
    test('hits both Simplified and Traditional keys and preserves trailing punct',
        () {
      expect(preprocessor.preprocessSync('这个多少钱'), '呢個幾多錢');
      expect(preprocessor.preprocessSync('這個多少錢'), '呢個幾多錢');
      expect(preprocessor.preprocessSync('这个多少钱？'), '呢個幾多錢？');

      expect(preprocessor.preprocessSync('不要辣，帮我打包'), '唔要辣，幫我拎走');
      expect(preprocessor.preprocessSync('不要辣，幫我打包'), '唔要辣，幫我拎走');
      expect(preprocessor.preprocessSync('不要辣，帮我打包！'), '唔要辣，幫我拎走！');

      expect(preprocessor.preprocessSync('请问洗手间在哪里'), '請問廁所喺邊度');
      expect(preprocessor.preprocessSync('請問洗手間在哪裡'), '請問廁所喺邊度');
    });
  });

  group('L2 LocalCantoneseModelRunner & Safety Guards', () {
    test('falls back safely on null, empty, >1.8x expansion, and exceptions',
        () async {
      // Null runner (default NoOpModelRunner)
      final noopOutcome = await preprocessor.preprocessDetailed('這句不在快取裡面');
      expect(noopOutcome.stage, PreprocessStage.passthrough);
      expect(noopOutcome.text, '這句不在快取裡面');

      // Valid rewrite
      final validPreprocessor = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: _SpyModelRunner((_) async => '呢句唔喺快取度'),
      );
      final validOutcome = await validPreprocessor.preprocessDetailed('這句不在快取裡面');
      expect(validOutcome.stage, PreprocessStage.localModel);
      expect(validOutcome.text, '呢句唔喺快取度');

      // Empty / whitespace output -> fallback
      final emptyPreprocessor = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: _SpyModelRunner((_) async => '   '),
      );
      final emptyOutcome = await emptyPreprocessor.preprocessDetailed('這句不在快取裡面');
      expect(emptyOutcome.stage, PreprocessStage.passthrough);
      expect(emptyOutcome.text, '這句不在快取裡面');

      // > 1.8x length explosion -> fallback
      final longPreprocessor = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: _SpyModelRunner((input) async => '$input$input'),
      );
      final longOutcome = await longPreprocessor.preprocessDetailed('這句不在快取裡面');
      expect(longOutcome.stage, PreprocessStage.passthrough);
      expect(longOutcome.text, '這句不在快取裡面');

      // Runner exception -> fallback
      final throwingPreprocessor = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: _SpyModelRunner((_) async => throw StateError('boom')),
      );
      final errOutcome =
          await throwingPreprocessor.preprocessDetailed('這句不在快取裡面');
      expect(errOutcome.stage, PreprocessStage.passthrough);
      expect(errOutcome.text, '這句不在快取裡面');
    });

    test('protects whitelisted line in multi-line input before invoking L2',
        () async {
      final spy = _SpyModelRunner((input) async => '幫我執下間房');
      final multi = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: spy,
      );

      final result = await multi.preprocessDetailed('乾炒牛河\n這句需要本地模型改寫');
      expect(result.text, '乾炒牛河\n幫我執下間房');
      expect(spy.calls, <String>['這句需要本地模型改寫']);
    });
  });

  group('Pipeline Integration & Asset Integrity', () {
    test('respects enablePreprocessing toggle in CantoneseTransliterationPipeline',
        () {
      final colloquial =
          pipeline.transliterateSync('这个多少钱', enablePreprocessing: true);
      expect(colloquial.sourceText, '这个多少钱');
      expect(colloquial.processedText, '呢個幾多錢');
      expect(
        colloquial.formattedPronunciation(),
        pipeline.transliterateSync('呢個幾多錢').formattedPronunciation(),
      );

      final literal =
          pipeline.transliterateSync('这个多少钱', enablePreprocessing: false);
      expect(literal.sourceText, '这个多少钱');
      expect(literal.processedText, '这个多少钱');
      expect(
        literal.formattedPronunciation(),
        isNot(colloquial.formattedPronunciation()),
      );
    });

    test('meets asset counts, trie coverage, and L0/L1 non-interference', () {
      final overrides = jsonDecode(overridesJson) as Map<String, dynamic>;
      final cache = jsonDecode(cacheJson) as Map<String, dynamic>;

      expect(overrides.length, greaterThanOrEqualTo(300));
      expect(cache.length, inInclusiveRange(1000, 1500));

      final pureTrie = CantoneseG2pTrie.fromData(trieContent: trieContent);
      cache.forEach((key, value) {
        final target = value as String;
        for (final match in pureTrie.convert(target)) {
          final cp = match.character.runes.first;
          if (_isCjkRune(cp)) {
            expect(
              match.jyutping,
              isNotNull,
              reason:
                  'Unmatched CJK "${match.character}" in "$target" (key: "$key")',
            );
          }
        }
        final outcome = preprocessor.preprocessDetailedSync(key);
        expect(
          outcome.stage,
          PreprocessStage.colloquialCache,
          reason: 'Key "$key" was intercepted by ${outcome.stage}',
        );
        expect(outcome.text, target);
      });
    });
  });
}
