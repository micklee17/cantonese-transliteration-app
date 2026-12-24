import 'dart:convert';
import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/hybrid_cantonese_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/local_cantonese_model_runner.dart';
import 'package:cantonese_transliteration_app/core/engine/v2_2_deterministic_rules.dart';
import 'package:flutter_test/flutter_test.dart';

class _SpyRunner implements LocalCantoneseModelRunner {
  _SpyRunner(this._fn);

  final Future<String?> Function(String input) _fn;
  final List<String> calls = <String>[];

  @override
  Future<String?> rewrite(String input) {
    calls.add(input);
    return _fn(input);
  }
}

void main() {
  late String overridesJson;
  late String cacheJson;
  late String rulesJson;
  late String safeS2tJson;
  late V22DeterministicRules rules;
  late SafeS2tConverter safeS2t;
  late Map<String, dynamic> golden;

  setUpAll(() {
    overridesJson = File('assets/data/phrase_overrides.json').readAsStringSync();
    cacheJson = File('assets/data/colloquial_cache.json').readAsStringSync();
    rulesJson =
        File('assets/data/l1_l2_deterministic_rules.json').readAsStringSync();
    safeS2tJson = File('assets/data/safe_s2t_table.json').readAsStringSync();
    rules = V22DeterministicRules.fromJsonString(rulesJson);
    safeS2t = SafeS2tConverter.fromJsonString(safeS2tJson, rules: rules);
    golden = jsonDecode(
      File('test/fixtures/t5gemma2_tokenizer_golden.json').readAsStringSync(),
    ) as Map<String, dynamic>;
  });

  group('SafeS2tConverter', () {
    test('converts Simplified Chinese while safeguarding HK homographs & phrases',
        () {
      // Standard Simplified -> HK Traditional
      expect(safeS2t.convert('请问洗手间在哪里'), '請問洗手間在哪裡');
      expect(safeS2t.convert('鲜虾云吞面和乾炒牛河'), '鮮蝦雲吞麵和乾炒牛河');
      expect(safeS2t.convert('头发很长，后面有人'), '頭髮很長，後面有人');

      // HK protected characters (糍/凄/秘/背, 晒/着/台)
      expect(safeS2t.convert('糍粑好凄凉，秘密背包'), '糍粑好淒涼，秘密背包');
      expect(safeS2t.convert('唔該晒，試着講，月台等'), '唔該晒，試着講，月台等');

      // HK safeguarded phrases (東涌/鰂魚涌/樓面/萬里/皮帶扣)
      expect(safeS2t.convert('东涌去楼面'), '東涌去樓面');
      expect(safeS2t.convert('東涌去鰂魚涌'), '東涌去鰂魚涌');
      expect(safeS2t.convert('全体楼面'), '全體樓面');
      expect(safeS2t.convert('全體樓面'), '全體樓面');
      expect(safeS2t.convert('万里长城'), '萬里長城');
      expect(safeS2t.convert('萬里長城'), '萬里長城');
      expect(safeS2t.convert('皮带扣'), '皮帶扣');
      expect(safeS2t.convert('皮帶扣'), '皮帶扣');
      expect(safeS2t.convert('托盤'), '托盤');
      expect(safeS2t.convert('了解'), '了解');
    });
  });

  group('L1 HK Lexical Postguard', () {
    test('applies safe HK lexical replacements deterministically', () {
      expect(rules.applyL1HkLexicalPostguard('服務員，買單'), '唔該，埋單');
      expect(rules.applyL1HkLexicalPostguard('我想睇菜單'), '我想睇餐牌');
      expect(rules.applyL1HkLexicalPostguard('幫我打包兩勺米飯'), '幫我拎走兩羹白飯');
      expect(rules.applyL1HkLexicalPostguard('洗髮水同背包'), '洗頭水同背囊');
    });
  });

  group('PolarityGuard', () {
    test('blocks polarity, directional, temporal, trade, and existence flips',
        () {
      expect(
        rules.polarityGuard.checkFlip('左轉', '右轉', safeS2t: safeS2t),
        'side_flip(left->right)',
      );
      expect(
        rules.polarityGuard.checkFlip('從左邊過去', '從右邊過去', safeS2t: safeS2t),
        'side_flip(left->right)',
      );
      expect(
        rules.polarityGuard.checkFlip('右轉', '左轉', safeS2t: safeS2t),
        'side_flip(right->left)',
      );
      expect(
        rules.polarityGuard.checkFlip('關門', '開門', safeS2t: safeS2t),
        'open_close_flip(close->open)',
      );
      expect(
        rules.polarityGuard
            .checkFlip('你們這裡什麼時候關門', '你哋呢度幾時開門', safeS2t: safeS2t),
        'open_close_flip(close->open)',
      );
      expect(
        rules.polarityGuard.checkFlip('開燈', '熄燈', safeS2t: safeS2t),
        'open_close_flip(open->close)',
      );
      expect(
        rules.polarityGuard
            .checkFlip('昨晚睡得不好，今天很累', '朝晚瞓得唔好，今日好累', safeS2t: safeS2t),
        'temporal_flip(past->future_or_morning)',
      );
      expect(
        rules.polarityGuard
            .checkFlip('前面車站上車吧', '前面車站落車啦', safeS2t: safeS2t),
        'direction_flip(up->down)',
      );
      expect(
        rules.polarityGuard.checkFlip('我要買這本書', '我要賣呢本書', safeS2t: safeS2t),
        'trade_flip(buy->sell)',
      );
      expect(
        rules.polarityGuard.checkFlip('我沒有現金', '我有現金', safeS2t: safeS2t),
        'existence_flip(neg_dropped)',
      );
    });

    test('allows valid non-flipping rewrites & neutral compounds', () {
      expect(
        rules.polarityGuard
            .checkFlip('你們這裡什麼時候關門', '你哋呢度幾點收工', safeS2t: safeS2t),
        isNull,
      );
      expect(
        rules.polarityGuard
            .checkFlip('昨晚睡得不好，今天很累', '尋晚瞓得唔好，今日好攰', safeS2t: safeS2t),
        isNull,
      );
      expect(
        rules.polarityGuard.checkFlip('外賣到了', '外賣到咗', safeS2t: safeS2t),
        isNull,
      );
      expect(
        rules.polarityGuard.checkFlip('請問有關係嗎', '請問有關呀', safeS2t: safeS2t),
        isNull,
      );
      expect(
        rules.polarityGuard.checkFlip('大約十點左右', '大約十點左右', safeS2t: safeS2t),
        isNull,
      );
    });

    test('has 0 false positives across all 65 eval_mini golden references', () {
      final entries = golden['eval_mini'] as List<dynamic>;
      expect(entries.length, 65);

      for (final raw in entries) {
        final item = raw as Map<String, dynamic>;
        final id = item['id'] as String;
        final input = item['input'] as String;
        final reference = item['reference'] as String;

        expect(
          rules.polarityGuard.checkFlip(input, reference, safeS2t: safeS2t),
          isNull,
          reason: 'False positive on [$id] "$input" -> "$reference"',
        );

        final variants = item['acceptable_variants'] as List<dynamic>? ?? [];
        for (final v in variants) {
          final variant = v as String;
          expect(
            rules.polarityGuard.checkFlip(input, variant, safeS2t: safeS2t),
            isNull,
            reason: 'False positive on [$id] variant "$input" -> "$variant"',
          );
        }
      }
    });
  });

  group('HybridCantonesePreprocessor V2.2 integration', () {
    test('runs safe_s2t before L2 and applies postguard + polarity fallback',
        () async {
      // 1. Valid rewrite receives safe_s2t input and gets L1 HK postguard.
      final validSpy = _SpyRunner((_) async => '我想看下這份菜單');
      final validPrep = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        deterministicRulesJson: rulesJson,
        safeS2tTableJson: safeS2tJson,
        modelRunner: validSpy,
      );

      final ok = await validPrep.preprocessDetailed('我想看一下这份菜单');
      expect(validSpy.calls, <String>['我想看一下這份菜單']);
      expect(ok.stage, PreprocessStage.localModel);
      expect(ok.text, '我想看下這份餐牌');

      // 2. Polarity flip in L2 output triggers deterministic fallback.
      final flipPrep = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        deterministicRulesJson: rulesJson,
        safeS2tTableJson: safeS2tJson,
        modelRunner: _SpyRunner((_) async => '前面路口右轉就到'),
      );
      final flipped = await flipPrep.preprocessDetailed('前面路口左转就到了');
      expect(flipped.stage, PreprocessStage.passthrough);
      expect(flipped.text, '前面路口左轉就到了');

      // 3. Polarity flip on close -> open triggers safe fallback.
      final closeFlipPrep = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        deterministicRulesJson: rulesJson,
        safeS2tTableJson: safeS2tJson,
        modelRunner: _SpyRunner((_) async => '麻煩幫我開門'),
      );
      final closeFlipped = await closeFlipPrep.preprocessDetailed('麻煩幫我關門');
      expect(closeFlipped.stage, PreprocessStage.passthrough);
      expect(closeFlipped.text, '麻煩幫我關門');

      // 4. Too-short (< 0.5x) L2 output triggers fallback.
      final shortPrep = HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        deterministicRulesJson: rulesJson,
        safeS2tTableJson: safeS2tJson,
        modelRunner: _SpyRunner((_) async => '好'),
      );
      final tooShort = await shortPrep.preprocessDetailed('這句話不在快取裡面所以會進模型');
      expect(tooShort.stage, PreprocessStage.passthrough);
      expect(tooShort.text, '這句話不在快取裡面所以會進模型');
    });
  });
}
