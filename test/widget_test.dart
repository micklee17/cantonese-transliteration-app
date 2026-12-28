import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/g2p_trie.dart';
import 'package:cantonese_transliteration_app/core/engine/hybrid_cantonese_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/local_cantonese_model_runner.dart';
import 'package:cantonese_transliteration_app/core/engine/syllable_mapper.dart';
import 'package:cantonese_transliteration_app/core/engine/transliteration_pipeline.dart';
import 'package:cantonese_transliteration_app/main.dart';
import 'package:cantonese_transliteration_app/services/tts_service.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

class _FakeTtsService implements CantoneseTtsService {
  final ValueNotifier<String?> _activeText = ValueNotifier<String?>(null);
  final ValueNotifier<double> _speechRate = ValueNotifier<double>(0.45);
  final List<String> spokenTexts = <String>[];

  @override
  ValueListenable<String?> get activeText => _activeText;

  @override
  ValueListenable<double> get speechRate => _speechRate;

  @override
  bool get isCantoneseVoiceAvailable => true;

  @override
  Future<void> initialize() async {}

  @override
  Future<void> speak(String text) async {
    spokenTexts.add(text);
    _activeText.value = text;
  }

  @override
  Future<void> stop() async {
    _activeText.value = null;
  }

  @override
  Future<void> setSpeechRate(double rate) async {
    _speechRate.value = rate;
  }

  @override
  Future<void> dispose() async {
    _activeText.dispose();
    _speechRate.dispose();
  }
}

class _DelayedModelRunner implements LocalCantoneseModelRunner {
  @override
  Future<String?> rewrite(String input) async {
    if (input == '這句走本地模型') {
      return '呢句行本地模型';
    }
    return null;
  }
}

void main() {
  late String trieContent;
  late String overridesJson;
  late String cacheJson;
  late String mappingJson;
  late CantoneseTransliterationPipeline pipeline;

  setUpAll(() {
    trieContent = File('assets/data/trie.txt').readAsStringSync();
    overridesJson = File('assets/data/phrase_overrides.json').readAsStringSync();
    cacheJson = File('assets/data/colloquial_cache.json').readAsStringSync();
    mappingJson =
        File('assets/data/jyutping_to_mandarin_pinyin.json').readAsStringSync();

    final trie = CantoneseG2pTrie.fromData(
      trieContent: trieContent,
      phraseOverridesJson: overridesJson,
    );
    final mapper = JyutpingToMandarinPinyinMapper.fromJsonString(mappingJson);
    final preprocessor = HybridCantonesePreprocessor.fromJsonStrings(
      phraseOverridesJson: overridesJson,
      colloquialCacheJson: cacheJson,
    );
    pipeline = CantoneseTransliterationPipeline(
      g2pTrie: trie,
      syllableMapper: mapper,
      preprocessor: preprocessor,
    );
  });

  testWidgets('Minimal input screen starts clean, renders Ruby, and plays TTS',
      (WidgetTester tester) async {
    final fakeTts = _FakeTtsService();

    await tester.pumpWidget(
      CantoneseTransliterationApp(
        pipelineOverride: pipeline,
        ttsOverride: fakeTts,
      ),
    );
    await tester.pumpAndSettle();

    // Top switcher tabs present
    expect(find.text('輸入'), findsOneWidget);
    expect(find.text('掃描'), findsOneWidget);

    // No sample phrase chips or verbose hints
    expect(find.byType(ActionChip), findsNothing);
    expect(find.text('乾炒牛河'), findsNothing);
    expect(find.text('高速快取模式（未載入離線模型）'), findsNothing);

    // Entering text updates Ruby transliteration immediately
    await tester.enterText(find.byType(TextField), '聽完的人 請你扮傻');
    await tester.pump();
    expect(find.text('ting yun di yan cing nei ban so'), findsOneWidget);

    // Tapping speak icon speaks full sentence in Cantonese
    final speakButton = find.byIcon(Icons.volume_up_rounded);
    await tester.ensureVisible(speakButton);
    await tester.pumpAndSettle();
    await tester.tap(speakButton);
    await tester.pump();
    expect(fakeTts.spokenTexts, contains('聽完的人 請你扮傻'));

    // Tapping clear icon empties input and hides output card
    await tester.tap(find.byIcon(Icons.close_rounded));
    await tester.pump();
    expect(find.text('ting yun di yan cing nei ban so'), findsNothing);

    // Flush debounce timer cleanly before disposal
    await tester.pump(const Duration(milliseconds: 350));
  });

  testWidgets(
      'Colloquial switch rewrites written Chinese immediately and toggles back',
      (WidgetTester tester) async {
    final fakeTts = _FakeTtsService();

    await tester.pumpWidget(
      CantoneseTransliterationApp(
        pipelineOverride: pipeline,
        ttsOverride: fakeTts,
      ),
    );
    await tester.pumpAndSettle();

    // Switch is ON by default with concise label
    expect(find.text('粵語口語'), findsOneWidget);
    final switchWidget = tester.widget<Switch>(find.byType(Switch));
    expect(switchWidget.value, isTrue);

    // Enter Simplified written Chinese -> immediate L1 rewrite to 呢個幾多錢
    await tester.enterText(find.byType(TextField), '这个多少钱');
    await tester.pump();

    final expectedColloquialPinyin =
        pipeline.transliterateSync('呢個幾多錢').formattedPronunciation();
    final expectedLiteralPinyin = pipeline
        .transliterateSync('这个多少钱', enablePreprocessing: false)
        .formattedPronunciation();

    expect(find.byKey(const Key('colloquial_rewrite_text')), findsOneWidget);
    expect(find.text('呢個幾多錢'), findsOneWidget);
    expect(find.text(expectedColloquialPinyin), findsOneWidget);

    // Tapping speak icon speaks the rewritten colloquial Cantonese
    final speakButton = find.byIcon(Icons.volume_up_rounded);
    await tester.ensureVisible(speakButton);
    await tester.pumpAndSettle();
    await tester.tap(speakButton);
    await tester.pump();
    expect(fakeTts.spokenTexts.last, '呢個幾多錢');

    // Toggle switch OFF -> reverts immediately to literal transliteration
    await tester.ensureVisible(find.byType(Switch));
    await tester.pumpAndSettle();
    await tester.tap(find.byType(Switch));
    await tester.pump();
    expect(find.byKey(const Key('colloquial_rewrite_text')), findsNothing);
    expect(find.text(expectedLiteralPinyin), findsOneWidget);

    // Toggle switch back ON -> colloquial rewrite returns immediately
    await tester.ensureVisible(find.byType(Switch));
    await tester.pumpAndSettle();
    await tester.tap(find.byType(Switch));
    await tester.pump();
    expect(find.byKey(const Key('colloquial_rewrite_text')), findsOneWidget);
    expect(find.text('呢個幾多錢'), findsOneWidget);

    await tester.pump(const Duration(milliseconds: 350));
  });

  testWidgets('Debounced async L2 model hook updates UI after 280ms',
      (WidgetTester tester) async {
    final fakeTts = _FakeTtsService();
    final l2Pipeline = CantoneseTransliterationPipeline(
      g2pTrie: pipeline.g2pTrie,
      syllableMapper: pipeline.syllableMapper,
      preprocessor: HybridCantonesePreprocessor.fromJsonStrings(
        phraseOverridesJson: overridesJson,
        colloquialCacheJson: cacheJson,
        modelRunner: _DelayedModelRunner(),
      ),
    );

    await tester.pumpWidget(
      CantoneseTransliterationApp(
        pipelineOverride: l2Pipeline,
        ttsOverride: fakeTts,
      ),
    );
    await tester.pumpAndSettle();

    // Green ready indicator dot is shown for active neural runner
    expect(find.byKey(const Key('l2_status_ready_dot')), findsOneWidget);

    await tester.enterText(find.byType(TextField), '這句走本地模型');
    await tester.pump();

    // Before debounce fires, rewrite is not yet present
    expect(find.byKey(const Key('colloquial_rewrite_text')), findsNothing);

    // After 300ms debounce, async L2 rewrite updates the UI
    await tester.pump(const Duration(milliseconds: 300));
    await tester.pump();
    expect(find.byKey(const Key('colloquial_rewrite_text')), findsOneWidget);
    expect(find.text('呢句行本地模型'), findsOneWidget);
  });
}
