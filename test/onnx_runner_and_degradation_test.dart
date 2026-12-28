import 'dart:async';
import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/g2p_trie.dart';
import 'package:cantonese_transliteration_app/core/engine/hybrid_cantonese_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/local_cantonese_model_runner.dart';
import 'package:cantonese_transliteration_app/core/engine/onnx_t5gemma2_model_runner.dart';
import 'package:cantonese_transliteration_app/core/engine/syllable_mapper.dart';
import 'package:cantonese_transliteration_app/core/engine/transliteration_pipeline.dart';
import 'package:cantonese_transliteration_app/main.dart';
import 'package:cantonese_transliteration_app/services/local_model_manager.dart';
import 'package:cantonese_transliteration_app/services/tts_service.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

class _FakeTtsService implements CantoneseTtsService {
  final ValueNotifier<String?> _activeText = ValueNotifier<String?>(null);
  final ValueNotifier<double> _speechRate = ValueNotifier<double>(0.45);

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

class _StatefulMockRunner implements StatefulLocalModelRunner {
  _StatefulMockRunner({
    required LocalModelStatus initialStatus,
    required this.handler,
  }) : _currentStatus = initialStatus;

  LocalModelStatus _currentStatus;
  final StreamController<LocalModelStatus> _statusController =
      StreamController<LocalModelStatus>.broadcast();

  final Future<String?> Function(String input) handler;
  bool disposed = false;

  @override
  LocalModelStatus get currentStatus => _currentStatus;

  @override
  Stream<LocalModelStatus> get statusStream => _statusController.stream;

  void setStatus(LocalModelStatus next) {
    _currentStatus = next;
    if (!_statusController.isClosed) {
      _statusController.add(next);
    }
  }

  @override
  String? get lastError => null;

  @override
  Future<String?> rewrite(String input) => handler(input);

  @override
  Future<void> dispose() async {
    disposed = true;
    await _statusController.close();
  }
}

void main() {
  late String trieContent;
  late String overridesJson;
  late String cacheJson;
  late String mappingJson;
  late String rulesJson;
  late String safeS2tJson;
  late CantoneseG2pTrie trie;
  late JyutpingToMandarinPinyinMapper mapper;

  setUpAll(() {
    trieContent = File('assets/data/trie.txt').readAsStringSync();
    overridesJson = File('assets/data/phrase_overrides.json').readAsStringSync();
    cacheJson = File('assets/data/colloquial_cache.json').readAsStringSync();
    mappingJson =
        File('assets/data/jyutping_to_mandarin_pinyin.json').readAsStringSync();
    rulesJson =
        File('assets/data/l1_l2_deterministic_rules.json').readAsStringSync();
    safeS2tJson = File('assets/data/safe_s2t_table.json').readAsStringSync();

    trie = CantoneseG2pTrie.fromData(
      trieContent: trieContent,
      phraseOverridesJson: overridesJson,
    );
    mapper = JyutpingToMandarinPinyinMapper.fromJsonString(mappingJson);
  });

  group('ONNX decoding helpers', () {
    test('applyNoRepeatNgramMask blocks repeated 3-grams and handles short seqs',
        () {
      // Prefix length < 2 -> no masking.
      final shortLogits = <double>[1.0, 2.0, 3.0, 4.0];
      applyNoRepeatNgramMask(shortLogits, <int>[2], 3);
      expect(shortLogits, <double>[1.0, 2.0, 3.0, 4.0]);

      // Sequence ends with [10, 20]; earlier occurrences [10, 20, 1] and [10, 20, 3]
      // must mask tokens 1 and 3.
      final logits = <double>[5.0, 9.0, 4.0, 8.0, 2.0];
      applyNoRepeatNgramMask(logits, <int>[2, 10, 20, 1, 10, 20, 3, 10, 20], 3);
      expect(logits[0], 5.0);
      expect(logits[1], -1e9);
      expect(logits[2], 4.0);
      expect(logits[3], -1e9);
      expect(logits[4], 2.0);
    });

    test('computeMaxNewTokens scales dynamically and caps at 64', () {
      expect(computeMaxNewTokens('好'), 8);
      expect(computeMaxNewTokens('請問洗手間在哪裡'), 18);
      expect(computeMaxNewTokens('呢句好長' * 20), 64);
    });
  });

  group('LocalModelManager graceful degradation', () {
    test('returns NoOpModelRunner when no model files exist on disk or assets',
        () async {
      final tempDir = await Directory.systemTemp.createTemp('v2_2_empty_');
      addTearDown(() => tempDir.delete(recursive: true));

      final manager = LocalModelManager(
        supportDirProvider: () async => tempDir,
        externalDirProvider: () async => null,
        bundledAssetKeysProvider: () async => const <String>{},
        isAndroidOverride: false,
      );

      expect(await manager.resolveModelFiles(), isNull);
      final runner = await manager.createModelRunner();
      expect(runner, isA<NoOpModelRunner>());
      expect(await runner.rewrite('測試句子'), isNull);
    });

    test('resolves complete model files from app support directory', () async {
      final tempDir = await Directory.systemTemp.createTemp('v2_2_present_');
      addTearDown(() => tempDir.delete(recursive: true));

      final modelsDir = Directory(
        '${tempDir.path}${Platform.pathSeparator}models${Platform.pathSeparator}v2_2',
      )..createSync(recursive: true);

      for (final name in LocalModelManager.requiredFileNames) {
        File('${modelsDir.path}${Platform.pathSeparator}$name')
            .writeAsStringSync('stub');
      }

      final manager = LocalModelManager(
        supportDirProvider: () async => tempDir,
        documentsDirProvider: () async => tempDir,
        externalDirProvider: () async => null,
        bundledAssetKeysProvider: () async => const <String>{},
        isAndroidOverride: false,
        isIosOverride: false,
      );

      final resolved = await manager.resolveModelFiles();
      expect(resolved, isNotNull);
      expect(resolved!.sourceLabel, 'app_support');
      expect(
        resolved.encoderPath,
        endsWith(LocalModelManager.encoderFileName),
      );
      expect(
        resolved.decoderPath,
        endsWith(LocalModelManager.decoderFileName),
      );
      expect(
        resolved.tokenizerPath,
        endsWith(LocalModelManager.tokenizerFileName),
      );
    });

    test('iOS resolves from Documents dir and never calls Android external dir',
        () async {
      final supportDir = await Directory.systemTemp.createTemp('v2_2_ios_sup_');
      final docsDir = await Directory.systemTemp.createTemp('v2_2_ios_doc_');
      addTearDown(() async {
        await supportDir.delete(recursive: true);
        await docsDir.delete(recursive: true);
      });

      final docsModelsDir = Directory(
        '${docsDir.path}${Platform.pathSeparator}models${Platform.pathSeparator}v2_2',
      )..createSync(recursive: true);
      for (final name in LocalModelManager.requiredFileNames) {
        File('${docsModelsDir.path}${Platform.pathSeparator}$name')
            .writeAsStringSync('stub');
      }

      var externalCalled = false;
      final manager = LocalModelManager(
        supportDirProvider: () async => supportDir,
        documentsDirProvider: () async => docsDir,
        externalDirProvider: () async {
          externalCalled = true;
          return null;
        },
        bundledAssetKeysProvider: () async => const <String>{},
        isAndroidOverride: false,
        isIosOverride: true,
      );

      final resolved = await manager.resolveModelFiles();
      expect(externalCalled, isFalse);
      expect(resolved, isNotNull);
      expect(resolved!.sourceLabel, 'ios_documents');
    });
  });

  group('UI status & anti-race behavior', () {
    testWidgets('omits verbose status banner when NoOpModelRunner is active',
        (WidgetTester tester) async {
      final pipeline = CantoneseTransliterationPipeline(
        g2pTrie: trie,
        syllableMapper: mapper,
        preprocessor: HybridCantonesePreprocessor.fromJsonStrings(
          phraseOverridesJson: overridesJson,
          colloquialCacheJson: cacheJson,
          deterministicRulesJson: rulesJson,
          safeS2tTableJson: safeS2tJson,
        ),
      );

      await tester.pumpWidget(
        CantoneseTransliterationApp(
          pipelineOverride: pipeline,
          ttsOverride: _FakeTtsService(),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('高速快取模式（未載入離線模型）'), findsNothing);
      expect(find.byKey(const Key('l2_status_ready_dot')), findsNothing);
      expect(find.byKey(const Key('l2_status_loading')), findsNothing);
      await tester.pump(const Duration(milliseconds: 350));
    });

    testWidgets(
        'transitions loading -> ready indicator and discards stale slow L2 responses',
        (WidgetTester tester) async {
      final firstCompleter = Completer<String?>();
      final runner = _StatefulMockRunner(
        initialStatus: LocalModelStatus.loading,
        handler: (input) {
          if (input == '第一句慢速模型測試') {
            return firstCompleter.future;
          }
          if (input == '第二句快速覆蓋測試') {
            return Future<String?>.value('第二句最新粵語結果');
          }
          return Future<String?>.value(null);
        },
      );
      addTearDown(() async {
        if (!firstCompleter.isCompleted) {
          firstCompleter.complete(null);
        }
        await runner.dispose();
      });

      final pipeline = CantoneseTransliterationPipeline(
        g2pTrie: trie,
        syllableMapper: mapper,
        preprocessor: HybridCantonesePreprocessor.fromJsonStrings(
          phraseOverridesJson: overridesJson,
          colloquialCacheJson: cacheJson,
          deterministicRulesJson: rulesJson,
          safeS2tTableJson: safeS2tJson,
          modelRunner: runner,
        ),
      );

      await tester.pumpWidget(
        CantoneseTransliterationApp(
          pipelineOverride: pipeline,
          ttsOverride: _FakeTtsService(),
        ),
      );
      await tester.pump();
      await tester.pump();

      expect(find.byKey(const Key('l2_status_loading')), findsOneWidget);
      expect(find.byKey(const Key('l2_status_ready_dot')), findsNothing);

      // Transition model status to ready.
      runner.setStatus(LocalModelStatus.ready);
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('l2_status_loading')), findsNothing);
      expect(find.byKey(const Key('l2_status_ready_dot')), findsOneWidget);

      // Enter first sentence and trigger its slow L2 request.
      await tester.enterText(find.byType(TextField), '第一句慢速模型測試');
      await tester.pump(const Duration(milliseconds: 300));

      // Before first sentence resolves, user types a second sentence.
      await tester.enterText(find.byType(TextField), '第二句快速覆蓋測試');
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();

      expect(find.byKey(const Key('colloquial_rewrite_text')), findsOneWidget);
      expect(find.text('第二句最新粵語結果'), findsOneWidget);

      // Completing the stale first request must NOT overwrite the latest UI.
      firstCompleter.complete('過期嘅舊結果');
      await tester.pump();
      expect(find.text('過期嘅舊結果'), findsNothing);
      expect(find.text('第二句最新粵語結果'), findsOneWidget);
    });
  });
}
