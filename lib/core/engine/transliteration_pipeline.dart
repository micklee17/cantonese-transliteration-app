import '../models/transliteration_result.dart';
import '../models/transliteration_token.dart';
import 'g2p_trie.dart';
import 'hybrid_cantonese_preprocessor.dart';
import 'jyutping_codec.dart';
import 'local_cantonese_model_runner.dart';
import 'syllable_mapper.dart';
import 'text_preprocessor.dart';

/// Offline two-stage Cantonese transliteration pipeline:
///
/// 1. [TextPreprocessor] (MVP: pass-through; V2: optional LLM colloquial rewrite)
/// 2. [CantoneseG2pTrie] (Chinese -> Jyutping via phrase-level longest-match Trie)
/// 3. [JyutpingToMandarinPinyinMapper] (Jyutping -> Mandarin Pinyin approximation)
class CantoneseTransliterationPipeline {
  CantoneseTransliterationPipeline({
    required this.g2pTrie,
    required this.syllableMapper,
    this.preprocessor = const PassThroughPreprocessor(),
  });

  /// Underlying G2P Trie for custom phrase additions if needed.
  final CantoneseG2pTrie g2pTrie;

  /// Underlying syllable mapper for diagnostics and testing.
  final JyutpingToMandarinPinyinMapper syllableMapper;

  /// Text preprocessor stage (pass-through in MVP; V2 LLM colloquial rewrite hook).
  final TextPreprocessor preprocessor;

  /// Synchronous zero-latency conversion suitable for real-time text input
  /// and live camera OCR frame overlays.
  ///
  /// When [enablePreprocessing] is `false`, skips [preprocessor] and
  /// transliterates [input] directly.
  TransliterationResult transliterateSync(
    String input, {
    bool enablePreprocessing = true,
  }) {
    final processed =
        enablePreprocessing ? preprocessor.preprocessSync(input) : input;
    return _runLocalStages(sourceText: input, processedText: processed);
  }

  /// Asynchronous conversion supporting future async preprocessors (e.g. L2
  /// local neural model).
  ///
  /// When [enablePreprocessing] is `false`, skips [preprocessor] and
  /// transliterates [input] directly.
  Future<TransliterationResult> transliterate(
    String input, {
    bool enablePreprocessing = true,
  }) async {
    final processed =
        enablePreprocessing ? await preprocessor.preprocess(input) : input;
    return _runLocalStages(sourceText: input, processedText: processed);
  }

  TransliterationResult _runLocalStages({
    required String sourceText,
    required String processedText,
  }) {
    if (processedText.isEmpty) {
      return TransliterationResult(
        sourceText: sourceText,
        processedText: processedText,
        tokens: const <TransliterationToken>[],
      );
    }

    final g2pMatches = g2pTrie.convert(processedText);
    final tokens = List<TransliterationToken>.generate(
      g2pMatches.length,
      (index) {
        final match = g2pMatches[index];
        final jp = match.jyutping;
        if (jp == null) {
          return TransliterationToken(
            character: match.character,
            isCjk: false,
            phraseGroupId: match.phraseGroupId,
          );
        }

        final toneless = JyutpingCodec.stripTone(jp);
        final pinyin = syllableMapper.mapJyutping(toneless);
        return TransliterationToken(
          character: match.character,
          isCjk: true,
          jyutping: jp,
          tonelessJyutping: toneless,
          mandarinPinyin: pinyin,
          phraseGroupId: match.phraseGroupId,
        );
      },
      growable: false,
    );

    return TransliterationResult(
      sourceText: sourceText,
      processedText: processedText,
      tokens: tokens,
    );
  }

  /// Releases any stateful local model runner attached to [preprocessor].
  Future<void> dispose() async {
    final currentPreprocessor = preprocessor;
    if (currentPreprocessor is HybridCantonesePreprocessor) {
      final runner = currentPreprocessor.modelRunner;
      if (runner is StatefulLocalModelRunner) {
        await runner.dispose();
      }
    }
  }
}
