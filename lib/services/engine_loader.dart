import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../core/engine/g2p_trie.dart';
import '../core/engine/hybrid_cantonese_preprocessor.dart';
import '../core/engine/syllable_mapper.dart';
import '../core/engine/transliteration_pipeline.dart';
import '../core/engine/v2_2_deterministic_rules.dart';
import 'local_model_manager.dart';

class _EngineAssetPayload {
  const _EngineAssetPayload({
    required this.trieContent,
    required this.phraseOverridesJson,
    required this.syllableMapJson,
    required this.colloquialCacheJson,
    required this.deterministicRulesJson,
    required this.safeS2tTableJson,
  });

  final String trieContent;
  final String phraseOverridesJson;
  final String syllableMapJson;
  final String colloquialCacheJson;
  final String deterministicRulesJson;
  final String safeS2tTableJson;
}

class _ParsedEngineComponents {
  const _ParsedEngineComponents({
    required this.trie,
    required this.mapper,
    required this.basePreprocessor,
    required this.rules,
  });

  final CantoneseG2pTrie trie;
  final JyutpingToMandarinPinyinMapper mapper;
  final HybridCantonesePreprocessor basePreprocessor;
  final V22DeterministicRules rules;
}

_ParsedEngineComponents _parseAssetsInBackground(
  _EngineAssetPayload payload,
) {
  final trie = CantoneseG2pTrie.fromData(
    trieContent: payload.trieContent,
    phraseOverridesJson: payload.phraseOverridesJson,
  );
  final mapper = JyutpingToMandarinPinyinMapper.fromJsonString(
    payload.syllableMapJson,
  );
  final basePreprocessor = HybridCantonesePreprocessor.fromJsonStrings(
    phraseOverridesJson: payload.phraseOverridesJson,
    colloquialCacheJson: payload.colloquialCacheJson,
    deterministicRulesJson: payload.deterministicRulesJson,
    safeS2tTableJson: payload.safeS2tTableJson,
  );
  return _ParsedEngineComponents(
    trie: trie,
    mapper: mapper,
    basePreprocessor: basePreprocessor,
    rules: basePreprocessor.deterministicRules,
  );
}

/// Loads local Cantonese lexicon, colloquial cache, V2.2 deterministic rules,
/// syllable mapping assets, and optional offline ONNX L2 model without blocking
/// the UI thread.
class CantoneseEngineLoader {
  CantoneseEngineLoader._();

  static const String trieAssetPath = 'assets/data/trie.txt';
  static const String phraseOverridesAssetPath =
      'assets/data/phrase_overrides.json';
  static const String syllableMapAssetPath =
      'assets/data/jyutping_to_mandarin_pinyin.json';
  static const String colloquialCacheAssetPath =
      'assets/data/colloquial_cache.json';
  static const String deterministicRulesAssetPath =
      'assets/data/l1_l2_deterministic_rules.json';
  static const String safeS2tTableAssetPath = 'assets/data/safe_s2t_table.json';

  static Future<CantoneseTransliterationPipeline> loadFromAssets({
    LocalModelManager? modelManager,
  }) async {
    final loaded = await Future.wait<String>(<Future<String>>[
      rootBundle.loadString(trieAssetPath),
      rootBundle.loadString(phraseOverridesAssetPath),
      rootBundle.loadString(syllableMapAssetPath),
      rootBundle.loadString(colloquialCacheAssetPath),
      rootBundle.loadString(deterministicRulesAssetPath),
      rootBundle.loadString(safeS2tTableAssetPath),
    ]);

    final components =
        await compute<_EngineAssetPayload, _ParsedEngineComponents>(
      _parseAssetsInBackground,
      _EngineAssetPayload(
        trieContent: loaded[0],
        phraseOverridesJson: loaded[1],
        syllableMapJson: loaded[2],
        colloquialCacheJson: loaded[3],
        deterministicRulesJson: loaded[4],
        safeS2tTableJson: loaded[5],
      ),
    );

    final runner = await (modelManager ?? LocalModelManager()).createModelRunner(
      rules: components.rules,
    );

    final preprocessor =
        components.basePreprocessor.copyWithModelRunner(runner);

    return CantoneseTransliterationPipeline(
      g2pTrie: components.trie,
      syllableMapper: components.mapper,
      preprocessor: preprocessor,
    );
  }
}
