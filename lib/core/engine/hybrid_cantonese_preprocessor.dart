import 'dart:convert';
import 'dart:math' as math;

import 'local_cantonese_model_runner.dart';
import 'text_preprocessor.dart';
import 'v2_2_deterministic_rules.dart';

/// Processing stage that produced the final [PreprocessOutcome.text].
enum PreprocessStage {
  empty,
  whitelist,
  pureCantonese,
  colloquialCache,
  localModel,
  passthrough,
}

/// Detailed result from [HybridCantonesePreprocessor] for diagnostics and tests.
class PreprocessOutcome {
  const PreprocessOutcome({
    required this.text,
    required this.stage,
  });

  final String text;
  final PreprocessStage stage;
}

/// Hybrid L0 / L1 / L2 "Standard Written Chinese -> HK Colloquial Cantonese"
/// preprocessor implementing [TextPreprocessor]:
///
/// - **Normalization**: trims whitespace and normalizes full/halfwidth symbols.
/// - **L0 Guard (< 0.1ms)**: protects menu/landmark whitelist entities and
///   unambiguous pure-Cantonese sentences while avoiding false positives on
///   mixed written+colloquial sentences.
/// - **L1 Cache (< 1ms)**: exact / trailing-punctuation-insensitive HashMap
///   lookup over high-frequency travel, dining, shopping, and transit phrases.
/// - **L2 Async Hook**: delegates cache misses to [LocalCantoneseModelRunner]
///   with strict empty and `1.8x` length-expansion safety guards.
class HybridCantonesePreprocessor implements TextPreprocessor {
  HybridCantonesePreprocessor({
    required Set<String> whitelistPhrases,
    required Map<String, String> colloquialCache,
    this.modelRunner = const NoOpModelRunner(),
    V22DeterministicRules? deterministicRules,
    this._safeS2t,
  })  : _whitelist = Set<String>.unmodifiable(
          whitelistPhrases
              .map(_normalizeForLookup)
              .where((phrase) => phrase.isNotEmpty),
        ),
        _colloquialCache = Map<String, String>.unmodifiable(<String, String>{
          for (final entry in colloquialCache.entries)
            if (_normalizeForLookup(entry.key).isNotEmpty &&
                entry.value.trim().isNotEmpty)
              _normalizeForLookup(entry.key): entry.value.trim(),
        }),
        _rules = deterministicRules ?? V22DeterministicRules.defaults();

  const HybridCantonesePreprocessor._raw(
    this._whitelist,
    this._colloquialCache,
    this.modelRunner,
    this._rules,
    this._safeS2t,
  );

  /// Returns a lightweight copy sharing parsed dictionaries/rules with a new
  /// [modelRunner].
  HybridCantonesePreprocessor copyWithModelRunner(
    LocalCantoneseModelRunner nextRunner,
  ) {
    return HybridCantonesePreprocessor._raw(
      _whitelist,
      _colloquialCache,
      nextRunner,
      _rules,
      _safeS2t,
    );
  }

  /// Builds a preprocessor from raw `phrase_overrides.json`,
  /// `colloquial_cache.json`, and optional V2.2 deterministic rule assets.
  factory HybridCantonesePreprocessor.fromJsonStrings({
    required String phraseOverridesJson,
    required String colloquialCacheJson,
    LocalCantoneseModelRunner modelRunner = const NoOpModelRunner(),
    String? deterministicRulesJson,
    String? safeS2tTableJson,
  }) {
    final whitelist = <String>{};
    if (phraseOverridesJson.trim().isNotEmpty) {
      final decoded = jsonDecode(phraseOverridesJson) as Map<String, dynamic>;
      for (final key in decoded.keys) {
        final trimmed = key.trim();
        if (trimmed.isNotEmpty) {
          whitelist.add(trimmed);
        }
      }
    }

    final cache = <String, String>{};
    if (colloquialCacheJson.trim().isNotEmpty) {
      final decoded = jsonDecode(colloquialCacheJson) as Map<String, dynamic>;
      decoded.forEach((key, value) {
        if (value is String) {
          final k = key.trim();
          final v = value.trim();
          if (k.isNotEmpty && v.isNotEmpty) {
            cache[k] = v;
          }
        }
      });
    }

    final rules = (deterministicRulesJson != null &&
            deterministicRulesJson.trim().isNotEmpty)
        ? V22DeterministicRules.fromJsonString(deterministicRulesJson)
        : V22DeterministicRules.defaults();
    final safeS2t =
        (safeS2tTableJson != null && safeS2tTableJson.trim().isNotEmpty)
            ? SafeS2tConverter.fromJsonString(safeS2tTableJson, rules: rules)
            : null;

    return HybridCantonesePreprocessor(
      whitelistPhrases: whitelist,
      colloquialCache: cache,
      modelRunner: modelRunner,
      deterministicRules: rules,
      safeS2t: safeS2t,
    );
  }

  /// Optional L2 local model runner for asynchronous cache-miss rewrites.
  final LocalCantoneseModelRunner modelRunner;

  final Set<String> _whitelist;
  final Map<String, String> _colloquialCache;
  final V22DeterministicRules _rules;
  final SafeS2tConverter? _safeS2t;

  /// Exposed V2.2 deterministic rules (decoding parameters, lexical guard, polarity guard).
  V22DeterministicRules get deterministicRules => _rules;

  /// Optional OpenCC-compatible HK-safe Simplified -> Traditional converter.
  SafeS2tConverter? get safeS2tConverter => _safeS2t;

  /// Number of normalized whitelist entries loaded in L0.
  int get whitelistCount => _whitelist.length;

  /// Number of normalized phrase entries loaded in L1.
  int get cacheCount => _colloquialCache.length;

  /// Maximum L2 output-to-input rune ratio before falling back to the input.
  static const double maxModelLengthRatio = 1.8;

  /// High-frequency colloquial Cantonese marker characters.
  static const String _cantoneseMarkerChars =
      '嘅咗喺啲佢睇畀嚟唔冇嘢邊點乜咁仲緊晒㗎喎咩啱攞搵';
  static final Set<int> _cantoneseMarkerRunes =
      Set<int>.unmodifiable(_cantoneseMarkerChars.runes);

  /// Unambiguous Standard Written Chinese function words / markers.
  /// Any input containing one of these will NOT be intercepted as pure
  /// Cantonese by L0, even if it also contains a Cantonese character.
  static const List<String> _writtenSingleCharMarkers = <String>[
    '的',
    '了',
    '在',
    '這',
    '这',
    '嗎',
    '吗',
    '沒',
    '没',
    '給',
    '给',
    '很',
    '怎',
    '哪',
    '誰',
    '谁',
    '啥',
    '咱',
    '您',
  ];

  static const List<String> _writtenCompoundMarkers = <String>[
    '什麼',
    '什么',
    '這裡',
    '这里',
    '我們',
    '我们',
    '哪裡',
    '哪里',
    '那裡',
    '那里',
    '這兒',
    '这儿',
    '那兒',
    '那儿',
    '哪兒',
    '哪儿',
    '你們',
    '你们',
    '他們',
    '他们',
    '她們',
    '她们',
    '多少',
    '為什麼',
    '为什么',
    '怎麼樣',
    '怎么样',
    '現在',
    '现在',
    '一點',
    '一点',
    '有點',
    '有点',
    '慢點',
    '慢点',
    '快點',
    '快点',
    '多點',
    '多点',
    '少點',
    '少点',
    '早點',
    '早点',
    '幾點',
    '几点',
    '點餐',
    '点餐',
    '點菜',
    '点菜',
    '點單',
    '点单',
    '點一個',
    '点一个',
    '加點',
    '加点',
    '點鐘',
    '点钟',
    '景點',
    '景点',
    '甜點',
    '甜点',
    '這邊',
    '这边',
    '那邊',
    '那边',
    '哪邊',
    '哪边',
    '旁邊',
    '旁边',
    '左邊',
    '左边',
    '右邊',
    '右边',
    '前邊',
    '前边',
    '後邊',
    '后边',
    '裡邊',
    '里边',
    '外邊',
    '外边',
    '不要緊',
    '不要紧',
    '要緊',
    '要紧',
    '緊急',
    '紧急',
    '趕緊',
    '赶紧',
    '緊張',
    '紧张',
    '防晒',
    '防曬',
    '不是',
    '不要',
    '沒有',
    '没有',
    '不能',
    '不會',
    '不会',
    '不用',
    '結賬',
    '结账',
    '買單',
    '买单',
    '服務員',
    '服务员',
    '幫我拿',
    '帮我拿',
    '幫我打包',
    '帮我打包',
    '打包帶走',
    '打包带走',
    '讓我',
    '让我',
    '讓一讓',
    '让一让',
  ];

  static final RegExp _horizontalSpaces = RegExp(r'[ \t]+');
  static final RegExp _trailingPunctRegex =
      RegExp(r'([。？！，、；：.,!?;:~～…]+)$');
  static final RegExp _punctSpaceRegex = RegExp(r'\s*([,.;:!?])\s*');
  static final RegExp _leadingMenuCodeRegex =
      RegExp(r'^\s*(?:[A-Za-z]?\d+[.)、:：\-\s]+)');
  static final RegExp _menuParenRegex =
      RegExp(r'\([^)]{1,12}\)|（[^）]{1,12}）');
  static final RegExp _priceRegex = RegExp(
    r'(?:HK\$|MOP\$|RMB|CNY|\$|￥|¥)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|蚊|港幣|港币|塊|块)',
    caseSensitive: false,
  );
  static final RegExp _nonCjkNoiseRegex = RegExp(
    r'[A-Za-z0-9\s.,!?;:()\[\]{}/\\+\-*$￥¥。？！，、；：「」『』（）【】—–\-·•]+',
  );
  static final RegExp _cjkCharRegex =
      RegExp(r'[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]');

  @override
  String preprocessSync(String input) => preprocessDetailedSync(input).text;

  @override
  Future<String> preprocess(String input) async {
    final outcome = await preprocessDetailed(input);
    return outcome.text;
  }

  /// Runs synchronous normalization + L0 guard + L1 cache and returns stage info.
  PreprocessOutcome preprocessDetailedSync(String input) {
    final normalized = _normalizeBase(input);
    if (normalized.isEmpty) {
      return const PreprocessOutcome(text: '', stage: PreprocessStage.empty);
    }

    final wholeMatch = _runSyncSingle(normalized);
    if (wholeMatch.stage != PreprocessStage.passthrough) {
      return wholeMatch;
    }

    if (normalized.contains('\n')) {
      return _processMultilineSync(normalized);
    }

    return wholeMatch;
  }

  /// Runs synchronous L0/L1 stages first, falling back to L2 [modelRunner]
  /// asynchronously only when L0 and L1 miss.
  Future<PreprocessOutcome> preprocessDetailed(String input) async {
    final normalized = _normalizeBase(input);
    if (normalized.isEmpty) {
      return const PreprocessOutcome(text: '', stage: PreprocessStage.empty);
    }

    final wholeSync = _runSyncSingle(normalized);
    if (wholeSync.stage != PreprocessStage.passthrough) {
      return wholeSync;
    }

    if (normalized.contains('\n')) {
      final lines = normalized.split('\n');
      final outLines = <String>[];
      var anyModel = false;
      var anyCache = false;
      var anyWhitelist = false;
      var anyPureCantonese = false;
      for (final rawLine in lines) {
        final line = rawLine.trim();
        if (line.isEmpty) {
          outLines.add('');
          continue;
        }
        final lineSync = _runSyncSingle(line);
        if (lineSync.stage != PreprocessStage.passthrough) {
          outLines.add(lineSync.text);
          if (lineSync.stage == PreprocessStage.colloquialCache) {
            anyCache = true;
          } else if (lineSync.stage == PreprocessStage.whitelist) {
            anyWhitelist = true;
          } else if (lineSync.stage == PreprocessStage.pureCantonese) {
            anyPureCantonese = true;
          }
        } else {
          final l2 = await _runL2WithGuard(line);
          outLines.add(l2.text);
          if (l2.stage == PreprocessStage.localModel) {
            anyModel = true;
          }
        }
      }
      final stage = anyModel
          ? PreprocessStage.localModel
          : anyCache
              ? PreprocessStage.colloquialCache
              : anyWhitelist
                  ? PreprocessStage.whitelist
                  : anyPureCantonese
                      ? PreprocessStage.pureCantonese
                      : PreprocessStage.passthrough;
      return PreprocessOutcome(text: outLines.join('\n'), stage: stage);
    }

    return _runL2WithGuard(normalized);
  }

  /// Returns `true` when [input] matches an entity in the L0 whitelist
  /// (including OCR menu lines with prices/codes around a whitelisted dish).
  bool isWhitelisted(String input) {
    final normalized = _normalizeBase(input);
    if (normalized.isEmpty) return false;

    if (_whitelist.contains(_normalizeForLookup(normalized))) {
      return true;
    }

    final split = _splitTrailingPunctuation(normalized);
    if (split.core.isNotEmpty &&
        _whitelist.contains(_normalizeForLookup(split.core))) {
      return true;
    }

    final menuStripped = _stripMenuNoise(normalized);
    if (menuStripped.isNotEmpty &&
        _cjkCharRegex.hasMatch(menuStripped) &&
        _whitelist.contains(_normalizeForLookup(menuStripped))) {
      return true;
    }

    return false;
  }

  /// Returns `true` only when [input] contains colloquial Cantonese marker
  /// characters AND does not contain Standard Written Chinese function words.
  bool isPureCantonese(String input) {
    final normalized = _normalizeBase(input);
    if (normalized.isEmpty) return false;

    var hasCantoneseMarker = false;
    for (final rune in normalized.runes) {
      if (_cantoneseMarkerRunes.contains(rune)) {
        hasCantoneseMarker = true;
        break;
      }
    }
    if (!hasCantoneseMarker) return false;

    // Preserve pure Cantonese loanword "的士" (taxi) before checking written "的".
    final masked = normalized.replaceAll('的士', '');
    for (final marker in _writtenSingleCharMarkers) {
      if (masked.contains(marker)) {
        return false;
      }
    }
    for (final marker in _writtenCompoundMarkers) {
      if (masked.contains(marker)) {
        return false;
      }
    }
    return true;
  }

  PreprocessOutcome _runSyncSingle(String normalized) {
    // L0-1: Entity / Menu / Landmark whitelist guard
    if (isWhitelisted(normalized)) {
      return PreprocessOutcome(
        text: normalized,
        stage: PreprocessStage.whitelist,
      );
    }

    // L0-2: Pure Cantonese guard (blocks mixed written+colloquial sentences)
    if (isPureCantonese(normalized)) {
      return PreprocessOutcome(
        text: normalized,
        stage: PreprocessStage.pureCantonese,
      );
    }

    // L1: High-frequency colloquial cache HashMap (< 1ms)
    final exactKey = _normalizeForLookup(normalized);
    final exactHit = _colloquialCache[exactKey];
    if (exactHit != null) {
      return PreprocessOutcome(
        text: exactHit,
        stage: PreprocessStage.colloquialCache,
      );
    }

    final split = _splitTrailingPunctuation(normalized);
    if (split.trailing.isNotEmpty && split.core.isNotEmpty) {
      final coreKey = _normalizeForLookup(split.core);
      final coreHit = _colloquialCache[coreKey];
      if (coreHit != null) {
        final alreadyEndsWithPunct = _trailingPunctRegex.hasMatch(coreHit);
        return PreprocessOutcome(
          text: alreadyEndsWithPunct ? coreHit : '$coreHit${split.trailing}',
          stage: PreprocessStage.colloquialCache,
        );
      }
    }

    return PreprocessOutcome(
      text: normalized,
      stage: PreprocessStage.passthrough,
    );
  }

  PreprocessOutcome _processMultilineSync(String normalized) {
    final lines = normalized.split('\n');
    final rewrittenLines = <String>[];
    var matchedStage = PreprocessStage.passthrough;

    for (final rawLine in lines) {
      final line = rawLine.trim();
      if (line.isEmpty) {
        rewrittenLines.add('');
        continue;
      }
      final outcome = _runSyncSingle(line);
      rewrittenLines.add(outcome.text);
      if (outcome.stage == PreprocessStage.colloquialCache) {
        matchedStage = PreprocessStage.colloquialCache;
      } else if (matchedStage == PreprocessStage.passthrough &&
          (outcome.stage == PreprocessStage.whitelist ||
              outcome.stage == PreprocessStage.pureCantonese)) {
        matchedStage = outcome.stage;
      }
    }

    return PreprocessOutcome(
      text: rewrittenLines.join('\n'),
      stage: matchedStage,
    );
  }

  String _applySafeS2t(String text) =>
      _safeS2t != null ? _safeS2t.convert(text) : text;

  Future<PreprocessOutcome> _runL2WithGuard(String normalized) async {
    final srcS2t = _applySafeS2t(normalized);
    try {
      final candidate = await modelRunner.rewrite(srcS2t);
      if (candidate == null) {
        return PreprocessOutcome(
          text: srcS2t,
          stage: PreprocessStage.passthrough,
        );
      }

      final cleaned = _normalizeBase(candidate);
      if (cleaned.isEmpty) {
        return PreprocessOutcome(
          text: srcS2t,
          stage: PreprocessStage.passthrough,
        );
      }

      final inputRunes = srcS2t.runes.length;
      final outputRunes = cleaned.runes.length;
      final minRunes = math.max(1, (inputRunes * _rules.minLengthRatio).floor());
      final maxRunes = inputRunes * _rules.maxLengthRatio;
      if (outputRunes > maxRunes || outputRunes < minRunes) {
        return PreprocessOutcome(
          text: _rules.applyL1HkLexicalPostguard(srcS2t),
          stage: PreprocessStage.passthrough,
        );
      }

      var finalTxt = _applySafeS2t(cleaned);
      if (finalTxt != srcS2t) {
        finalTxt = _rules.applyL1HkLexicalPostguard(finalTxt);
      }

      final flipReason = _rules.polarityGuard.checkFlip(
        srcS2t,
        finalTxt,
        safeS2t: _safeS2t,
      );
      if (flipReason != null) {
        final safeFallback = _applySafeS2t(
          _rules.applyL1HkLexicalPostguard(srcS2t),
        );
        return PreprocessOutcome(
          text: safeFallback,
          stage: PreprocessStage.passthrough,
        );
      }

      return PreprocessOutcome(
        text: finalTxt,
        stage: PreprocessStage.localModel,
      );
    } catch (_) {
      return PreprocessOutcome(
        text: srcS2t,
        stage: PreprocessStage.passthrough,
      );
    }
  }

  /// Trims whitespace, normalizes line endings and fullwidth spaces, and
  /// converts fullwidth ASCII alphanumerics & common menu symbols to halfwidth.
  static String _normalizeBase(String input) {
    var s = input.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    s = s.replaceAll('\u3000', ' ');
    s = s.replaceAll(_horizontalSpaces, ' ');
    s = _toHalfwidthAsciiSymbols(s);
    if (s.contains('\n')) {
      s = s.split('\n').map((line) => line.trim()).join('\n');
    }
    return s.trim();
  }

  static String _toHalfwidthAsciiSymbols(String input) {
    final buffer = StringBuffer();
    for (final cp in input.runes) {
      if ((cp >= 0xFF10 && cp <= 0xFF19) || // ０-９
          (cp >= 0xFF21 && cp <= 0xFF3A) || // Ａ-Ｚ
          (cp >= 0xFF41 && cp <= 0xFF5A) || // ａ-ｚ
          cp == 0xFF04 || // ＄
          cp == 0xFF05 || // ％
          cp == 0xFF08 || // （
          cp == 0xFF09 || // ）
          cp == 0xFF0B || // ＋
          cp == 0xFF0D || // －
          cp == 0xFF0E || // ．
          cp == 0xFF0F) {
        // ／
        buffer.writeCharCode(cp - 0xFEE0);
      } else {
        buffer.writeCharCode(cp);
      }
    }
    return buffer.toString();
  }

  /// Canonicalizes punctuation width and whitespace for L0/L1 dictionary lookup.
  static String _normalizeForLookup(String input) {
    final base = _normalizeBase(input);
    if (base.isEmpty) return '';

    final buffer = StringBuffer();
    for (final cp in base.runes) {
      if (cp >= 0xFF01 && cp <= 0xFF5E) {
        buffer.writeCharCode(cp - 0xFEE0);
      } else if (cp == 0x3002) {
        // 。 -> .
        buffer.write('.');
      } else if (cp == 0x3001) {
        // 、 -> ,
        buffer.write(',');
      } else {
        buffer.writeCharCode(cp);
      }
    }

    return buffer
        .toString()
        .replaceAll(_punctSpaceRegex, r'$1')
        .toLowerCase()
        .trim();
  }

  static ({String core, String trailing}) _splitTrailingPunctuation(
    String text,
  ) {
    final match = _trailingPunctRegex.firstMatch(text);
    if (match == null) {
      return (core: text, trailing: '');
    }
    final trailing = match.group(1) ?? '';
    final core = text.substring(0, match.start).trimRight();
    return (core: core, trailing: trailing);
  }

  static String _stripMenuNoise(String text) {
    var s = text.replaceFirst(_leadingMenuCodeRegex, '');
    s = s.replaceAll(_menuParenRegex, '');
    s = s.replaceAll(_priceRegex, '');
    s = s.replaceAll(_nonCjkNoiseRegex, '');
    return s.trim();
  }
}
