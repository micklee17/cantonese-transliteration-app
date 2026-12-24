import 'dart:convert';
import 'dart:math' as math;

/// OpenCC `s2t`-compatible Simplified -> Hong Kong Traditional converter with
/// explicit protection for valid HK Traditional homographs (`晒/着/台/糍/凄/秘/背`)
/// and fixed HK phrases (`東涌/鰂魚涌/樓面/萬里/皮帶扣`).
class SafeS2tConverter {
  SafeS2tConverter({
    required Map<String, String> chars,
    required Map<String, String> phrases,
    Set<(String, String)>? protectedPairs,
    List<String>? hkPhraseSafeguards,
  })  : _chars = Map<String, String>.unmodifiable(chars),
        _phrases = Map<String, String>.unmodifiable(phrases),
        _protectedPairs = Set<(String, String)>.unmodifiable(
          protectedPairs ?? V22DeterministicRules.defaultProtectedPairs,
        ),
        _hkPhraseSafeguards = List<String>.unmodifiable(
          hkPhraseSafeguards ?? V22DeterministicRules.defaultHkPhraseSafeguards,
        ) {
    for (final key in _phrases.keys) {
      final runes = key.runes.toList(growable: false);
      if (runes.length < 2) continue;
      final first = String.fromCharCode(runes.first);
      final current = _maxLenByFirstChar[first] ?? 0;
      if (runes.length > current) {
        _maxLenByFirstChar[first] = runes.length;
      }
    }
    _hkPhraseSafeguardRunes = _hkPhraseSafeguards
        .map(
          (ph) => ph.runes.map(String.fromCharCode).toList(growable: false),
        )
        .where((runes) => runes.isNotEmpty)
        .toList(growable: false);
  }

  /// Builds a [SafeS2tConverter] from `safe_s2t_table.json` and an optional
  /// [V22DeterministicRules] instance.
  factory SafeS2tConverter.fromJsonString(
    String tableJson, {
    V22DeterministicRules? rules,
  }) {
    final decoded = jsonDecode(tableJson) as Map<String, dynamic>;
    final rawChars =
        decoded['chars'] as Map<String, dynamic>? ?? <String, dynamic>{};
    final rawPhrases =
        decoded['phrases'] as Map<String, dynamic>? ?? <String, dynamic>{};

    final chars = <String, String>{
      for (final entry in rawChars.entries)
        if (entry.value is String) entry.key: entry.value as String,
    };
    final phrases = <String, String>{
      for (final entry in rawPhrases.entries)
        if (entry.value is String) entry.key: entry.value as String,
    };

    return SafeS2tConverter(
      chars: chars,
      phrases: phrases,
      protectedPairs: rules?.safeS2tProtectedPairs,
      hkPhraseSafeguards: rules?.hkPhraseSafeguards,
    );
  }

  final Map<String, String> _chars;
  final Map<String, String> _phrases;
  final Set<(String, String)> _protectedPairs;
  final List<String> _hkPhraseSafeguards;
  final Map<String, int> _maxLenByFirstChar = <String, int>{};
  late final List<List<String>> _hkPhraseSafeguardRunes;

  /// Converts Simplified Chinese characters/phrases in [text] to Hong Kong
  /// Traditional while safeguarding HK homographs and fixed phrases.
  String convert(String text) {
    if (text.isEmpty) return text;

    final origRunes = text.runes
        .map(String.fromCharCode)
        .toList(growable: false);
    final n = origRunes.length;
    final convertedRunes = <String>[];

    var i = 0;
    while (i < n) {
      final first = origRunes[i];
      final maxLen = _maxLenByFirstChar[first];
      var matched = false;

      if (maxLen != null && maxLen >= 2) {
        final upper = math.min(maxLen, n - i);
        for (var length = upper; length >= 2; length--) {
          final candidate = origRunes.sublist(i, i + length).join();
          final replacement = _phrases[candidate];
          if (replacement != null) {
            for (final cp in replacement.runes) {
              convertedRunes.add(String.fromCharCode(cp));
            }
            i += length;
            matched = true;
            break;
          }
        }
      }

      if (!matched) {
        final replacement = _chars[first];
        if (replacement != null) {
          for (final cp in replacement.runes) {
            convertedRunes.add(String.fromCharCode(cp));
          }
        } else {
          convertedRunes.add(first);
        }
        i += 1;
      }
    }

    final converted = convertedRunes.join();
    if (converted == text) {
      return text;
    }

    final protectedPositions = <int>{};
    for (final phraseRunes in _hkPhraseSafeguardRunes) {
      final pLen = phraseRunes.length;
      if (pLen > n) continue;
      for (var start = 0; start <= n - pLen; start++) {
        var isMatch = true;
        for (var offset = 0; offset < pLen; offset++) {
          if (origRunes[start + offset] != phraseRunes[offset]) {
            isMatch = false;
            break;
          }
        }
        if (isMatch) {
          for (var offset = 0; offset < pLen; offset++) {
            protectedPositions.add(start + offset);
          }
        }
      }
    }

    if (convertedRunes.length == origRunes.length) {
      final rebuilt = StringBuffer();
      for (var idx = 0; idx < n; idx++) {
        final orig = origRunes[idx];
        final conv = convertedRunes[idx];
        if (protectedPositions.contains(idx) ||
            _protectedPairs.contains((orig, conv))) {
          rebuilt.write(orig);
        } else if (conv == '麪') {
          rebuilt.write('麵');
        } else if (conv == '裏') {
          rebuilt.write('裡');
        } else {
          rebuilt.write(conv);
        }
      }
      return rebuilt.toString();
    }

    var out = converted.replaceAll('麪', '麵').replaceAll('裏', '裡');
    for (final (hkOrig, twConv) in _protectedPairs) {
      if (text.contains(hkOrig) && !out.contains(hkOrig) && out.contains(twConv)) {
        out = out.replaceAll(twConv, hkOrig);
      }
    }
    return out;
  }
}

/// Deterministic V2.2 Polarity / Antonym Guard preventing L2 neural outputs
/// from inverting open/close, temporal, directional, left/right, buy/sell,
/// or existence polarity.
class PolarityGuard {
  const PolarityGuard({
    required this.closeStrict,
    required this.closeAllow,
    required this.openStrict,
    required this.openAllow,
    required this.pastTime,
    required this.pastBadPred,
    required this.futureTime,
    required this.morningTime,
    required this.nightTime,
    required this.upAnchors,
    required this.downAnchors,
    required this.buySellNeutral,
  });

  factory PolarityGuard.fromJsonMap(Map<String, dynamic> raw) {
    List<String> listOr(String key, List<String> fallback) {
      final value = raw[key];
      if (value is List) {
        return value.map((e) => e.toString()).toList(growable: false);
      }
      return fallback;
    }

    return PolarityGuard(
      closeStrict: listOr('close_strict', _defaultCloseStrict),
      closeAllow: listOr('close_allow', _defaultCloseAllow),
      openStrict: listOr('open_strict', _defaultOpenStrict),
      openAllow: listOr('open_allow', _defaultOpenAllow),
      pastTime: listOr('past_time', _defaultPastTime),
      pastBadPred: listOr('past_bad_pred', _defaultPastBadPred),
      futureTime: listOr('future_time', _defaultFutureTime),
      morningTime: listOr('morning_time', _defaultMorningTime),
      nightTime: listOr('night_time', _defaultNightTime),
      upAnchors: listOr('up_anchors', _defaultUpAnchors),
      downAnchors: listOr('down_anchors', _defaultDownAnchors),
      buySellNeutral: listOr('buy_sell_neutral', _defaultBuySellNeutral),
    );
  }

  factory PolarityGuard.defaults() => const PolarityGuard(
        closeStrict: _defaultCloseStrict,
        closeAllow: _defaultCloseAllow,
        openStrict: _defaultOpenStrict,
        openAllow: _defaultOpenAllow,
        pastTime: _defaultPastTime,
        pastBadPred: _defaultPastBadPred,
        futureTime: _defaultFutureTime,
        morningTime: _defaultMorningTime,
        nightTime: _defaultNightTime,
        upAnchors: _defaultUpAnchors,
        downAnchors: _defaultDownAnchors,
        buySellNeutral: _defaultBuySellNeutral,
      );

  static const List<String> _defaultCloseStrict = <String>[
    '關門',
    '關機',
    '關燈',
    '關閉',
    '關掉',
    '關上',
    '關窗',
    '關掣',
    '關冷氣',
    '關空調',
    '關暖氣',
    '關火',
    '關水',
    '關電視',
    '關電腦',
    '關起來',
  ];
  static const List<String> _defaultCloseAllow = <String>[
    '關',
    '閂',
    '熄',
    '收工',
    '收舖',
    '收檔',
    '停',
  ];
  static const List<String> _defaultOpenStrict = <String>[
    '開門',
    '開機',
    '開燈',
    '打開',
    '開啟',
    '開窗',
    '開冷氣',
    '開空調',
    '開暖氣',
    '開火',
    '開水',
    '開電視',
    '開電腦',
    '開掣',
    '著燈',
  ];
  static const List<String> _defaultOpenAllow = <String>['開', '打', '著'];
  static const List<String> _defaultPastTime = <String>[
    '昨晚',
    '昨天',
    '昨日',
    '昨早',
    '昨午',
    '尋晚',
    '尋日',
    '琴晚',
    '琴日',
  ];
  static const List<String> _defaultPastBadPred = <String>[
    '朝晚',
    '聽日',
    '聽朝',
    '聽晚',
    '明天',
    '明日',
    '明早',
    '明晚',
    '明朝',
    '今朝',
    '今晚',
  ];
  static const List<String> _defaultFutureTime = <String>[
    '明天',
    '明日',
    '明早',
    '明晚',
    '聽日',
    '聽朝',
    '聽晚',
  ];
  static const List<String> _defaultMorningTime = <String>[
    '早上',
    '早晨',
    '清早',
    '明早',
    '今早',
  ];
  static const List<String> _defaultNightTime = <String>[
    '夜晚',
    '晚上',
    '今晚',
    '尋晚',
    '昨晚',
  ];
  static const List<String> _defaultUpAnchors = <String>[
    '上車',
    '上樓',
    '上去',
    '上來',
    '上嚟',
    '上街',
  ];
  static const List<String> _defaultDownAnchors = <String>[
    '落車',
    '落樓',
    '落去',
    '落來',
    '落嚟',
    '下車',
    '下樓',
    '下去',
    '下來',
  ];
  static const List<String> _defaultBuySellNeutral = <String>[
    '買賣',
    '外賣',
    '燒賣',
    '賣點',
    '賣相',
    '賣力',
    '非賣',
  ];

  static const List<String> _cantoneseCloseExtra = <String>[
    '閂門',
    '閂燈',
    '閂窗',
    '閂掣',
    '閂機',
    '熄燈',
    '熄機',
  ];
  static const List<String> _pastSrcExclusions = <String>[
    '明天',
    '明早',
    '明晚',
    '明日',
    '聽日',
    '聽朝',
    '今朝',
    '朝早',
  ];
  static const List<String> _pastMarkers = <String>['昨', '尋', '琴'];
  static const List<String> _futureMarkers = <String>['明', '聽'];
  static const List<String> _nightMarkers = <String>['晚', '夜'];
  static const List<String> _morningMarkers = <String>['早', '朝'];
  static const List<String> _upPredAllow = <String>['上', '搭', '坐'];
  static const List<String> _downPredAllow = <String>['落', '下', '出'];
  static const List<String> _questionMarkers = <String>[
    '嗎',
    '呢',
    '？',
    '?',
    '有沒有',
    '還有沒有',
    '有冇',
    '是不是',
    '係咪',
    '會不會',
    '會唔會',
    '可不可以',
    '能不能',
    '好不好',
  ];
  static const List<String> _negationMarkers = <String>[
    '冇',
    '唔',
    '未',
    '無',
    '非',
    '別',
    '沒',
    '休',
    '莫',
    '莫須',
    '咪',
    '切勿',
    '禁止',
    '不能',
  ];
  static const List<String> _positiveExistAnchors = <String>[
    '都有',
    '已有',
    '已經有',
  ];

  final List<String> closeStrict;
  final List<String> closeAllow;
  final List<String> openStrict;
  final List<String> openAllow;
  final List<String> pastTime;
  final List<String> pastBadPred;
  final List<String> futureTime;
  final List<String> morningTime;
  final List<String> nightTime;
  final List<String> upAnchors;
  final List<String> downAnchors;
  final List<String> buySellNeutral;

  static bool _containsAny(String text, List<String> patterns) {
    for (final p in patterns) {
      if (text.contains(p)) return true;
    }
    return false;
  }

  static String _maskTokens(String text, List<String> words) {
    var out = text;
    for (final w in words) {
      out = out.replaceAll(w, '');
    }
    return out;
  }

  /// Returns a non-null flip reason when [pred] reverses polarity or core
  /// directional/temporal/trade/existence semantics relative to [src].
  String? checkFlip(
    String src,
    String pred, {
    SafeS2tConverter? safeS2t,
  }) {
    if (src.isEmpty || pred.isEmpty) return null;

    final sNorm = safeS2t != null ? safeS2t.convert(src) : src;
    final pNorm = safeS2t != null ? safeS2t.convert(pred) : pred;

    // 1. Open / Close (ignoring neutral idioms like 關係/關鍵/關於/海關)
    if (_containsAny(sNorm, closeStrict) && !_containsAny(sNorm, openStrict)) {
      if (_containsAny(pNorm, openStrict) &&
          !_containsAny(pNorm, closeAllow)) {
        return 'open_close_flip(close->open)';
      }
    }
    if (_containsAny(sNorm, openStrict) && !_containsAny(sNorm, closeStrict)) {
      final closePredStrict = <String>[
        ...closeStrict,
        ..._cantoneseCloseExtra,
      ];
      if (_containsAny(pNorm, closePredStrict) &&
          !_containsAny(pNorm, openAllow)) {
        return 'open_close_flip(open->close)';
      }
    }

    // 2. Temporal (Yesterday vs Tomorrow / Morning vs Night)
    if (_containsAny(sNorm, pastTime) &&
        !_containsAny(sNorm, _pastSrcExclusions)) {
      if (_containsAny(pNorm, pastBadPred) &&
          !_containsAny(pNorm, _pastMarkers)) {
        return 'temporal_flip(past->future_or_morning)';
      }
    }
    if (_containsAny(sNorm, futureTime) &&
        !_containsAny(sNorm, _pastMarkers)) {
      if (_containsAny(pNorm, pastTime) &&
          !_containsAny(pNorm, _futureMarkers)) {
        return 'temporal_flip(future->past)';
      }
    }
    if (_containsAny(sNorm, morningTime) &&
        !_containsAny(sNorm, _nightMarkers)) {
      if (_containsAny(pNorm, nightTime) &&
          !_containsAny(pNorm, _morningMarkers)) {
        return 'temporal_flip(morning->night)';
      }
    }

    // 3. Up / Down anchors
    if (_containsAny(sNorm, upAnchors) && !_containsAny(sNorm, downAnchors)) {
      if (_containsAny(pNorm, downAnchors) &&
          !_containsAny(pNorm, _upPredAllow)) {
        return 'direction_flip(up->down)';
      }
    }
    if (_containsAny(sNorm, downAnchors) && !_containsAny(sNorm, upAnchors)) {
      if (_containsAny(pNorm, upAnchors) &&
          !_containsAny(pNorm, _downPredAllow)) {
        return 'direction_flip(down->up)';
      }
    }

    // 4. Left / Right (mask 左右)
    final sLr = sNorm.replaceAll('左右', '');
    final pLr = pNorm.replaceAll('左右', '');
    if (sLr.contains('左') &&
        !sLr.contains('右') &&
        pLr.contains('右') &&
        !pLr.contains('左')) {
      return 'side_flip(left->right)';
    }
    if (sLr.contains('右') &&
        !sLr.contains('左') &&
        pLr.contains('左') &&
        !pLr.contains('右')) {
      return 'side_flip(right->left)';
    }

    // 5. Buy / Sell (mask 買賣/外賣/燒賣/賣點/賣相/賣力/非賣)
    final sBs = _maskTokens(sNorm, buySellNeutral);
    final pBs = _maskTokens(pNorm, buySellNeutral);
    if (sBs.contains('買') &&
        !sBs.contains('賣') &&
        pBs.contains('賣') &&
        !pBs.contains('買')) {
      return 'trade_flip(buy->sell)';
    }
    if (sBs.contains('賣') &&
        !sBs.contains('買') &&
        pBs.contains('買') &&
        !pBs.contains('賣')) {
      return 'trade_flip(sell->buy)';
    }

    // 6. Existence negation dropped / positive negated (declarative)
    if ((sNorm.contains('沒有') || sNorm.contains('沒')) &&
        !_containsAny(sNorm, _questionMarkers)) {
      if (!_containsAny(pNorm, _negationMarkers) && pNorm.contains('有')) {
        return 'existence_flip(neg_dropped)';
      }
    }
    if (_containsAny(sNorm, _positiveExistAnchors) &&
        !_containsAny(sNorm, _negationMarkers) &&
        !_containsAny(sNorm, _questionMarkers)) {
      if (pNorm.contains('冇') && !pNorm.contains('有')) {
        return 'existence_flip(pos_negated)';
      }
    }

    return null;
  }
}

/// Complete V2.2 deterministic guard & decoding configuration loaded from
/// `assets/data/l1_l2_deterministic_rules.json`.
class V22DeterministicRules {
  const V22DeterministicRules({
    required this.bosTokenId,
    required this.eosTokenId,
    required this.padTokenId,
    required this.noRepeatNgramSize,
    required this.maxSrcTokens,
    required this.minLengthRatio,
    required this.maxLengthRatio,
    required this.safeS2tProtectedPairs,
    required this.hkPhraseSafeguards,
    required this.l1HkLexicalPostguard,
    required this.polarityGuard,
  });

  factory V22DeterministicRules.defaults() => V22DeterministicRules(
        bosTokenId: 2,
        eosTokenId: 1,
        padTokenId: 0,
        noRepeatNgramSize: 3,
        maxSrcTokens: 64,
        minLengthRatio: 0.5,
        maxLengthRatio: 1.8,
        safeS2tProtectedPairs: defaultProtectedPairs,
        hkPhraseSafeguards: defaultHkPhraseSafeguards,
        l1HkLexicalPostguard: defaultL1HkLexicalPostguard,
        polarityGuard: PolarityGuard.defaults(),
      );

  factory V22DeterministicRules.fromJsonString(String jsonContent) {
    final decoded = jsonDecode(jsonContent) as Map<String, dynamic>;
    final decoding =
        decoded['decoding_params'] as Map<String, dynamic>? ??
        <String, dynamic>{};
    final bounds = decoding['length_ratio_bounds'] as List<dynamic>?;
    final minRatio =
        (bounds != null && bounds.isNotEmpty && bounds[0] is num)
            ? (bounds[0] as num).toDouble()
            : 0.5;
    final maxRatio =
        (bounds != null && bounds.length > 1 && bounds[1] is num)
            ? (bounds[1] as num).toDouble()
            : 1.8;

    final rawPairs = decoded['safe_s2t_protected_pairs'] as List<dynamic>?;
    final protectedPairs = rawPairs == null
        ? defaultProtectedPairs
        : Set<(String, String)>.unmodifiable(<(String, String)>[
            for (final item in rawPairs)
              if (item is List && item.length >= 2)
                (item[0].toString(), item[1].toString()),
          ]);

    final rawSafeguards = decoded['hk_phrase_safeguards'] as List<dynamic>?;
    final safeguards = rawSafeguards == null
        ? defaultHkPhraseSafeguards
        : List<String>.unmodifiable(
            rawSafeguards.map((e) => e.toString()),
          );

    final rawPostguard = decoded['l1_hk_lexical_postguard'] as List<dynamic>?;
    final postguard = rawPostguard == null
        ? defaultL1HkLexicalPostguard
        : List<(String, String)>.unmodifiable(<(String, String)>[
            for (final item in rawPostguard)
              if (item is List && item.length >= 2)
                (item[0].toString(), item[1].toString()),
          ]);

    final rawPolarity = decoded['polarity_rules'] as Map<String, dynamic>?;
    final polarityGuard = rawPolarity != null
        ? PolarityGuard.fromJsonMap(rawPolarity)
        : PolarityGuard.defaults();

    return V22DeterministicRules(
      bosTokenId: (decoding['bos_token_id'] as num?)?.toInt() ?? 2,
      eosTokenId: (decoding['eos_token_id'] as num?)?.toInt() ?? 1,
      padTokenId: (decoding['pad_token_id'] as num?)?.toInt() ?? 0,
      noRepeatNgramSize:
          (decoding['no_repeat_ngram_size'] as num?)?.toInt() ?? 3,
      maxSrcTokens: (decoding['max_src_tokens'] as num?)?.toInt() ?? 64,
      minLengthRatio: minRatio,
      maxLengthRatio: maxRatio,
      safeS2tProtectedPairs: protectedPairs,
      hkPhraseSafeguards: safeguards,
      l1HkLexicalPostguard: postguard,
      polarityGuard: polarityGuard,
    );
  }

  static const Set<(String, String)> defaultProtectedPairs = <(String, String)>{
    ('伙', '夥'),
    ('借', '藉'),
    ('凄', '悽'),
    ('台', '臺'),
    ('吃', '喫'),
    ('才', '纔'),
    ('晒', '曬'),
    ('游', '遊'),
    ('着', '著'),
    ('秘', '祕'),
    ('糍', '餈'),
    ('背', '揹'),
    ('裏', '裡'),
    ('裡', '裏'),
    ('郁', '鬱'),
  };

  static const List<String> defaultHkPhraseSafeguards = <String>[
    '鰂魚涌',
    '東涌',
    '大欖涌',
    '蠔涌',
    '樓面',
    '皮帶扣',
    '萬里',
    '熙龍里',
    '糊里',
    '托盤',
    '了解',
  ];

  static const List<(String, String)> defaultL1HkLexicalPostguard =
      <(String, String)>[
    ('服務員，買單', '唔該，埋單'),
    ('服務員,買單', '唔該，埋單'),
    ('侍應，買單', '唔該，埋單'),
    ('幫我打包', '幫我拎走'),
    ('打包盒', '外賣盒'),
    ('打包', '拎走'),
    ('買單', '埋單'),
    ('少糖', '少甜'),
    ('後備箱', '車尾箱'),
    ('充值', '增值'),
    ('勺子', '匙羹'),
    ('兩勺', '兩羹'),
    ('一勺', '一羹'),
    ('拼桌', '搭枱'),
    ('冰檸檬茶', '凍檸茶'),
    ('冰檸茶', '凍檸茶'),
    ('逛商場', '行商場'),
    ('刷信用卡', '碌信用卡'),
    ('洗髮水', '洗頭水'),
    ('小一碼', '細一個碼'),
    ('米飯', '白飯'),
    ('菜單', '餐牌'),
    ('寬敞', '闊落'),
    ('生氣', '嬲'),
    ('小偷', '賊仔'),
    ('背包', '背囊'),
    ('修照片', '執相'),
    ('修圖', '執相'),
    ('服務員', '侍應'),
  ];

  final int bosTokenId;
  final int eosTokenId;
  final int padTokenId;
  final int noRepeatNgramSize;
  final int maxSrcTokens;
  final double minLengthRatio;
  final double maxLengthRatio;
  final Set<(String, String)> safeS2tProtectedPairs;
  final List<String> hkPhraseSafeguards;
  final List<(String, String)> l1HkLexicalPostguard;
  final PolarityGuard polarityGuard;

  /// Applies safe Hong Kong lexical post-guard replacements in deterministic order.
  String applyL1HkLexicalPostguard(String text) {
    var out = text;
    for (final (oldWord, newWord) in l1HkLexicalPostguard) {
      if (out.contains(oldWord)) {
        out = out.replaceAll(oldWord, newWord);
      }
    }
    return out.replaceAll('拎走外賣', '拎走').replaceAll('埋單埋單', '埋單');
  }
}
