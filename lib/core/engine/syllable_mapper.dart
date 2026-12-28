import 'dart:convert';

import 'jyutping_codec.dart';

/// Stage 2: Maps toneless Cantonese Jyutping syllables to intuitive Mandarin
/// Pinyin phonetic approximations using a static JSON lookup table covering
/// all 740+ legal Cantonese syllables.
class JyutpingToMandarinPinyinMapper {
  JyutpingToMandarinPinyinMapper._(this._syllableMap);

  final Map<String, String> _syllableMap;

  /// Creates a mapper from the JSON contents of
  /// `assets/data/jyutping_to_mandarin_pinyin.json`.
  factory JyutpingToMandarinPinyinMapper.fromJsonString(String jsonString) {
    final raw = jsonDecode(jsonString) as Map<String, dynamic>;
    final map = <String, String>{};
    raw.forEach((key, value) {
      if (value is String) {
        map[key.trim().toLowerCase()] = value.trim().toLowerCase();
      }
    });
    return JyutpingToMandarinPinyinMapper._(Map<String, String>.unmodifiable(map));
  }

  /// Total number of toneless Jyutping syllables in the static lookup table.
  int get syllableCount => _syllableMap.length;

  /// Returns `true` if [tonelessJyutping] exists directly in the static table.
  bool containsSyllable(String tonelessJyutping) =>
      _syllableMap.containsKey(tonelessJyutping.trim().toLowerCase());

  /// Maps a Jyutping syllable (with or without tone digit 1–6) to its Mandarin
  /// Pinyin phonetic approximation.
  ///
  /// Examples:
  /// - `gon1` -> `gon`
  /// - `caau2` -> `cao`
  /// - `ngau4` -> `ngao`
  /// - `bat1` -> `ba`
  /// - `sat6` -> `sa`
  /// - `dik1` -> `di`
  String mapJyutping(String jyutping) {
    final trimmed = jyutping.trim().toLowerCase();
    if (trimmed.isEmpty) return '';

    // Handle rare multi-syllable single-character readings (e.g. "cin1 ngaa5").
    if (trimmed.contains(' ')) {
      return trimmed
          .split(RegExp(r'\s+'))
          .where((part) => part.isNotEmpty)
          .map(_mapSingleSyllable)
          .join(' ');
    }
    return _mapSingleSyllable(trimmed);
  }

  String _mapSingleSyllable(String single) {
    final normalized = JyutpingCodec.stripTone(single);
    if (normalized.isEmpty) return '';

    final exact = _syllableMap[normalized];
    if (exact != null) return exact;

    // Safe algorithmic fallback for any unexpected/dialectal syllable outside the table.
    return _fallbackApproximate(normalized);
  }

  String _fallbackApproximate(String toneless) {
    var s = toneless;
    if (s.startsWith('j')) {
      s = s.startsWith('jyu') ? s.substring(1) : 'y${s.substring(1)}';
    } else if (s.startsWith('gw')) {
      s = 'gu${s.substring(2)}';
    } else if (s.startsWith('kw')) {
      s = 'ku${s.substring(2)}';
    }

    // Weaken entering-tone stop codas (-p / -t / -k)
    if (s.length > 1 &&
        (s.endsWith('p') || s.endsWith('t') || s.endsWith('k'))) {
      s = s.substring(0, s.length - 1);
    }

    s = s
        .replaceAll('aau', 'ao')
        .replaceAll('au', 'ao')
        .replaceAll('aa', 'a')
        .replaceAll('eoi', 'ui')
        .replaceAll('eon', 'un')
        .replaceAll('oeng', 'eng')
        .replaceAll('ung', 'ong');
    return s;
  }
}
