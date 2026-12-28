/// Decodes compact integer Jyutping syllable IDs from `ToJyutping/trie.txt`.
///
/// Format credit: CanCLID/ToJyutping (BSD 2-Clause License).
class JyutpingCodec {
  JyutpingCodec._();

  static const List<String> onsets = <String>[
    '', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k',
    'ng', 'gw', 'kw', 'w', 'h', 'z', 'c', 's', 'j',
  ];

  static const List<String> nuclei = <String>[
    'aa', 'a', 'e', 'i', 'o', 'u',
  ];

  static const List<String> specialRhymes = <String>[
    'oe', 'oen', 'oeng', 'oet', 'oek',
    'eoi', 'eon', 'eot',
    'yu', 'yun', 'yut',
    'm', 'ng',
  ];

  static const List<String> codas = <String>[
    '', 'i', 'u', 'm', 'n', 'ng', 'p', 't', 'k',
  ];

  /// Decodes a packed `ToJyutping` integer ID into standard Jyutping with tone
  /// (e.g. `gon1`).
  static String decodeId(int id) {
    final onsetId = id ~/ 402;
    final rhymeId = (id % 402) ~/ 6;
    final toneId = id % 6;

    final onset = onsets[onsetId];
    final rhyme = rhymeId >= 54
        ? specialRhymes[rhymeId - 54]
        : '${nuclei[rhymeId ~/ 9]}${codas[rhymeId % 9]}';
    return '$onset$rhyme${toneId + 1}';
  }

  /// Strips trailing tone digits (`1`–`6`) from a Jyutping syllable.
  ///
  /// Example: `gon1` -> `gon`, `ngau4` -> `ngau`.
  static String stripTone(String jyutping) {
    if (jyutping.isEmpty) return jyutping;
    final last = jyutping.codeUnitAt(jyutping.length - 1);
    if (last >= 49 && last <= 54) {
      return jyutping.substring(0, jyutping.length - 1);
    }
    return jyutping;
  }
}
