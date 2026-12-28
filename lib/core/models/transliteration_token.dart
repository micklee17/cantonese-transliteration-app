import 'transliteration_mode.dart';

/// A single character unit produced by the Cantonese transliteration pipeline.
class TransliterationToken {
  const TransliterationToken({
    required this.character,
    required this.isCjk,
    this.jyutping,
    this.tonelessJyutping,
    this.mandarinPinyin,
    this.phraseGroupId,
  });

  /// Original single character (Chinese character, Latin letter, digit, space, or punctuation).
  final String character;

  /// Whether this token has a Cantonese pronunciation reading.
  final bool isCjk;

  /// Standard Jyutping with tone number (e.g. `gon1`). Null for punctuation/non-CJK.
  final String? jyutping;

  /// Toneless Jyutping syllable (e.g. `gon`). Null for punctuation/non-CJK.
  final String? tonelessJyutping;

  /// Mandarin Pinyin approximation of Cantonese (e.g. `gon`, `ngao`, `ba`).
  final String? mandarinPinyin;

  /// Optional ID linking characters matched together as a single G2P phrase.
  final int? phraseGroupId;

  /// Returns the display ruby annotation for the requested [mode].
  String? annotationFor(TransliterationMode mode) {
    switch (mode) {
      case TransliterationMode.mandarinPinyin:
        return mandarinPinyin;
      case TransliterationMode.jyutping:
        return jyutping;
    }
  }

  @override
  String toString() =>
      'TransliterationToken($character -> $mandarinPinyin [$jyutping])';
}
