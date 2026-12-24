import 'transliteration_mode.dart';
import 'transliteration_token.dart';

/// Complete output of running a string through the transliteration pipeline.
class TransliterationResult {
  const TransliterationResult({
    required this.sourceText,
    required this.processedText,
    required this.tokens,
  });

  /// Raw input text before any preprocessing.
  final String sourceText;

  /// Text after preprocessing (identical to [sourceText] in MVP; colloquial Cantonese in V2).
  final String processedText;

  /// Per-character tokens with aligned Cantonese annotations.
  final List<TransliterationToken> tokens;

  /// Space-separated transliteration string for copying or assertions.
  ///
  /// Example: "聽完的人 請你扮傻" -> "ting yun di yan cing nei ban so"
  String formattedPronunciation({
    TransliterationMode mode = TransliterationMode.mandarinPinyin,
  }) {
    final parts = <String>[];
    for (final token in tokens) {
      final reading = token.annotationFor(mode);
      if (reading != null && reading.isNotEmpty) {
        parts.add(reading);
      }
    }
    return parts.join(' ');
  }

  /// Line-by-line formatted text pairing original Chinese with its transliteration.
  String formattedCopyText({
    TransliterationMode mode = TransliterationMode.mandarinPinyin,
  }) {
    final pron = formattedPronunciation(mode: mode);
    if (pron.isEmpty) return processedText;
    return '$processedText\n$pron';
  }
}
