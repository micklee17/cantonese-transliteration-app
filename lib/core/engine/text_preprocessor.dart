/// Pre-processing stage before local G2P transliteration.
///
/// V2 Roadmap Extension Point:
/// Implement this interface with an optional LLM or rule-based colloquial
/// Cantonese rewriter (e.g. "這個多少錢" -> "呢個幾多錢") and inject it into
/// `TransliterationPipeline` without modifying the G2P engine or UI.
abstract class TextPreprocessor {
  /// Transforms [input] into the text that should be transliterated.
  Future<String> preprocess(String input);

  /// Synchronous fast-path for offline/instant preprocessors.
  String preprocessSync(String input);
}

/// Default MVP preprocessor: offline, zero-latency pass-through.
class PassThroughPreprocessor implements TextPreprocessor {
  const PassThroughPreprocessor();

  @override
  Future<String> preprocess(String input) async => input;

  @override
  String preprocessSync(String input) => input;
}
