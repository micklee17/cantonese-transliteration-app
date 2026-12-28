/// Output transliteration notation modes.
///
/// MVP defaults to [mandarinPinyin]. [jyutping] is preserved on every token
/// so V2 can expose a display toggle without changing the engine pipeline.
enum TransliterationMode {
  /// Mandarin Pinyin approximation of Cantonese pronunciation
  /// (e.g. "乾炒牛河" -> "gon cao ngao ho").
  mandarinPinyin,

  /// Standard LSHK Jyutping with tone numbers (V2 roadmap)
  /// (e.g. "乾炒牛河" -> "gon1 caau2 ngau4 ho4").
  jyutping,
}
