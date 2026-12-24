import 'dart:convert';
import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/g2p_trie.dart';
import 'package:cantonese_transliteration_app/core/engine/hybrid_cantonese_preprocessor.dart';
import 'package:cantonese_transliteration_app/core/engine/jyutping_codec.dart';

bool _isCjkRune(int cp) {
  return (cp >= 0x3400 && cp <= 0x4DBF) ||
      (cp >= 0x4E00 && cp <= 0x9FFF) ||
      (cp >= 0xF900 && cp <= 0xFAFF) ||
      (cp >= 0x20000 && cp <= 0x2CEAF);
}

void main() {
  final errors = <String>[];

  final trieText = File('assets/data/trie.txt').readAsStringSync();
  final overridesText =
      File('assets/data/phrase_overrides.json').readAsStringSync();
  final cacheText =
      File('assets/data/colloquial_cache.json').readAsStringSync();
  final syllableMapText =
      File('assets/data/jyutping_to_mandarin_pinyin.json').readAsStringSync();
  final rulesText =
      File('assets/data/l1_l2_deterministic_rules.json').readAsStringSync();
  final safeS2tText =
      File('assets/data/safe_s2t_table.json').readAsStringSync();

  final overrides = jsonDecode(overridesText) as Map<String, dynamic>;
  final cache = jsonDecode(cacheText) as Map<String, dynamic>;
  final syllableMap =
      (jsonDecode(syllableMapText) as Map<String, dynamic>).keys.toSet();

  // 1. Validate phrase_overrides.json
  if (overrides.length < 300) {
    errors.add(
      'phrase_overrides.json has ${overrides.length} entries; expected >= 300.',
    );
  }

  final validJyutping = RegExp(r'^[a-z]+[1-6]$');
  overrides.forEach((phrase, value) {
    if (phrase.trim().isEmpty || value is! String || value.trim().isEmpty) {
      errors.add('Invalid empty entry in phrase_overrides.json: "$phrase"');
      return;
    }
    final syllables = value
        .trim()
        .split(RegExp(r'\s+'))
        .where((s) => s.isNotEmpty)
        .toList(growable: false);
    if (syllables.length != phrase.runes.length) {
      errors.add(
        'Rune/syllable count mismatch in phrase_overrides.json: '
        '"$phrase" (${phrase.runes.length}) vs "$value" (${syllables.length})',
      );
      return;
    }
    for (final s in syllables) {
      if (!validJyutping.hasMatch(s)) {
        errors.add('Malformed Jyutping "$s" for "$phrase"');
        continue;
      }
      final toneless = JyutpingCodec.stripTone(s);
      if (!syllableMap.contains(toneless)) {
        errors.add('Unknown toneless syllable "$toneless" for "$phrase"');
      }
    }
  });

  // 2. Validate colloquial_cache.json count and trie.txt pronunciation coverage
  if (cache.length < 1000 || cache.length > 1500) {
    errors.add(
      'colloquial_cache.json has ${cache.length} entries; expected 1000..1500.',
    );
  }

  final pureTrie = CantoneseG2pTrie.fromData(trieContent: trieText);
  var unmatchedCharCount = 0;

  cache.forEach((key, value) {
    if (key.trim().isEmpty || value is! String || value.trim().isEmpty) {
      errors.add('Invalid empty entry in colloquial_cache.json: "$key"');
      return;
    }
    final matches = pureTrie.convert(value);
    for (final match in matches) {
      final cp = match.character.runes.first;
      if (_isCjkRune(cp) && match.jyutping == null) {
        unmatchedCharCount++;
        errors.add(
          'Silent/unmatched CJK character "${match.character}" '
          '(U+${cp.toRadixString(16).toUpperCase()}) in value "$value" '
          'for key "$key"',
        );
      }
    }
  });

  // 3. Closed-loop L0/L1 non-interference verification (with V2.2 rules + safe_s2t)
  final rulesDecoded = jsonDecode(rulesText) as Map<String, dynamic>;
  final safeS2tDecoded = jsonDecode(safeS2tText) as Map<String, dynamic>;
  if ((rulesDecoded['l1_hk_lexical_postguard'] as List?)?.isEmpty ?? true) {
    errors.add('l1_l2_deterministic_rules.json missing l1_hk_lexical_postguard');
  }
  if ((safeS2tDecoded['chars'] as Map?)?.isEmpty ?? true) {
    errors.add('safe_s2t_table.json missing chars map');
  }

  final preprocessor = HybridCantonesePreprocessor.fromJsonStrings(
    phraseOverridesJson: overridesText,
    colloquialCacheJson: cacheText,
    deterministicRulesJson: rulesText,
    safeS2tTableJson: safeS2tText,
  );

  var whitelistFailures = 0;
  for (final phrase in overrides.keys) {
    final outcome = preprocessor.preprocessDetailedSync(phrase);
    if (outcome.stage != PreprocessStage.whitelist || outcome.text != phrase) {
      whitelistFailures++;
      errors.add(
        'Whitelist entity "$phrase" was not preserved by L0 '
        '(stage=${outcome.stage}, output="${outcome.text}")',
      );
    }
  }

  var cacheInterferenceCount = 0;
  cache.forEach((key, value) {
    if (value is! String) return;
    final outcome = preprocessor.preprocessDetailedSync(key);
    if (outcome.stage != PreprocessStage.colloquialCache ||
        outcome.text != value.trim()) {
      cacheInterferenceCount++;
      errors.add(
        'Cache key "$key" failed L1 lookup '
        '(stage=${outcome.stage}, expected="$value", got="${outcome.text}")',
      );
    }
  });

  stdout.writeln('=== Cantonese Asset Closed-Loop Validation ===');
  stdout.writeln('phrase_overrides.json entries : ${overrides.length}');
  stdout.writeln('colloquial_cache.json entries : ${cache.length}');
  stdout.writeln('Unmatched CJK chars in trie   : $unmatchedCharCount');
  stdout.writeln('L0 whitelist failures         : $whitelistFailures');
  stdout.writeln('L0/L1 interference conflicts  : $cacheInterferenceCount');

  if (errors.isNotEmpty) {
    stderr.writeln('\nValidation FAILED with ${errors.length} issue(s):');
    for (final err in errors.take(40)) {
      stderr.writeln('  - $err');
    }
    if (errors.length > 40) {
      stderr.writeln('  ... and ${errors.length - 40} more.');
    }
    exit(1);
  }

  stdout.writeln('Validation PASSED: 0 errors.');
}
