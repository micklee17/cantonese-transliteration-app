import 'dart:convert';
import 'dart:io';

import 'package:cantonese_transliteration_app/core/engine/t5gemma2_bpe_tokenizer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  late T5Gemma2BpeTokenizer tokenizer;
  late Map<String, dynamic> golden;

  setUpAll(() {
    final tokJson = File(
      'cantonese_converter_research/v2_training/exports/v2_2_release/tokenizer.json',
    ).readAsStringSync();
    tokenizer = T5Gemma2BpeTokenizer.fromJsonString(tokJson);

    final goldenJson = File(
      'test/fixtures/t5gemma2_tokenizer_golden.json',
    ).readAsStringSync();
    golden = jsonDecode(goldenJson) as Map<String, dynamic>;
  });

  test('loads expected V2.2 vocab (18,048) and merge count (10,348)', () {
    expect(tokenizer.vocabSize, 18048);
    expect(tokenizer.mergeCount, 10348);
    expect(tokenizer.padId, 0);
    expect(tokenizer.eosId, 1);
    expect(tokenizer.bosId, 2);
    expect(tokenizer.unkId, 3);
  });

  test('matches Python HF tokenizers 65/65 (100%) on eval_mini inputs & refs',
      () {
    final entries = golden['eval_mini'] as List<dynamic>;
    expect(entries.length, 65);

    for (final raw in entries) {
      final item = raw as Map<String, dynamic>;
      final id = item['id'] as String;
      final input = item['input'] as String;
      final expectedInputIds =
          (item['input_ids'] as List<dynamic>).cast<int>();
      final expectedInputDecoded = item['input_decoded'] as String;

      final actualInputIds = tokenizer.encode(input);
      expect(
        actualInputIds,
        expectedInputIds,
        reason: '[$id] input encode mismatch for "$input"',
      );
      expect(
        tokenizer.decode(actualInputIds),
        expectedInputDecoded,
        reason: '[$id] input decode mismatch for "$input"',
      );

      final reference = item['reference'] as String;
      final expectedRefIds =
          (item['reference_ids'] as List<dynamic>).cast<int>();
      final expectedRefDecoded = item['reference_decoded'] as String;

      final actualRefIds = tokenizer.encode(reference);
      expect(
        actualRefIds,
        expectedRefIds,
        reason: '[$id] reference encode mismatch for "$reference"',
      );
      expect(
        tokenizer.decode(actualRefIds),
        expectedRefDecoded,
        reason: '[$id] reference decode mismatch for "$reference"',
      );
    }
  });

  test('handles byte-fallback, whitespace, newlines, empty, and special tokens',
      () {
    final edgeCases = golden['edge_cases'] as List<dynamic>;
    for (final raw in edgeCases) {
      final item = raw as Map<String, dynamic>;
      final text = item['text'] as String;
      final expectedIds = (item['ids'] as List<dynamic>).cast<int>();
      final expectedSkip = item['decoded_skip_special'] as String;
      final expectedKeep = item['decoded_keep_special'] as String;

      final actualIds = tokenizer.encode(text);
      expect(actualIds, expectedIds, reason: 'Edge case encode: "$text"');
      expect(
        tokenizer.decode(actualIds, skipSpecialTokens: true),
        expectedSkip,
        reason: 'Edge case decode (skipSpecialTokens=true): "$text"',
      );
      expect(
        tokenizer.decode(actualIds, skipSpecialTokens: false),
        expectedKeep,
        reason: 'Edge case decode (skipSpecialTokens=false): "$text"',
      );
    }

    // Verify encode(addSpecialTokens: false) omits <bos>.
    expect(tokenizer.encode('乾炒牛河', addSpecialTokens: false), <int>[
      9702,
      10332,
      9182,
      9041,
    ]);
  });
}
