import 'dart:convert';

/// Pure Dart BPE tokenizer compatible with HuggingFace `tokenizer.json`
/// exported for the pruned 18,048-token V2.2 `T5Gemma-2-270m` model.
///
/// Supports:
/// - SentencePiece-style space normalization (`" "` -> `"▁"`, U+2581)
/// - 10,348 BPE merge ranks
/// - `<0x00>..<0xFF>` UTF-8 byte-fallback tokens for OOV / astral code points
/// - Special/added token matching and `skipSpecialTokens` decoding
class T5Gemma2BpeTokenizer {
  T5Gemma2BpeTokenizer._(
    this._vocab,
    this._idToToken,
    this._mergeRanks,
    this._specialTokenIds,
    this._addedTokenMap,
    this._addedTokensSorted, {
    required this.bosId,
    required this.eosId,
    required this.padId,
    required this.unkId,
  });

  /// Parses a HuggingFace `tokenizer.json` string.
  factory T5Gemma2BpeTokenizer.fromJsonString(String jsonContent) {
    final decoded = jsonDecode(jsonContent) as Map<String, dynamic>;
    return T5Gemma2BpeTokenizer.fromJsonMap(decoded);
  }

  /// Builds a tokenizer from a decoded `tokenizer.json` JSON map.
  factory T5Gemma2BpeTokenizer.fromJsonMap(Map<String, dynamic> data) {
    final model = data['model'] as Map<String, dynamic>? ?? <String, dynamic>{};
    final rawVocab =
        model['vocab'] as Map<String, dynamic>? ?? <String, dynamic>{};
    final rawMerges = model['merges'] as List<dynamic>? ?? <dynamic>[];
    final rawAdded = data['added_tokens'] as List<dynamic>? ?? <dynamic>[];

    final vocab = <String, int>{};
    final idToToken = <int, String>{};
    rawVocab.forEach((token, rawId) {
      if (rawId is num) {
        final id = rawId.toInt();
        vocab[token] = id;
        idToToken[id] = token;
      }
    });

    final mergeRanks = <String, int>{};
    for (var rank = 0; rank < rawMerges.length; rank++) {
      final entry = rawMerges[rank];
      if (entry is List && entry.length >= 2) {
        final left = entry[0].toString();
        final right = entry[1].toString();
        mergeRanks['$left$_pairSeparator$right'] = rank;
      } else if (entry is String) {
        final splitIdx = entry.indexOf(' ');
        if (splitIdx > 0 && splitIdx + 1 < entry.length) {
          final left = entry.substring(0, splitIdx);
          final right = entry.substring(splitIdx + 1);
          mergeRanks['$left$_pairSeparator$right'] = rank;
        }
      }
    }

    final specialTokenIds = <int>{};
    final addedTokenMap = <String, int>{};
    for (final item in rawAdded) {
      if (item is! Map<String, dynamic>) continue;
      final content = item['content'] as String?;
      final rawId = item['id'];
      if (content == null || rawId is! num) continue;
      final id = rawId.toInt();
      addedTokenMap[content] = id;
      idToToken.putIfAbsent(id, () => content);
      vocab.putIfAbsent(content, () => id);
      if (item['special'] == true) {
        specialTokenIds.add(id);
      }
    }

    final addedTokensSorted = addedTokenMap.keys.toList(growable: false)
      ..sort((a, b) => b.length.compareTo(a.length));

    final bosId = vocab['<bos>'] ?? addedTokenMap['<bos>'] ?? 2;
    final eosId = vocab['<eos>'] ?? addedTokenMap['<eos>'] ?? 1;
    final padId = vocab['<pad>'] ?? addedTokenMap['<pad>'] ?? 0;
    final unkToken = model['unk_token'] as String? ?? '<unk>';
    final unkId = vocab[unkToken] ?? addedTokenMap[unkToken] ?? 3;

    // Ensure core special tokens are flagged even if missing from added_tokens.
    specialTokenIds.addAll(<int>[padId, eosId, bosId, unkId]);

    return T5Gemma2BpeTokenizer._(
      Map<String, int>.unmodifiable(vocab),
      Map<int, String>.unmodifiable(idToToken),
      Map<String, int>.unmodifiable(mergeRanks),
      Set<int>.unmodifiable(specialTokenIds),
      Map<String, int>.unmodifiable(addedTokenMap),
      List<String>.unmodifiable(addedTokensSorted),
      bosId: bosId,
      eosId: eosId,
      padId: padId,
      unkId: unkId,
    );
  }

  static const String _pairSeparator = '\u0000';
  static const String _spaceMarker = '▁'; // U+2581

  final Map<String, int> _vocab;
  final Map<int, String> _idToToken;
  final Map<String, int> _mergeRanks;
  final Set<int> _specialTokenIds;
  final Map<String, int> _addedTokenMap;
  final List<String> _addedTokensSorted;

  final int bosId;
  final int eosId;
  final int padId;
  final int unkId;

  /// Total number of vocabulary tokens loaded.
  int get vocabSize => _vocab.length;

  /// Number of BPE merge pairs loaded.
  int get mergeCount => _mergeRanks.length;

  /// Encodes [text] into token IDs.
  ///
  /// When [addSpecialTokens] is `true`, prepends [bosId] (`<bos>` = 2), matching
  /// the Gemma `TemplateProcessing` post-processor in `tokenizer.json`.
  List<int> encode(String text, {bool addSpecialTokens = true}) {
    final ids = <int>[if (addSpecialTokens) bosId];
    if (text.isEmpty) {
      return ids;
    }

    // Fast path: avoid scanning all 278 added tokens when no delimiter exists.
    if (!text.contains('<') && !text.contains('[')) {
      _encodeSegment(text, ids);
      return ids;
    }

    var cursor = 0;
    var plainStart = 0;
    while (cursor < text.length) {
      String? matchedAdded;
      final ch = text[cursor];
      if (ch == '<' || ch == '[') {
        for (final candidate in _addedTokensSorted) {
          if (text.startsWith(candidate, cursor)) {
            matchedAdded = candidate;
            break;
          }
        }
      }

      if (matchedAdded != null) {
        if (cursor > plainStart) {
          _encodeSegment(text.substring(plainStart, cursor), ids);
        }
        final addedId = _addedTokenMap[matchedAdded];
        if (addedId != null) {
          ids.add(addedId);
        }
        cursor += matchedAdded.length;
        plainStart = cursor;
      } else {
        cursor++;
      }
    }

    if (plainStart < text.length) {
      _encodeSegment(text.substring(plainStart), ids);
    }

    return ids;
  }

  void _encodeSegment(String segment, List<int> outIds) {
    if (segment.isEmpty) return;

    final normalized = segment.replaceAll(' ', _spaceMarker);
    var symbols = <String>[];

    // Iterate over Unicode scalar values so astral code points (e.g. 𨋢) are
    // encoded as intact multi-byte UTF-8 sequences rather than UTF-16 halves.
    for (final cp in normalized.runes) {
      final ch = String.fromCharCode(cp);
      if (_vocab.containsKey(ch)) {
        symbols.add(ch);
      } else {
        final bytes = utf8.encode(ch);
        for (final b in bytes) {
          symbols.add(
            '<0x${b.toRadixString(16).toUpperCase().padLeft(2, '0')}>',
          );
        }
      }
    }

    while (symbols.length >= 2) {
      int? bestRank;
      String? bestLeft;
      String? bestRight;

      for (var i = 0; i < symbols.length - 1; i++) {
        final left = symbols[i];
        final right = symbols[i + 1];
        final rank = _mergeRanks['$left$_pairSeparator$right'];
        if (rank != null && (bestRank == null || rank < bestRank)) {
          bestRank = rank;
          bestLeft = left;
          bestRight = right;
        }
      }

      if (bestLeft == null || bestRight == null) {
        break;
      }

      final merged = '$bestLeft$bestRight';
      final nextSymbols = <String>[];
      var i = 0;
      while (i < symbols.length) {
        if (i + 1 < symbols.length &&
            symbols[i] == bestLeft &&
            symbols[i + 1] == bestRight) {
          nextSymbols.add(merged);
          i += 2;
        } else {
          nextSymbols.add(symbols[i]);
          i += 1;
        }
      }
      symbols = nextSymbols;
    }

    for (final sym in symbols) {
      outIds.add(_vocab[sym] ?? unkId);
    }
  }

  /// Decodes a sequence of token [ids] back into text.
  ///
  /// Mirrors `tokenizer.json`'s decoder pipeline:
  /// `Replace("▁" -> " ")` -> `ByteFallback` -> `Fuse`.
  String decode(List<int> ids, {bool skipSpecialTokens = true}) {
    if (ids.isEmpty) return '';

    final out = StringBuffer();
    final byteBuf = <int>[];

    void flushBytes() {
      if (byteBuf.isEmpty) return;
      out.write(utf8.decode(byteBuf, allowMalformed: true));
      byteBuf.clear();
    }

    for (final id in ids) {
      if (skipSpecialTokens && _specialTokenIds.contains(id)) {
        continue;
      }
      final token = _idToToken[id];
      if (token == null) continue;

      final byteVal = _parseByteFallbackToken(token);
      if (byteVal != null) {
        byteBuf.add(byteVal);
        continue;
      }

      flushBytes();
      out.write(token.replaceAll(_spaceMarker, ' '));
    }

    flushBytes();
    return out.toString();
  }

  static int? _parseByteFallbackToken(String token) {
    if (token.length != 6 ||
        !token.startsWith('<0x') ||
        !token.endsWith('>')) {
      return null;
    }
    return int.tryParse(token.substring(3, 5), radix: 16);
  }
}
