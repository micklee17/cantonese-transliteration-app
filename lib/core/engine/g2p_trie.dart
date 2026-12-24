import 'dart:convert';

import 'jyutping_codec.dart';

/// A matched character with its resolved Cantonese Jyutping reading.
class G2pMatch {
  const G2pMatch({
    required this.character,
    required this.jyutping,
    required this.phraseGroupId,
  });

  final String character;
  final String? jyutping;
  final int phraseGroupId;
}

class _TrieNode {
  final Map<int, _TrieNode> children = <int, _TrieNode>{};

  /// Primary pronunciation list (one Jyutping syllable per character in phrase).
  List<String>? syllables;
}

/// Local Cantonese Grapheme-to-Phoneme (G2P) engine backed by a Trie with
/// Maximum Forward Matching (longest-match) phrase segmentation.
///
/// Handles both Traditional and Simplified Chinese, rare CJK Extension B
/// Cantonese characters (via Unicode code points / runes), and polyphone
/// disambiguation through phrase-level entries and curated overrides.
class CantoneseG2pTrie {
  CantoneseG2pTrie._(this._root);

  final _TrieNode _root;

  /// Parses `ToJyutping/trie.txt` format and applies optional phrase overrides
  /// (`phrase -> space-separated Jyutping syllables`).
  factory CantoneseG2pTrie.fromData({
    required String trieContent,
    String? phraseOverridesJson,
  }) {
    final root = _TrieNode();
    _parseToJyutpingTrie(trieContent, root);

    if (phraseOverridesJson != null && phraseOverridesJson.trim().isNotEmpty) {
      final decoded = jsonDecode(phraseOverridesJson) as Map<String, dynamic>;
      decoded.forEach((phrase, value) {
        if (value is String) {
          final syllables = value
              .trim()
              .split(RegExp(r'\s+'))
              .where((s) => s.isNotEmpty)
              .toList(growable: false);
          _insertOverride(root, phrase, syllables);
        }
      });
    }

    return CantoneseG2pTrie._(root);
  }

  static void _parseToJyutpingTrie(String content, _TrieNode root) {
    final runes = content.runes.toList(growable: false);
    final length = runes.length;
    if (length < 2) return;

    final nodeStack = <_TrieNode>[root];
    final depthStack = <int>[0];
    var i = 1; // Skip opening '{'

    while (nodeStack.isNotEmpty && i < length) {
      final startI = i;
      var node = nodeStack.last;
      var depth = depthStack.last;

      while (i < length && runes[i] >= 256) {
        node = node.children.putIfAbsent(runes[i], _TrieNode.new);
        i++;
        depth++;
      }

      List<String>? firstReading;
      while (depth > 0 && i < length && runes[i] < 123) {
        var matchedChars = 0;
        final syllables = <String>[];
        var pendingCompound = '';
        while (matchedChars < depth && i + 1 < length) {
          final id = (runes[i] - 33) * 90 + (runes[i + 1] - 33);
          final decoded = JyutpingCodec.decodeId(id);
          i += 2;
          if (i < length && runes[i] == 126 /* '~' */) {
            // Single character with multi-syllable reading (e.g. 瓩 -> cin1 ngaa5).
            pendingCompound =
                pendingCompound.isEmpty ? decoded : '$pendingCompound $decoded';
            i++;
          } else {
            syllables.add(
              pendingCompound.isEmpty ? decoded : '$pendingCompound $decoded',
            );
            pendingCompound = '';
            matchedChars++;
          }
        }
        // Keep the primary (highest-priority) reading from ToJyutping.
        firstReading ??= syllables;
      }

      if (firstReading != null && firstReading.isNotEmpty) {
        node.syllables = firstReading;
      }

      if (i < length && runes[i] == 123 /* '{' */) {
        i++;
        nodeStack.add(node);
        depthStack.add(depth);
      } else if (i < length && runes[i] == 125 /* '}' */) {
        i++;
        nodeStack.removeLast();
        depthStack.removeLast();
      } else if (i == startI) {
        // Safety guard against malformed/trailing bytes.
        break;
      }
    }
  }

  static void _insertOverride(
    _TrieNode root,
    String phrase,
    List<String> syllables,
  ) {
    final codePoints = phrase.runes.toList(growable: false);
    if (codePoints.isEmpty || codePoints.length != syllables.length) {
      return;
    }
    var node = root;
    for (final cp in codePoints) {
      node = node.children.putIfAbsent(cp, _TrieNode.new);
    }
    node.syllables = List<String>.unmodifiable(syllables);
  }

  /// Inserts or updates a custom phrase override at runtime.
  void addOverride(String phrase, List<String> syllables) {
    _insertOverride(_root, phrase, syllables);
  }

  /// Converts [text] into per-character [G2pMatch] entries using longest-match
  /// phrase segmentation.
  List<G2pMatch> convert(String text) {
    final codePoints = text.runes.toList(growable: false);
    final results = <G2pMatch>[];
    var i = 0;
    var phraseGroup = 0;

    while (i < codePoints.length) {
      var node = _root;
      List<String>? bestSyllables;
      var bestEnd = i;

      for (var j = i; j < codePoints.length; j++) {
        final next = node.children[codePoints[j]];
        if (next == null) break;
        node = next;
        if (node.syllables != null) {
          bestSyllables = node.syllables;
          bestEnd = j;
        }
      }

      if (bestSyllables == null) {
        results.add(
          G2pMatch(
            character: String.fromCharCode(codePoints[i]),
            jyutping: null,
            phraseGroupId: phraseGroup++,
          ),
        );
        i++;
      } else {
        final matchedLen = bestEnd - i + 1;
        for (var offset = 0; offset < matchedLen; offset++) {
          final syllable = offset < bestSyllables.length
              ? bestSyllables[offset]
              : bestSyllables.last;
          results.add(
            G2pMatch(
              character: String.fromCharCode(codePoints[i + offset]),
              jyutping: syllable,
              phraseGroupId: phraseGroup,
            ),
          );
        }
        phraseGroup++;
        i = bestEnd + 1;
      }
    }

    return results;
  }
}
