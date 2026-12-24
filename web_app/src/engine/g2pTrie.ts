import { decodeJyutpingId } from './jyutpingCodec.ts';

export interface G2pMatch {
  readonly character: string;
  readonly jyutping: string | null;
  readonly phraseGroupId: number;
}

class TrieNode {
  children = new Map<number, TrieNode>();
  syllables: readonly string[] | null = null;
}

function toCodePoints(str: string): number[] {
  const cps: number[] = [];
  for (let i = 0; i < str.length; ) {
    const cp = str.codePointAt(i)!;
    cps.push(cp);
    i += cp > 0xffff ? 2 : 1;
  }
  return cps;
}

/**
 * Local Cantonese G2P engine backed by `ToJyutping/trie.txt` with
 * Maximum Forward Matching (longest-match) phrase segmentation.
 * Uses Unicode code points throughout so CJK Extension B+ chars work cleanly.
 */
export class CantoneseG2pTrie {
  private readonly root: TrieNode;

  private constructor(root: TrieNode) {
    this.root = root;
  }

  static fromData(
    trieContent: string,
    phraseOverridesJson?: string,
  ): CantoneseG2pTrie {
    const root = new TrieNode();
    CantoneseG2pTrie.parseToJyutpingTrie(trieContent, root);

    if (phraseOverridesJson && phraseOverridesJson.trim().length > 0) {
      const decoded = JSON.parse(phraseOverridesJson) as Record<string, unknown>;
      for (const [phrase, value] of Object.entries(decoded)) {
        if (typeof value === 'string') {
          const syllables = value
            .trim()
            .split(/\s+/)
            .filter((s) => s.length > 0);
          CantoneseG2pTrie.insertOverride(root, phrase, syllables);
        }
      }
    }

    return new CantoneseG2pTrie(root);
  }

  private static parseToJyutpingTrie(content: string, root: TrieNode): void {
    const runes = toCodePoints(content);
    const length = runes.length;
    if (length < 2) return;

    const nodeStack: TrieNode[] = [root];
    const depthStack: number[] = [0];
    let i = 1; // Skip opening '{'

    while (nodeStack.length > 0 && i < length) {
      const startI = i;
      let node = nodeStack[nodeStack.length - 1]!;
      let depth = depthStack[depthStack.length - 1]!;

      while (i < length && runes[i]! >= 256) {
        const cp = runes[i]!;
        let next = node.children.get(cp);
        if (!next) {
          next = new TrieNode();
          node.children.set(cp, next);
        }
        node = next;
        i++;
        depth++;
      }

      let firstReading: string[] | null = null;
      while (depth > 0 && i < length && runes[i]! < 123) {
        let matchedChars = 0;
        const syllables: string[] = [];
        let pendingCompound = '';
        while (matchedChars < depth && i + 1 < length) {
          const id = (runes[i]! - 33) * 90 + (runes[i + 1]! - 33);
          const decoded = decodeJyutpingId(id);
          i += 2;
          if (i < length && runes[i] === 126 /* '~' */) {
            pendingCompound = pendingCompound
              ? `${pendingCompound} ${decoded}`
              : decoded;
            i++;
          } else {
            syllables.push(
              pendingCompound ? `${pendingCompound} ${decoded}` : decoded,
            );
            pendingCompound = '';
            matchedChars++;
          }
        }
        if (firstReading === null) {
          firstReading = syllables;
        }
      }

      if (firstReading !== null && firstReading.length > 0) {
        node.syllables = firstReading;
      }

      if (i < length && runes[i] === 123 /* '{' */) {
        i++;
        nodeStack.push(node);
        depthStack.push(depth);
      } else if (i < length && runes[i] === 125 /* '}' */) {
        i++;
        nodeStack.pop();
        depthStack.pop();
      } else if (i === startI) {
        break;
      }
    }
  }

  private static insertOverride(
    root: TrieNode,
    phrase: string,
    syllables: readonly string[],
  ): void {
    const codePoints = toCodePoints(phrase);
    if (codePoints.length === 0 || codePoints.length !== syllables.length) {
      return;
    }
    let node = root;
    for (const cp of codePoints) {
      let next = node.children.get(cp);
      if (!next) {
        next = new TrieNode();
        node.children.set(cp, next);
      }
      node = next;
    }
    node.syllables = [...syllables];
  }

  addOverride(phrase: string, syllables: readonly string[]): void {
    CantoneseG2pTrie.insertOverride(this.root, phrase, syllables);
  }

  convert(text: string): G2pMatch[] {
    const codePoints = toCodePoints(text);
    const results: G2pMatch[] = [];
    let i = 0;
    let phraseGroup = 0;

    while (i < codePoints.length) {
      let node = this.root;
      let bestSyllables: readonly string[] | null = null;
      let bestEnd = i;

      for (let j = i; j < codePoints.length; j++) {
        const next = node.children.get(codePoints[j]!);
        if (!next) break;
        node = next;
        if (node.syllables !== null) {
          bestSyllables = node.syllables;
          bestEnd = j;
        }
      }

      if (bestSyllables === null) {
        results.push({
          character: String.fromCodePoint(codePoints[i]!),
          jyutping: null,
          phraseGroupId: phraseGroup++,
        });
        i++;
      } else {
        const matchedLen = bestEnd - i + 1;
        for (let offset = 0; offset < matchedLen; offset++) {
          const syllable =
            offset < bestSyllables.length
              ? bestSyllables[offset]!
              : bestSyllables[bestSyllables.length - 1]!;
          results.push({
            character: String.fromCodePoint(codePoints[i + offset]!),
            jyutping: syllable,
            phraseGroupId: phraseGroup,
          });
        }
        phraseGroup++;
        i = bestEnd + 1;
      }
    }

    return results;
  }
}
