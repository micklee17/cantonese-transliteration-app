/**
 * Pure TypeScript BPE tokenizer matching HuggingFace `tokenizer.json` for the
 * pruned 18,048-token `t5gemma-2-270m-hk-cantonese` model.
 * Exact port of `lib/core/engine/t5gemma2_bpe_tokenizer.dart`.
 */

const PAIR_SEP = '\u0000';
const SPACE_MARKER = '▁'; // U+2581

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: false });

export interface TokenizerJson {
  model?: {
    vocab?: Record<string, number>;
    merges?: Array<[string, string] | string>;
    unk_token?: string;
  };
  added_tokens?: Array<{
    content?: string;
    id?: number;
    special?: boolean;
  }>;
}

export class T5Gemma2BpeTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: Map<number, string>;
  private readonly mergeRanks: Map<string, number>;
  private readonly specialTokenIds: Set<number>;
  private readonly addedTokenMap: Map<string, number>;
  private readonly addedTokensSorted: string[];

  readonly bosId: number;
  readonly eosId: number;
  readonly padId: number;
  readonly unkId: number;

  private constructor(params: {
    vocab: Map<string, number>;
    idToToken: Map<number, string>;
    mergeRanks: Map<string, number>;
    specialTokenIds: Set<number>;
    addedTokenMap: Map<string, number>;
    addedTokensSorted: string[];
    bosId: number;
    eosId: number;
    padId: number;
    unkId: number;
  }) {
    this.vocab = params.vocab;
    this.idToToken = params.idToToken;
    this.mergeRanks = params.mergeRanks;
    this.specialTokenIds = params.specialTokenIds;
    this.addedTokenMap = params.addedTokenMap;
    this.addedTokensSorted = params.addedTokensSorted;
    this.bosId = params.bosId;
    this.eosId = params.eosId;
    this.padId = params.padId;
    this.unkId = params.unkId;
  }

  static fromJsonString(jsonContent: string): T5Gemma2BpeTokenizer {
    return T5Gemma2BpeTokenizer.fromJsonMap(JSON.parse(jsonContent) as TokenizerJson);
  }

  static fromJsonMap(data: TokenizerJson): T5Gemma2BpeTokenizer {
    const model = data.model ?? {};
    const rawVocab = model.vocab ?? {};
    const rawMerges = model.merges ?? [];
    const rawAdded = data.added_tokens ?? [];

    const vocab = new Map<string, number>();
    const idToToken = new Map<number, string>();
    for (const [token, rawId] of Object.entries(rawVocab)) {
      if (typeof rawId === 'number') {
        vocab.set(token, rawId);
        idToToken.set(rawId, token);
      }
    }

    const mergeRanks = new Map<string, number>();
    for (let rank = 0; rank < rawMerges.length; rank++) {
      const entry = rawMerges[rank]!;
      if (Array.isArray(entry) && entry.length >= 2) {
        mergeRanks.set(`${String(entry[0])}${PAIR_SEP}${String(entry[1])}`, rank);
      } else if (typeof entry === 'string') {
        const splitIdx = entry.indexOf(' ');
        if (splitIdx > 0 && splitIdx + 1 < entry.length) {
          const left = entry.slice(0, splitIdx);
          const right = entry.slice(splitIdx + 1);
          mergeRanks.set(`${left}${PAIR_SEP}${right}`, rank);
        }
      }
    }

    const specialTokenIds = new Set<number>();
    const addedTokenMap = new Map<string, number>();
    for (const item of rawAdded) {
      if (!item || typeof item.content !== 'string' || typeof item.id !== 'number') {
        continue;
      }
      addedTokenMap.set(item.content, item.id);
      if (!idToToken.has(item.id)) idToToken.set(item.id, item.content);
      if (!vocab.has(item.content)) vocab.set(item.content, item.id);
      if (item.special === true) specialTokenIds.add(item.id);
    }

    const addedTokensSorted = Array.from(addedTokenMap.keys()).sort(
      (a, b) => b.length - a.length,
    );

    const bosId = vocab.get('<bos>') ?? addedTokenMap.get('<bos>') ?? 2;
    const eosId = vocab.get('<eos>') ?? addedTokenMap.get('<eos>') ?? 1;
    const padId = vocab.get('<pad>') ?? addedTokenMap.get('<pad>') ?? 0;
    const unkToken = model.unk_token ?? '<unk>';
    const unkId = vocab.get(unkToken) ?? addedTokenMap.get(unkToken) ?? 3;
    specialTokenIds.add(padId);
    specialTokenIds.add(eosId);
    specialTokenIds.add(bosId);
    specialTokenIds.add(unkId);

    return new T5Gemma2BpeTokenizer({
      vocab,
      idToToken,
      mergeRanks,
      specialTokenIds,
      addedTokenMap,
      addedTokensSorted,
      bosId,
      eosId,
      padId,
      unkId,
    });
  }

  get vocabSize(): number {
    return this.vocab.size;
  }

  get mergeCount(): number {
    return this.mergeRanks.size;
  }

  encode(text: string, addSpecialTokens = true): number[] {
    const ids: number[] = addSpecialTokens ? [this.bosId] : [];
    if (!text) return ids;

    if (!text.includes('<') && !text.includes('[')) {
      this.encodeSegment(text, ids);
      return ids;
    }

    let cursor = 0;
    let plainStart = 0;
    while (cursor < text.length) {
      let matchedAdded: string | null = null;
      const ch = text[cursor];
      if (ch === '<' || ch === '[') {
        for (const candidate of this.addedTokensSorted) {
          if (text.startsWith(candidate, cursor)) {
            matchedAdded = candidate;
            break;
          }
        }
      }
      if (matchedAdded !== null) {
        if (cursor > plainStart) {
          this.encodeSegment(text.slice(plainStart, cursor), ids);
        }
        const addedId = this.addedTokenMap.get(matchedAdded);
        if (addedId !== undefined) ids.push(addedId);
        cursor += matchedAdded.length;
        plainStart = cursor;
      } else {
        cursor++;
      }
    }

    if (plainStart < text.length) {
      this.encodeSegment(text.slice(plainStart), ids);
    }
    return ids;
  }

  private encodeSegment(segment: string, outIds: number[]): void {
    if (!segment) return;
    const normalized = segment.replaceAll(' ', SPACE_MARKER);
    let symbols: string[] = [];

    for (const ch of Array.from(normalized)) {
      if (this.vocab.has(ch)) {
        symbols.push(ch);
      } else {
        const bytes = textEncoder.encode(ch);
        for (const b of bytes) {
          symbols.push(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
        }
      }
    }

    while (symbols.length >= 2) {
      let bestRank: number | null = null;
      let bestLeft: string | null = null;
      let bestRight: string | null = null;

      for (let i = 0; i < symbols.length - 1; i++) {
        const left = symbols[i]!;
        const right = symbols[i + 1]!;
        const rank = this.mergeRanks.get(`${left}${PAIR_SEP}${right}`);
        if (rank !== undefined && (bestRank === null || rank < bestRank)) {
          bestRank = rank;
          bestLeft = left;
          bestRight = right;
        }
      }

      if (bestLeft === null || bestRight === null) break;

      const merged = `${bestLeft}${bestRight}`;
      const nextSymbols: string[] = [];
      let i = 0;
      while (i < symbols.length) {
        if (
          i + 1 < symbols.length &&
          symbols[i] === bestLeft &&
          symbols[i + 1] === bestRight
        ) {
          nextSymbols.push(merged);
          i += 2;
        } else {
          nextSymbols.push(symbols[i]!);
          i += 1;
        }
      }
      symbols = nextSymbols;
    }

    for (const sym of symbols) {
      outIds.push(this.vocab.get(sym) ?? this.unkId);
    }
  }

  decode(ids: readonly number[], skipSpecialTokens = true): string {
    if (ids.length === 0) return '';
    const out: string[] = [];
    let byteBuf: number[] = [];

    const flushBytes = () => {
      if (byteBuf.length === 0) return;
      out.push(textDecoder.decode(new Uint8Array(byteBuf)));
      byteBuf = [];
    };

    for (const id of ids) {
      if (skipSpecialTokens && this.specialTokenIds.has(id)) continue;
      const token = this.idToToken.get(id);
      if (token === undefined) continue;

      const byteVal = parseByteFallbackToken(token);
      if (byteVal !== null) {
        byteBuf.push(byteVal);
        continue;
      }
      flushBytes();
      out.push(token.replaceAll(SPACE_MARKER, ' '));
    }

    flushBytes();
    return out.join('');
  }
}

function parseByteFallbackToken(token: string): number | null {
  if (token.length !== 6 || !token.startsWith('<0x') || !token.endsWith('>')) {
    return null;
  }
  const parsed = Number.parseInt(token.slice(3, 5), 16);
  return Number.isNaN(parsed) ? null : parsed;
}
