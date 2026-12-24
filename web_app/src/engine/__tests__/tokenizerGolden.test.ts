import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { T5Gemma2BpeTokenizer } from '../t5gemma2Tokenizer.ts';

const repoRoot = path.resolve(process.cwd(), '..');
const tokPath = path.join(
  repoRoot,
  'cantonese_converter_research',
  'v2_training',
  'exports',
  'v2_2_release',
  'tokenizer.json',
);
const goldenPath = path.join(repoRoot, 'test', 'fixtures', 't5gemma2_tokenizer_golden.json');

interface GoldenEntry {
  id: string;
  input: string;
  input_ids: number[];
  input_decoded: string;
  reference: string;
  reference_ids: number[];
  reference_decoded: string;
}

describe('T5Gemma2BpeTokenizer golden parity', () => {
  it('matches all 65 eval_mini input and reference IDs exactly', () => {
    const tokenizer = T5Gemma2BpeTokenizer.fromJsonString(fs.readFileSync(tokPath, 'utf-8'));
    const golden = JSON.parse(fs.readFileSync(goldenPath, 'utf-8')) as {
      eval_mini: GoldenEntry[];
    };

    expect(tokenizer.vocabSize).toBe(18048);
    expect(golden.eval_mini.length).toBe(65);

    for (const item of golden.eval_mini) {
      const inIds = tokenizer.encode(item.input, true);
      expect(inIds, `input_ids mismatch for ${item.id}`).toEqual(item.input_ids);
      expect(tokenizer.decode(inIds, true), `input_decoded mismatch for ${item.id}`).toBe(
        item.input_decoded,
      );

      const refIds = tokenizer.encode(item.reference, true);
      expect(refIds, `reference_ids mismatch for ${item.id}`).toEqual(item.reference_ids);
      expect(tokenizer.decode(refIds, true), `reference_decoded mismatch for ${item.id}`).toBe(
        item.reference_decoded,
      );
    }
  });
});
