import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(webRoot, '..');
const srcDir = path.join(repoRoot, 'assets', 'data');
const dstDir = path.join(webRoot, 'public', 'data');

fs.mkdirSync(dstDir, { recursive: true });

const files = [
  'trie.txt',
  'jyutping_to_mandarin_pinyin.json',
  'phrase_overrides.json',
  'colloquial_cache.json',
  'l1_l2_deterministic_rules.json',
  'safe_s2t_table.json',
  'LICENSE_TOJYUTPING.txt',
];

for (const name of files) {
  const src = path.join(srcDir, name);
  const dst = path.join(dstDir, name);
  if (!fs.existsSync(src)) {
    throw new Error(`Missing shared data asset: ${src}`);
  }
  fs.copyFileSync(src, dst);
}

console.log(`Synced ${files.length} shared assets -> web_app/public/data/`);
