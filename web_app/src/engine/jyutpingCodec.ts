/**
 * Decodes compact integer Jyutping syllable IDs from `ToJyutping/trie.txt`.
 * Format credit: CanCLID/ToJyutping (BSD 2-Clause License).
 */
export const JYUTPING_ONSETS = [
  '', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k',
  'ng', 'gw', 'kw', 'w', 'h', 'z', 'c', 's', 'j',
] as const;

export const JYUTPING_NUCLEI = ['aa', 'a', 'e', 'i', 'o', 'u'] as const;

export const JYUTPING_SPECIAL_RHYMES = [
  'oe', 'oen', 'oeng', 'oet', 'oek',
  'eoi', 'eon', 'eot',
  'yu', 'yun', 'yut',
  'm', 'ng',
] as const;

export const JYUTPING_CODAS = [
  '', 'i', 'u', 'm', 'n', 'ng', 'p', 't', 'k',
] as const;

export function decodeJyutpingId(id: number): string {
  const onsetId = Math.floor(id / 402);
  const rhymeId = Math.floor((id % 402) / 6);
  const toneId = id % 6;

  const onset = JYUTPING_ONSETS[onsetId] ?? '';
  const rhyme =
    rhymeId >= 54
      ? (JYUTPING_SPECIAL_RHYMES[rhymeId - 54] ?? '')
      : `${JYUTPING_NUCLEI[Math.floor(rhymeId / 9)] ?? ''}${JYUTPING_CODAS[rhymeId % 9] ?? ''}`;

  return `${onset}${rhyme}${toneId + 1}`;
}

export function stripJyutpingTone(jyutping: string): string {
  if (!jyutping) return jyutping;
  const last = jyutping.charCodeAt(jyutping.length - 1);
  if (last >= 49 && last <= 54) {
    return jyutping.slice(0, -1);
  }
  return jyutping;
}
