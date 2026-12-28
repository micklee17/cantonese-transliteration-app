export interface HistoryEntry {
  text: string;
  preview: string;
  ts: number;
}

const HISTORY_KEY = 'canton-dex.history';
const MAX_ITEMS = 15;

export function loadHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (x): x is HistoryEntry =>
          typeof x === 'object' &&
          x !== null &&
          typeof (x as HistoryEntry).text === 'string' &&
          typeof (x as HistoryEntry).preview === 'string',
      )
      .slice(0, MAX_ITEMS);
  } catch {
    return [];
  }
}

function saveHistory(items: HistoryEntry[]): void {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_ITEMS)));
  } catch {
    // ignore storage errors
  }
}

export function addHistoryEntry(text: string, preview: string): HistoryEntry[] {
  const cleanText = text.trim();
  if (!cleanText || Array.from(cleanText).length < 2) return loadHistory();
  const existing = loadHistory().filter((item) => item.text !== cleanText);
  const next: HistoryEntry[] = [
    { text: cleanText, preview: preview.trim(), ts: Date.now() },
    ...existing,
  ].slice(0, MAX_ITEMS);
  saveHistory(next);
  return next;
}

export function removeHistoryEntry(text: string): HistoryEntry[] {
  const next = loadHistory().filter((item) => item.text !== text);
  saveHistory(next);
  return next;
}

export function clearHistory(): HistoryEntry[] {
  saveHistory([]);
  return [];
}
