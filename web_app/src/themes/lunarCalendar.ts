/**
 * Lightweight Solar -> Lunar festival date lookup (2024–2035).
 * Stores exact Gregorian dates of Lunar New Year (正月初一) and Mid-Autumn (八月十五).
 */
export interface LunarFestivalDates {
  readonly cny: string; // YYYY-MM-DD (正月初一)
  readonly midAutumn: string; // YYYY-MM-DD (八月十五)
}

export const LUNAR_FESTIVALS_BY_YEAR: Readonly<Record<number, LunarFestivalDates>> = {
  2024: { cny: '2024-02-10', midAutumn: '2024-09-17' },
  2025: { cny: '2025-01-29', midAutumn: '2025-10-06' },
  2026: { cny: '2026-02-17', midAutumn: '2026-09-25' },
  2027: { cny: '2027-02-06', midAutumn: '2027-09-15' },
  2028: { cny: '2028-01-26', midAutumn: '2028-10-03' },
  2029: { cny: '2029-02-13', midAutumn: '2029-09-22' },
  2030: { cny: '2030-02-03', midAutumn: '2030-09-12' },
  2031: { cny: '2031-01-23', midAutumn: '2031-10-01' },
  2032: { cny: '2032-02-11', midAutumn: '2032-09-19' },
  2033: { cny: '2033-01-31', midAutumn: '2033-09-08' },
  2034: { cny: '2034-02-19', midAutumn: '2034-09-27' },
  2035: { cny: '2035-02-08', midAutumn: '2035-09-16' },
};

function toUtcDayNumber(y: number, m: number, d: number): number {
  return Math.floor(Date.UTC(y, m - 1, d) / 86_400_000);
}

function parseIsoDayNumber(iso: string): number {
  const [y, m, d] = iso.split('-').map((x) => Number.parseInt(x, 10));
  return toUtcDayNumber(y!, m!, d!);
}

export function isLunarNewYearWindow(date: Date): boolean {
  const today = toUtcDayNumber(date.getFullYear(), date.getMonth() + 1, date.getDate());
  for (const yr of [date.getFullYear(), date.getFullYear() + 1]) {
    const entry = LUNAR_FESTIVALS_BY_YEAR[yr];
    if (!entry) continue;
    const cnyDay = parseIsoDayNumber(entry.cny);
    // 臘月廿八 (~2-3 days before) through 正月十五 (14 days after)
    const diff = today - cnyDay;
    if (diff >= -3 && diff <= 14) return true;
  }
  return false;
}

export function isMidAutumnWindow(date: Date): boolean {
  const entry = LUNAR_FESTIVALS_BY_YEAR[date.getFullYear()];
  if (!entry) return false;
  const today = toUtcDayNumber(date.getFullYear(), date.getMonth() + 1, date.getDate());
  const midDay = parseIsoDayNumber(entry.midAutumn);
  const diff = today - midDay;
  // 八月十三 through 八月十六
  return diff >= -2 && diff <= 1;
}
