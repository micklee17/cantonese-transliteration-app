import { describe, expect, it } from 'vitest';
import { detectFestivalTheme, resolveActiveTheme } from '../../themes/festiveThemes.ts';

describe('Festive theme auto-detection', () => {
  it('activates Christmas theme on 2026-12-24', () => {
    expect(detectFestivalTheme(new Date(2026, 11, 24))).toBe('christmas');
    expect(resolveActiveTheme('auto', new Date(2026, 11, 24)).id).toBe('christmas');
  });

  it('activates Lunar New Year theme around 2026-02-17', () => {
    expect(detectFestivalTheme(new Date(2026, 1, 15))).toBe('lunar-new-year');
    expect(detectFestivalTheme(new Date(2026, 1, 17))).toBe('lunar-new-year');
    expect(detectFestivalTheme(new Date(2026, 2, 1))).toBe('lunar-new-year');
  });

  it('activates Mid-Autumn theme around 2026-09-25', () => {
    expect(detectFestivalTheme(new Date(2026, 8, 25))).toBe('mid-autumn');
  });

  it('activates Halloween and New Year windows', () => {
    expect(detectFestivalTheme(new Date(2026, 9, 31))).toBe('halloween');
    expect(detectFestivalTheme(new Date(2027, 0, 1))).toBe('new-year');
  });

  it('falls back to geek-terminal on ordinary days', () => {
    expect(detectFestivalTheme(new Date(2026, 5, 15))).toBe('geek-terminal');
  });

  it('respects manual theme override', () => {
    expect(resolveActiveTheme('halloween', new Date(2026, 11, 24)).id).toBe('halloween');
  });
});
