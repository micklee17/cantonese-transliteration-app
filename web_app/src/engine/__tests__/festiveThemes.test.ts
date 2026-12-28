import { describe, expect, it } from 'vitest';
import {
  detectActiveFestival,
  FESTIVE_THEMES,
  getAvailableThemes,
  resolveActiveTheme,
} from '../../themes/festiveThemes.ts';

describe('Themes & festival-only visibility', () => {
  it('activates Christmas theme on 2026-12-25 and exposes default + christmas', () => {
    const date = new Date(2026, 11, 25);
    expect(detectActiveFestival(date)).toBe('christmas');
    expect(resolveActiveTheme('auto', date).id).toBe('christmas');
    expect(getAvailableThemes(date).map((t) => t.id)).toEqual([
      'default',
      'christmas',
    ]);
  });

  it('activates Lunar New Year theme around 2026-02-17', () => {
    expect(detectActiveFestival(new Date(2026, 1, 15))).toBe('lunar-new-year');
    expect(detectActiveFestival(new Date(2026, 1, 17))).toBe('lunar-new-year');
    expect(detectActiveFestival(new Date(2026, 2, 1))).toBe('lunar-new-year');
  });

  it('activates Mid-Autumn theme around 2026-09-25', () => {
    expect(detectActiveFestival(new Date(2026, 8, 25))).toBe('mid-autumn');
  });

  it('activates Halloween and New Year windows', () => {
    expect(detectActiveFestival(new Date(2026, 9, 31))).toBe('halloween');
    expect(detectActiveFestival(new Date(2027, 0, 1))).toBe('new-year');
  });

  it('hides all festival themes and defaults to terminal on ordinary days', () => {
    const date = new Date(2026, 5, 15);
    expect(detectActiveFestival(date)).toBeNull();
    expect(resolveActiveTheme('auto', date).id).toBe('default');
    expect(getAvailableThemes(date).map((t) => t.id)).toEqual(['default']);
    // Stored inactive festival theme falls back cleanly
    expect(resolveActiveTheme('christmas', date).id).toBe('default');
  });

  it('handles legacy theme preferences and provides dark/light palettes', () => {
    const ordinary = new Date(2026, 5, 15);
    const xmas = new Date(2026, 11, 25);
    expect(resolveActiveTheme('clean', ordinary).id).toBe('default');
    expect(resolveActiveTheme('cartoon', xmas).id).toBe('christmas');
    expect(resolveActiveTheme('geek-terminal', xmas).id).toBe('default');
    for (const theme of Object.values(FESTIVE_THEMES)) {
      expect(theme.palettes.dark.bg).not.toBe(theme.palettes.light.bg);
      expect(theme.palettes.dark.text).not.toBe(theme.palettes.light.text);
    }
  });
});
