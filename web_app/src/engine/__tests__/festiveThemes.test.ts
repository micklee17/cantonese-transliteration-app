import { describe, expect, it } from 'vitest';
import {
  detectActiveFestival,
  getAvailableThemes,
  resolveActiveTheme,
} from '../../themes/festiveThemes.ts';

describe('Themes & festival-only visibility', () => {
  it('activates Christmas theme on 2026-12-24 and exposes 4 themes', () => {
    const date = new Date(2026, 11, 24);
    expect(detectActiveFestival(date)).toBe('christmas');
    expect(resolveActiveTheme('auto', date).id).toBe('christmas');
    expect(getAvailableThemes(date).map((t) => t.id)).toEqual([
      'clean',
      'cartoon',
      'geek-terminal',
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

  it('hides all festival themes and defaults to clean on ordinary days', () => {
    const date = new Date(2026, 5, 15);
    expect(detectActiveFestival(date)).toBeNull();
    expect(resolveActiveTheme('auto', date).id).toBe('clean');
    expect(getAvailableThemes(date).map((t) => t.id)).toEqual([
      'clean',
      'cartoon',
      'geek-terminal',
    ]);
    // Stored inactive festival theme falls back cleanly
    expect(resolveActiveTheme('christmas', date).id).toBe('clean');
  });

  it('respects permanent manual theme override even during a festival', () => {
    const date = new Date(2026, 11, 24);
    expect(resolveActiveTheme('clean', date).id).toBe('clean');
    expect(resolveActiveTheme('cartoon', date).id).toBe('cartoon');
    expect(resolveActiveTheme('geek-terminal', date).id).toBe('geek-terminal');
  });
});
