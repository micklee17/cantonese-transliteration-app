import { isLunarNewYearWindow, isMidAutumnWindow } from './lunarCalendar.ts';

export type PermanentThemeId = 'clean' | 'cartoon' | 'geek-terminal';
export type FestivalThemeId =
  | 'christmas'
  | 'lunar-new-year'
  | 'new-year'
  | 'mid-autumn'
  | 'halloween';
export type ThemeId = PermanentThemeId | FestivalThemeId;
export type ThemePreference = 'auto' | ThemeId;

export interface FestiveTheme {
  readonly id: ThemeId;
  readonly label: string;
  readonly code: string;
  readonly icon: string;
  readonly isFestival: boolean;
  readonly supportsFx: boolean;
  readonly particleKind: 'none' | 'snow' | 'lantern' | 'firework' | 'moon' | 'bat' | 'matrix';
  readonly colors: {
    readonly bg: string;
    readonly surface: string;
    readonly surfaceAlt: string;
    readonly border: string;
    readonly borderStrong: string;
    readonly text: string;
    readonly textMuted: string;
    readonly accent: string;
    readonly accent2: string;
    readonly accentContrast: string;
    readonly ruby: string;
    readonly highlight: string;
    readonly shadow: string;
    readonly particle: string;
    readonly particleAlt: string;
  };
}

export const FESTIVE_THEMES: Readonly<Record<ThemeId, FestiveTheme>> = {
  clean: {
    id: 'clean',
    label: '简洁',
    code: 'CLN',
    icon: '☀️',
    isFestival: false,
    supportsFx: false,
    particleKind: 'none',
    colors: {
      bg: '#f5f7fa',
      surface: '#ffffff',
      surfaceAlt: '#eef2f6',
      border: '#d5dce6',
      borderStrong: '#0d9488',
      text: '#161b22',
      textMuted: '#5c6773',
      accent: '#0d9488',
      accent2: '#0f766e',
      accentContrast: '#ffffff',
      ruby: '#0f766e',
      highlight: '#dff6f3',
      shadow: 'rgba(15, 23, 42, 0.08)',
      particle: '#0d9488',
      particleAlt: '#14b8a6',
    },
  },
  cartoon: {
    id: 'cartoon',
    label: '卡通',
    code: 'POP',
    icon: '🎨',
    isFestival: false,
    supportsFx: false,
    particleKind: 'none',
    colors: {
      bg: '#fff7e6',
      surface: '#ffffff',
      surfaceAlt: '#ffeec9',
      border: '#2a2138',
      borderStrong: '#ff6b4a',
      text: '#2a2138',
      textMuted: '#6c5e82',
      accent: '#ff6b4a',
      accent2: '#ffb703',
      accentContrast: '#ffffff',
      ruby: '#d94826',
      highlight: '#ffe19c',
      shadow: '#2a2138',
      particle: '#ff6b4a',
      particleAlt: '#ffb703',
    },
  },
  'geek-terminal': {
    id: 'geek-terminal',
    label: '终端',
    code: 'SYS',
    icon: '💻',
    isFestival: false,
    supportsFx: true,
    particleKind: 'matrix',
    colors: {
      bg: '#0c1210',
      surface: '#131d19',
      surfaceAlt: '#1a2822',
      border: '#2f5747',
      borderStrong: '#36d99a',
      text: '#e6fff4',
      textMuted: '#88b5a2',
      accent: '#28c78a',
      accent2: '#f5b841',
      accentContrast: '#07140f',
      ruby: '#5ef2b6',
      highlight: '#234235',
      shadow: '#050908',
      particle: '#28c78a',
      particleAlt: '#5ef2b6',
    },
  },
  christmas: {
    id: 'christmas',
    label: '圣诞',
    code: 'XMAS',
    icon: '🎄',
    isFestival: true,
    supportsFx: true,
    particleKind: 'snow',
    colors: {
      bg: '#0c1f16',
      surface: '#142d21',
      surfaceAlt: '#1b3b2c',
      border: '#356c50',
      borderStrong: '#e63946',
      text: '#f7f3e8',
      textMuted: '#a6c4b2',
      accent: '#e63946',
      accent2: '#f4c44e',
      accentContrast: '#fffdf7',
      ruby: '#ffd166',
      highlight: '#2d5a43',
      shadow: '#06110c',
      particle: '#f1f7f4',
      particleAlt: '#f4c44e',
    },
  },
  'lunar-new-year': {
    id: 'lunar-new-year',
    label: '春节',
    code: 'CNY',
    icon: '🏮',
    isFestival: true,
    supportsFx: true,
    particleKind: 'lantern',
    colors: {
      bg: '#260b0e',
      surface: '#3a1116',
      surfaceAlt: '#4d161d',
      border: '#8f2c33',
      borderStrong: '#f5b82e',
      text: '#fff5e1',
      textMuted: '#e3b5a4',
      accent: '#d92626',
      accent2: '#f5b82e',
      accentContrast: '#fffdf7',
      ruby: '#ffd166',
      highlight: '#631d24',
      shadow: '#140406',
      particle: '#ff5252',
      particleAlt: '#ffd166',
    },
  },
  'new-year': {
    id: 'new-year',
    label: '元旦',
    code: 'NYE',
    icon: '🎆',
    isFestival: true,
    supportsFx: true,
    particleKind: 'firework',
    colors: {
      bg: '#0f1229',
      surface: '#171c3d',
      surfaceAlt: '#222854',
      border: '#495296',
      borderStrong: '#ffbe0b',
      text: '#f5f6ff',
      textMuted: '#a9b1e0',
      accent: '#ff4d94',
      accent2: '#ffbe0b',
      accentContrast: '#0b0e20',
      ruby: '#ffe066',
      highlight: '#2b336b',
      shadow: '#060814',
      particle: '#ffbe0b',
      particleAlt: '#ff4d94',
    },
  },
  'mid-autumn': {
    id: 'mid-autumn',
    label: '中秋',
    code: 'MOON',
    icon: '🥮',
    isFestival: true,
    supportsFx: true,
    particleKind: 'moon',
    colors: {
      bg: '#10192b',
      surface: '#182640',
      surfaceAlt: '#223354',
      border: '#436094',
      borderStrong: '#f4c95d',
      text: '#fcf6e8',
      textMuted: '#a9bcdb',
      accent: '#f4c95d',
      accent2: '#ff9b54',
      accentContrast: '#10192b',
      ruby: '#ffe082',
      highlight: '#2d446e',
      shadow: '#080d17',
      particle: '#ffe082',
      particleAlt: '#ff9b54',
    },
  },
  halloween: {
    id: 'halloween',
    label: '万圣',
    code: 'HWN',
    icon: '🎃',
    isFestival: true,
    supportsFx: true,
    particleKind: 'bat',
    colors: {
      bg: '#150e20',
      surface: '#211632',
      surfaceAlt: '#2e1f45',
      border: '#5e3c8f',
      borderStrong: '#ff7b1c',
      text: '#f8f2ff',
      textMuted: '#bca6db',
      accent: '#ff7b1c',
      accent2: '#5df58a',
      accentContrast: '#140c1f',
      ruby: '#7aff9e',
      highlight: '#3d285c',
      shadow: '#09050f',
      particle: '#ff7b1c',
      particleAlt: '#5df58a',
    },
  },
};

export const PERMANENT_THEMES: readonly FestiveTheme[] = [
  FESTIVE_THEMES.clean,
  FESTIVE_THEMES.cartoon,
  FESTIVE_THEMES['geek-terminal'],
];

export function detectActiveFestival(now: Date = new Date()): FestivalThemeId | null {
  const m = now.getMonth() + 1;
  const d = now.getDate();

  // Christmas: Dec 20 – Dec 26
  if (m === 12 && d >= 20 && d <= 26) return 'christmas';
  // New Year: Dec 31 – Jan 3
  if ((m === 12 && d === 31) || (m === 1 && d <= 3)) return 'new-year';
  // Halloween: Oct 28 – Nov 1
  if ((m === 10 && d >= 28) || (m === 11 && d === 1)) return 'halloween';
  // Lunar New Year: 臘月廿八 – 正月十五
  if (isLunarNewYearWindow(now)) return 'lunar-new-year';
  // Mid-Autumn: 八月十三 – 八月十六
  if (isMidAutumnWindow(now)) return 'mid-autumn';

  return null;
}

export function getAvailableThemes(now: Date = new Date()): readonly FestiveTheme[] {
  const active = detectActiveFestival(now);
  return active ? [...PERMANENT_THEMES, FESTIVE_THEMES[active]] : PERMANENT_THEMES;
}

export function resolveActiveTheme(
  preference: ThemePreference,
  now: Date = new Date(),
): FestiveTheme {
  const activeFestival = detectActiveFestival(now);
  if (preference === 'auto') {
    return activeFestival ? FESTIVE_THEMES[activeFestival] : FESTIVE_THEMES.clean;
  }
  const chosen = FESTIVE_THEMES[preference];
  if (!chosen) return FESTIVE_THEMES.clean;
  // Hide festival themes automatically once their window ends
  if (chosen.isFestival && chosen.id !== activeFestival) {
    return FESTIVE_THEMES.clean;
  }
  return chosen;
}

export function applyThemeCssVars(theme: FestiveTheme): void {
  const root = document.documentElement;
  root.dataset.theme = theme.id;
  const c = theme.colors;
  root.style.setProperty('--bg', c.bg);
  root.style.setProperty('--surface', c.surface);
  root.style.setProperty('--surface-alt', c.surfaceAlt);
  root.style.setProperty('--border', c.border);
  root.style.setProperty('--border-strong', c.borderStrong);
  root.style.setProperty('--text', c.text);
  root.style.setProperty('--text-muted', c.textMuted);
  root.style.setProperty('--accent', c.accent);
  root.style.setProperty('--accent-2', c.accent2);
  root.style.setProperty('--accent-contrast', c.accentContrast);
  root.style.setProperty('--ruby', c.ruby);
  root.style.setProperty('--highlight', c.highlight);
  root.style.setProperty('--shadow', c.shadow);
  root.style.setProperty('--particle', c.particle);
  root.style.setProperty('--particle-alt', c.particleAlt);

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', c.bg);
}
