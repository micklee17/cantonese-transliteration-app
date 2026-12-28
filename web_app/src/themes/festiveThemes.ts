import { isLunarNewYearWindow, isMidAutumnWindow } from './lunarCalendar.ts';

export type PermanentThemeId = 'default';
export type FestivalThemeId =
  | 'christmas'
  | 'lunar-new-year'
  | 'new-year'
  | 'mid-autumn'
  | 'halloween';
export type ThemeId = PermanentThemeId | FestivalThemeId;
export type ThemePreference = 'auto' | ThemeId | string;
export type ColorScheme = 'dark' | 'light';

export interface ThemeColors {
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
}

export interface FestiveTheme {
  readonly id: ThemeId;
  readonly label: string;
  readonly code: string;
  readonly icon: string;
  readonly isFestival: boolean;
  readonly supportsFx: boolean;
  readonly particleKind: 'snow' | 'lantern' | 'firework' | 'moon' | 'bat' | 'matrix';
  readonly palettes: {
    readonly dark: ThemeColors;
    readonly light: ThemeColors;
  };
}

export const FESTIVE_THEMES: Readonly<Record<ThemeId, FestiveTheme>> = {
  default: {
    id: 'default',
    label: '默认',
    code: 'DEF',
    icon: '💻',
    isFestival: false,
    supportsFx: true,
    particleKind: 'matrix',
    palettes: {
      dark: {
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
      light: {
        bg: '#e8eee6',
        surface: '#f6faf4',
        surfaceAlt: '#dce7d8',
        border: '#5c7c68',
        borderStrong: '#166f50',
        text: '#10241c',
        textMuted: '#466457',
        accent: '#188862',
        accent2: '#c57d10',
        accentContrast: '#ffffff',
        ruby: '#0d684a',
        highlight: '#c8e4d4',
        shadow: '#8ea896',
        particle: '#2c8f6b',
        particleAlt: '#166f50',
      },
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
    palettes: {
      dark: {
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
      light: {
        bg: '#f2f6f1',
        surface: '#ffffff',
        surfaceAlt: '#e4ede2',
        border: '#4f7a60',
        borderStrong: '#c92a37',
        text: '#13281d',
        textMuted: '#486655',
        accent: '#d6303d',
        accent2: '#c88d11',
        accentContrast: '#ffffff',
        ruby: '#b83227',
        highlight: '#d9eadb',
        shadow: '#8aa592',
        particle: '#c92a37',
        particleAlt: '#2d6a4f',
      },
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
    palettes: {
      dark: {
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
      light: {
        bg: '#fff4ec',
        surface: '#fffcf8',
        surfaceAlt: '#fde4d7',
        border: '#b84b44',
        borderStrong: '#c81e1e',
        text: '#381012',
        textMuted: '#7a4440',
        accent: '#c81e1e',
        accent2: '#c7840b',
        accentContrast: '#fffdf7',
        ruby: '#a81c1c',
        highlight: '#fbd2c2',
        shadow: '#cf9b90',
        particle: '#d92626',
        particleAlt: '#d9900b',
      },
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
    palettes: {
      dark: {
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
      light: {
        bg: '#f0f2fb',
        surface: '#ffffff',
        surfaceAlt: '#e1e5f7',
        border: '#5a63a8',
        borderStrong: '#d12c74',
        text: '#161a3b',
        textMuted: '#4e5686',
        accent: '#d12c74',
        accent2: '#c48905',
        accentContrast: '#ffffff',
        ruby: '#b82266',
        highlight: '#d6dcfa',
        shadow: '#979ec8',
        particle: '#d12c74',
        particleAlt: '#c48905',
      },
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
    palettes: {
      dark: {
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
      light: {
        bg: '#f6f3e8',
        surface: '#fffdf7',
        surfaceAlt: '#ebe4cf',
        border: '#5e7396',
        borderStrong: '#b87d14',
        text: '#192438',
        textMuted: '#53627a',
        accent: '#c48412',
        accent2: '#cf6427',
        accentContrast: '#ffffff',
        ruby: '#9e6208',
        highlight: '#e3dbc3',
        shadow: '#a89f87',
        particle: '#c48412',
        particleAlt: '#cf6427',
      },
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
    palettes: {
      dark: {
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
      light: {
        bg: '#f5effa',
        surface: '#ffffff',
        surfaceAlt: '#e8ddf5',
        border: '#6d4b9c',
        borderStrong: '#d95b00',
        text: '#211333',
        textMuted: '#5e4a7a',
        accent: '#d95b00',
        accent2: '#1f8a4c',
        accentContrast: '#ffffff',
        ruby: '#b84700',
        highlight: '#decdf2',
        shadow: '#a593bf',
        particle: '#d95b00',
        particleAlt: '#6d4b9c',
      },
    },
  },
};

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
  return active ? [FESTIVE_THEMES.default, FESTIVE_THEMES[active]] : [FESTIVE_THEMES.default];
}

export function resolveActiveTheme(
  preference: ThemePreference,
  now: Date = new Date(),
): FestiveTheme {
  const activeFestival = detectActiveFestival(now);
  if (preference === 'auto' || preference === 'clean' || preference === 'cartoon') {
    return activeFestival ? FESTIVE_THEMES[activeFestival] : FESTIVE_THEMES.default;
  }
  if (preference === 'geek-terminal' || preference === 'default') {
    return FESTIVE_THEMES.default;
  }
  const chosen = FESTIVE_THEMES[preference as ThemeId];
  if (!chosen) {
    return activeFestival ? FESTIVE_THEMES[activeFestival] : FESTIVE_THEMES.default;
  }
  // Automatically revert once a festival window passes
  if (chosen.isFestival && chosen.id !== activeFestival) {
    return FESTIVE_THEMES.default;
  }
  return chosen;
}

export function applyThemeCssVars(theme: FestiveTheme, scheme: ColorScheme): void {
  const root = document.documentElement;
  root.dataset.theme = theme.id;
  root.dataset.scheme = scheme;
  const c = theme.palettes[scheme];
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
