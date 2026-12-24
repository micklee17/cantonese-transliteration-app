import type { UiLocale, UiStrings } from '../i18n/uiStrings.ts';
import {
  getAvailableThemes,
  type FestiveTheme,
  type ThemeId,
} from '../themes/festiveThemes.ts';
import { IconClose } from './PixelIcons.tsx';

interface Props {
  open: boolean;
  onClose: () => void;
  locale: UiLocale;
  onLocaleChange: (next: UiLocale) => void;
  strings: UiStrings;
  activeTheme: FestiveTheme;
  onSelectTheme: (id: ThemeId) => void;
  improveModel: boolean;
  onImproveModelChange: (enabled: boolean) => void;
  fxEnabled: boolean;
  onFxChange: (enabled: boolean) => void;
}

export function SettingsModal({
  open,
  onClose,
  locale,
  onLocaleChange,
  strings,
  activeTheme,
  onSelectTheme,
  improveModel,
  onImproveModelChange,
  fxEnabled,
  onFxChange,
}: Props) {
  if (!open) return null;

  const availableThemes = getAvailableThemes();

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={strings.settings}
      onClick={onClose}
    >
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span className="modal-title">{strings.settings}</span>
          <button
            type="button"
            className="px-btn px-btn-icon"
            aria-label={strings.close}
            onClick={onClose}
          >
            <IconClose size={14} />
          </button>
        </div>

        {/* Language selection */}
        <div>
          <div className="setting-label">{strings.language}</div>
          <div className="chip-grid">
            <button
              type="button"
              className={`px-btn px-chip${locale === 'zh-Hans' ? ' px-btn-primary selected' : ''}`}
              aria-pressed={locale === 'zh-Hans'}
              onClick={() => onLocaleChange('zh-Hans')}
            >
              {strings.langHans}
            </button>
            <button
              type="button"
              className={`px-btn px-chip${locale === 'zh-Hant' ? ' px-btn-primary selected' : ''}`}
              aria-pressed={locale === 'zh-Hant'}
              onClick={() => onLocaleChange('zh-Hant')}
            >
              {strings.langHant}
            </button>
          </div>
        </div>

        {/* Theme selection: Default terminal + active festival only */}
        <div>
          <div className="setting-label">{strings.theme}</div>
          <div className="chip-grid">
            {availableThemes.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`px-btn px-chip${activeTheme.id === t.id ? ' px-btn-primary selected' : ''}`}
                aria-pressed={activeTheme.id === t.id}
                onClick={() => onSelectTheme(t.id)}
              >
                <span>{t.icon}</span>
                <span>{strings.themes[t.id]}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Selectable preference buttons (no repetitive toggle switches) */}
        <div className="chip-grid">
          <button
            type="button"
            className={`px-btn px-chip${improveModel ? ' px-btn-primary selected' : ''}`}
            aria-pressed={improveModel}
            onClick={() => onImproveModelChange(!improveModel)}
          >
            {strings.improveModel}
          </button>
          <button
            type="button"
            className={`px-btn px-chip${fxEnabled ? ' px-btn-primary selected' : ''}`}
            aria-pressed={fxEnabled}
            onClick={() => onFxChange(!fxEnabled)}
          >
            {strings.fx}
          </button>
        </div>
      </div>
    </div>
  );
}
