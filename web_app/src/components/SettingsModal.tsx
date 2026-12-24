import type { UiStrings, UiLocale } from '../i18n/uiStrings.ts';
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

function ToggleSwitch({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={`px-switch${checked ? ' on' : ''}`}
      onClick={() => onChange(!checked)}
    >
      <span className="px-switch-knob" />
    </button>
  );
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

        {/* Language Toggle (Default Simplified, switchable to Traditional) */}
        <div className="setting-row">
          <span>{strings.language}</span>
          <div className="seg-group" role="group" aria-label={strings.language}>
            <button
              type="button"
              className={`seg-btn${locale === 'zh-Hans' ? ' active' : ''}`}
              aria-pressed={locale === 'zh-Hans'}
              onClick={() => onLocaleChange('zh-Hans')}
            >
              {strings.langHans}
            </button>
            <button
              type="button"
              className={`seg-btn${locale === 'zh-Hant' ? ' active' : ''}`}
              aria-pressed={locale === 'zh-Hant'}
              onClick={() => onLocaleChange('zh-Hant')}
            >
              {strings.langHant}
            </button>
          </div>
        </div>

        {/* Theme Picker: Permanent styles + active festival ONLY */}
        <div>
          <div className="setting-label">{strings.theme}</div>
          <div className="theme-grid">
            {availableThemes.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`px-btn theme-pill${activeTheme.id === t.id ? ' px-btn-primary' : ''}`}
                aria-pressed={activeTheme.id === t.id}
                onClick={() => onSelectTheme(t.id)}
              >
                <span>{t.icon}</span>
                <span>{strings.themes[t.id]}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Single clean toggle, default ON, zero extra text */}
        <div className="setting-row">
          <span>{strings.improveModel}</span>
          <ToggleSwitch
            checked={improveModel}
            onChange={onImproveModelChange}
            label={strings.improveModel}
          />
        </div>

        {/* FX toggle shown only when the active theme supports particles */}
        {activeTheme.supportsFx && (
          <div className="setting-row">
            <span>{strings.fx}</span>
            <ToggleSwitch
              checked={fxEnabled}
              onChange={onFxChange}
              label={strings.fx}
            />
          </div>
        )}
      </div>
    </div>
  );
}
