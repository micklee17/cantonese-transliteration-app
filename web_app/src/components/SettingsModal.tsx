import type { LocalModelStatusEvent } from '../engine/types.ts';
import { THEME_LIST, type ThemePreference } from '../themes/festiveThemes.ts';
import { IconClose } from './PixelIcons.tsx';

interface Props {
  open: boolean;
  onClose: () => void;
  themePref: ThemePreference;
  onThemePrefChange: (pref: ThemePreference) => void;
  improveModel: boolean;
  onImproveModelChange: (enabled: boolean) => void;
  localAiEnabled: boolean;
  onLocalAiToggle: (enabled: boolean) => void;
  modelStatus: LocalModelStatusEvent;
  customApiUrl: string;
  onCustomApiUrlChange: (url: string) => void;
  fxEnabled: boolean;
  onFxChange: (enabled: boolean) => void;
  sfxEnabled: boolean;
  onSfxChange: (enabled: boolean) => void;
}

function PixelSwitch({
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
  themePref,
  onThemePrefChange,
  improveModel,
  onImproveModelChange,
  localAiEnabled,
  onLocalAiToggle,
  modelStatus,
  customApiUrl,
  onCustomApiUrlChange,
  fxEnabled,
  onFxChange,
  sfxEnabled,
  onSfxChange,
}: Props) {
  if (!open) return null;

  const pct = Math.round((modelStatus.progress ?? 0) * 100);

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="設定"
      onClick={onClose}
    >
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span style={{ fontSize: 18 }}>設定</span>
          <button
            type="button"
            className="px-btn px-btn-icon"
            aria-label="關閉"
            onClick={onClose}
          >
            <IconClose size={14} />
          </button>
        </div>

        {/* Theme Cartridge Picker */}
        <div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', marginBottom: 6 }}>主題</div>
          <div className="theme-grid">
            <button
              type="button"
              className={`px-btn${themePref === 'auto' ? ' px-btn-primary' : ''}`}
              style={{ fontSize: 12, padding: '8px 4px' }}
              onClick={() => onThemePrefChange('auto')}
            >
              自動
            </button>
            {THEME_LIST.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`px-btn${themePref === t.id ? ' px-btn-primary' : ''}`}
                style={{ fontSize: 12, padding: '8px 4px' }}
                onClick={() => onThemePrefChange(t.id)}
              >
                {t.icon} {t.label}
              </button>
            ))}
          </div>
        </div>

        {/* Single clean toggle, default ON, zero extra text */}
        <div className="setting-row">
          <span>改進模型</span>
          <PixelSwitch
            checked={improveModel}
            onChange={onImproveModelChange}
            label="改進模型"
          />
        </div>

        {/* Local Neural Model (on-demand 154 MB INT4 ONNX) */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div className="setting-row">
            <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span>本地 AI</span>
              <span
                className={`status-dot ${
                  modelStatus.status === 'ready'
                    ? 'ready'
                    : modelStatus.status === 'downloading' || modelStatus.status === 'loading'
                      ? 'loading'
                      : modelStatus.status === 'error'
                        ? 'error'
                        : 'idle'
                }`}
              />
            </span>
            <PixelSwitch
              checked={localAiEnabled}
              onChange={onLocalAiToggle}
              label="本地 AI"
            />
          </div>
          {(modelStatus.status === 'downloading' || modelStatus.status === 'loading') && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${pct}%` }} />
              </div>
              <span style={{ fontFamily: 'var(--font-px)', fontSize: 11, color: 'var(--text-muted)' }}>
                {modelStatus.status === 'loading' ? 'INIT...' : `${pct}%`}
              </span>
            </div>
          )}
        </div>

        {/* Optional Custom API Endpoint */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>API</span>
          <input
            type="url"
            className="px-input"
            placeholder="https://..."
            value={customApiUrl}
            onChange={(e) => onCustomApiUrlChange(e.target.value)}
          />
        </div>

        {/* FX & SFX */}
        <div className="setting-row">
          <span>動效</span>
          <PixelSwitch checked={fxEnabled} onChange={onFxChange} label="動效" />
        </div>
        <div className="setting-row">
          <span>音效</span>
          <PixelSwitch checked={sfxEnabled} onChange={onSfxChange} label="音效" />
        </div>
      </div>
    </div>
  );
}
