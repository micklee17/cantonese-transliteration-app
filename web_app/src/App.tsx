import { useEffect, useMemo, useState } from 'react';
import { CameraScanScreen } from './components/CameraScanScreen.tsx';
import { IconCamera, IconGear, IconKeyboard } from './components/PixelIcons.tsx';
import { SettingsModal } from './components/SettingsModal.tsx';
import { TextInputScreen } from './components/TextInputScreen.tsx';
import { loadCantonesePipeline } from './engine/engineLoader.ts';
import { WebOcrService } from './engine/ocrService.ts';
import { WebCantoneseModelRunner } from './engine/onnxT5Gemma2Runner.ts';
import {
  isImproveModelEnabled,
  setImproveModelEnabled,
  TelemetryService,
} from './engine/telemetryService.ts';
import type { CantoneseTransliterationPipeline } from './engine/transliterationPipeline.ts';
import { WebCantoneseTtsService } from './engine/ttsService.ts';
import type { LocalModelStatusEvent } from './engine/types.ts';
import {
  getUiStrings,
  readStoredLocale,
  saveStoredLocale,
  type UiLocale,
} from './i18n/uiStrings.ts';
import {
  applyThemeCssVars,
  resolveActiveTheme,
  type ThemeId,
  type ThemePreference,
} from './themes/festiveThemes.ts';
import { PixelCanvasBackdrop } from './themes/PixelCanvasBackdrop.tsx';

type WorkMode = 'input' | 'scan';

const THEME_PREF_KEY = 'canton-dex.themePref';
const FX_KEY = 'canton-dex.fx';

function readBool(key: string, fallback: boolean): boolean {
  try {
    const v = localStorage.getItem(key);
    if (v === null) return fallback;
    return v === 'true';
  } catch {
    return fallback;
  }
}

function readStr(key: string, fallback = ''): string {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [mode, setMode] = useState<WorkMode>('input');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [inputText, setInputText] = useState('');
  const [toast, setToast] = useState<string | null>(null);

  const [locale, setLocale] = useState<UiLocale>(() => readStoredLocale());
  const [themePref, setThemePref] = useState<ThemePreference>(
    () => (readStr(THEME_PREF_KEY, 'auto') as ThemePreference) || 'auto',
  );
  const [improveModel, setImproveModel] = useState<boolean>(() => isImproveModelEnabled());
  const [fxEnabled, setFxEnabled] = useState<boolean>(() => readBool(FX_KEY, true));

  const strings = useMemo(() => getUiStrings(locale), [locale]);
  const activeTheme = useMemo(() => resolveActiveTheme(themePref), [themePref]);

  const modelRunner = useMemo(() => new WebCantoneseModelRunner(), []);
  const ttsService = useMemo(() => new WebCantoneseTtsService(), []);
  const ocrService = useMemo(() => new WebOcrService(), []);
  const telemetry = useMemo(() => new TelemetryService(), []);

  const [modelStatus, setModelStatus] = useState<LocalModelStatusEvent>(() =>
    modelRunner.getStatus(),
  );
  const [pipeline, setPipeline] = useState<CantoneseTransliterationPipeline | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    applyThemeCssVars(activeTheme);
  }, [activeTheme]);

  useEffect(() => {
    document.title = strings.appTitle;
    document.documentElement.lang = locale;
  }, [locale, strings.appTitle]);

  useEffect(() => modelRunner.subscribe(setModelStatus), [modelRunner]);

  // Single-mode model auto-initialization (zero toggles, zero switching)
  useEffect(() => {
    modelRunner.start();
  }, [modelRunner]);

  useEffect(() => {
    let cancelled = false;
    loadCantonesePipeline(modelRunner)
      .then((p) => {
        if (!cancelled) setPipeline(p);
      })
      .catch((err) => {
        if (!cancelled) setLoadError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [modelRunner]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 1600);
    return () => clearTimeout(t);
  }, [toast]);

  const handleLocaleChange = (next: UiLocale) => {
    setLocale(next);
    saveStoredLocale(next);
  };

  const handleSelectTheme = (id: ThemeId) => {
    setThemePref(id);
    try {
      localStorage.setItem(THEME_PREF_KEY, id);
    } catch {
      // ignore
    }
  };

  const handleImproveModel = (next: boolean) => {
    setImproveModel(next);
    setImproveModelEnabled(next);
  };

  const handleFx = (next: boolean) => {
    setFxEnabled(next);
    try {
      localStorage.setItem(FX_KEY, String(next));
    } catch {
      // ignore
    }
  };

  const switchMode = (next: WorkMode) => {
    if (mode === next) return;
    ttsService.stop();
    setMode(next);
  };

  return (
    <>
      <PixelCanvasBackdrop theme={activeTheme} enabled={fxEnabled} />
      <div className={`app-shell${mode === 'scan' ? ' scan-mode' : ''}`}>
        {activeTheme.id === 'christmas' && (
          <div className="festive-lights" aria-hidden="true">
            {Array.from({ length: 16 }).map((_, i) => (
              <span key={i} className="festive-bulb" />
            ))}
          </div>
        )}

        <header className="top-bar">
          <div className="brand-badge" title={strings.themes[activeTheme.id]}>
            <span>{activeTheme.icon}</span>
            <span>粵</span>
          </div>

          <nav className="mode-tabs" aria-label={strings.appTitle}>
            <button
              type="button"
              className={`px-btn px-btn-tab${mode === 'input' ? ' active' : ''}`}
              onClick={() => switchMode('input')}
            >
              <IconKeyboard size={14} />
              <span>{strings.tabInput}</span>
            </button>
            <button
              type="button"
              className={`px-btn px-btn-tab${mode === 'scan' ? ' active' : ''}`}
              onClick={() => switchMode('scan')}
            >
              <IconCamera size={14} />
              <span>{strings.tabScan}</span>
            </button>
          </nav>

          <button
            type="button"
            className="px-btn px-btn-icon"
            aria-label={strings.settings}
            onClick={() => setSettingsOpen(true)}
          >
            <IconGear size={16} />
          </button>
        </header>

        {loadError ? (
          <div className="empty-camera-box" style={{ paddingTop: 64 }}>
            <span>{loadError}</span>
          </div>
        ) : !pipeline ? (
          <div className="empty-camera-box" style={{ paddingTop: 64 }}>
            <span style={{ color: 'var(--accent-2)' }}>{strings.loading}</span>
          </div>
        ) : mode === 'input' ? (
          <TextInputScreen
            pipeline={pipeline}
            modelStatus={modelStatus}
            ttsService={ttsService}
            telemetry={telemetry}
            strings={strings}
            text={inputText}
            onTextChange={setInputText}
            onToast={setToast}
          />
        ) : (
          <CameraScanScreen
            pipeline={pipeline}
            ocrService={ocrService}
            ttsService={ttsService}
            strings={strings}
            onSendToInput={(t) => {
              setInputText(t);
              switchMode('input');
            }}
            onToast={setToast}
          />
        )}

        <SettingsModal
          open={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          locale={locale}
          onLocaleChange={handleLocaleChange}
          strings={strings}
          activeTheme={activeTheme}
          onSelectTheme={handleSelectTheme}
          improveModel={improveModel}
          onImproveModelChange={handleImproveModel}
          fxEnabled={fxEnabled}
          onFxChange={handleFx}
        />

        {toast && (
          <div className="toast" role="status">
            {toast}
          </div>
        )}
      </div>
    </>
  );
}
