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
  applyThemeCssVars,
  resolveActiveTheme,
  type ThemePreference,
} from './themes/festiveThemes.ts';
import { PixelCanvasBackdrop } from './themes/PixelCanvasBackdrop.tsx';
import { playPixelBeep } from './utils/pixelSfx.ts';

type WorkMode = 'input' | 'scan';

const THEME_PREF_KEY = 'canton-dex.themePref';
const FX_KEY = 'canton-dex.fx';
const SFX_KEY = 'canton-dex.sfx';
const API_KEY = 'canton-dex.apiUrl';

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

  const [themePref, setThemePref] = useState<ThemePreference>(
    () => (readStr(THEME_PREF_KEY, 'auto') as ThemePreference) || 'auto',
  );
  const [improveModel, setImproveModel] = useState<boolean>(() => isImproveModelEnabled());
  const [localAiEnabled, setLocalAiEnabled] = useState(false);
  const [customApiUrl, setCustomApiUrl] = useState<string>(() => readStr(API_KEY, ''));
  const [fxEnabled, setFxEnabled] = useState<boolean>(() => readBool(FX_KEY, true));
  const [sfxEnabled, setSfxEnabled] = useState<boolean>(() => readBool(SFX_KEY, false));

  const modelRunner = useMemo(
    () => new WebCantoneseModelRunner({ customApiBaseUrl: customApiUrl }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  const ttsService = useMemo(() => new WebCantoneseTtsService(), []);
  const ocrService = useMemo(() => new WebOcrService(customApiUrl), []);
  const telemetry = useMemo(() => new TelemetryService(), []);

  const [modelStatus, setModelStatus] = useState<LocalModelStatusEvent>(() =>
    modelRunner.getStatus(),
  );
  const [pipeline, setPipeline] = useState<CantoneseTransliterationPipeline | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const activeTheme = useMemo(() => resolveActiveTheme(themePref), [themePref]);

  useEffect(() => {
    applyThemeCssVars(activeTheme);
  }, [activeTheme]);

  useEffect(() => modelRunner.subscribe(setModelStatus), [modelRunner]);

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

  const handleThemePref = (pref: ThemePreference) => {
    setThemePref(pref);
    try {
      localStorage.setItem(THEME_PREF_KEY, pref);
    } catch {
      // ignore
    }
    playPixelBeep(sfxEnabled, 780, 0.03);
  };

  const handleImproveModel = (next: boolean) => {
    setImproveModel(next);
    setImproveModelEnabled(next);
    playPixelBeep(sfxEnabled, next ? 760 : 480, 0.03);
  };

  const handleLocalAiToggle = (next: boolean) => {
    setLocalAiEnabled(next);
    if (next) {
      modelRunner.enableLocalModel();
    } else {
      modelRunner.disableLocalModel();
    }
    playPixelBeep(sfxEnabled, next ? 800 : 440, 0.03);
  };

  const handleApiUrlChange = (url: string) => {
    setCustomApiUrl(url);
    modelRunner.setCustomApiBaseUrl(url);
    ocrService.setCustomApiBaseUrl(url);
    try {
      localStorage.setItem(API_KEY, url);
    } catch {
      // ignore
    }
  };

  const handleFx = (next: boolean) => {
    setFxEnabled(next);
    try {
      localStorage.setItem(FX_KEY, String(next));
    } catch {
      // ignore
    }
  };

  const handleSfx = (next: boolean) => {
    setSfxEnabled(next);
    try {
      localStorage.setItem(SFX_KEY, String(next));
    } catch {
      // ignore
    }
    if (next) playPixelBeep(true, 880, 0.04);
  };

  const switchMode = (next: WorkMode) => {
    if (mode === next) return;
    ttsService.stop();
    playPixelBeep(sfxEnabled, 660, 0.03);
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
          <div className="brand-badge" title={activeTheme.label}>
            <span>{activeTheme.icon}</span>
            <span>粵</span>
          </div>

          <nav className="mode-tabs" aria-label="模式">
            <button
              type="button"
              className={`px-btn px-btn-tab${mode === 'input' ? ' active' : ''}`}
              onClick={() => switchMode('input')}
            >
              <IconKeyboard size={14} />
              <span>輸入</span>
            </button>
            <button
              type="button"
              className={`px-btn px-btn-tab${mode === 'scan' ? ' active' : ''}`}
              onClick={() => switchMode('scan')}
            >
              <IconCamera size={14} />
              <span>掃描</span>
            </button>
          </nav>

          <button
            type="button"
            className="px-btn px-btn-icon"
            aria-label="設定"
            onClick={() => {
              playPixelBeep(sfxEnabled, 700, 0.03);
              setSettingsOpen(true);
            }}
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
            <span style={{ fontFamily: 'var(--font-px)', color: 'var(--accent-2)' }}>
              LOADING...
            </span>
          </div>
        ) : mode === 'input' ? (
          <TextInputScreen
            pipeline={pipeline}
            modelRunner={modelRunner}
            modelStatus={modelStatus}
            ttsService={ttsService}
            telemetry={telemetry}
            text={inputText}
            onTextChange={setInputText}
            sfxEnabled={sfxEnabled}
            onToast={setToast}
          />
        ) : (
          <CameraScanScreen
            pipeline={pipeline}
            ocrService={ocrService}
            ttsService={ttsService}
            sfxEnabled={sfxEnabled}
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
          themePref={themePref}
          onThemePrefChange={handleThemePref}
          improveModel={improveModel}
          onImproveModelChange={handleImproveModel}
          localAiEnabled={localAiEnabled}
          onLocalAiToggle={handleLocalAiToggle}
          modelStatus={modelStatus}
          customApiUrl={customApiUrl}
          onCustomApiUrlChange={handleApiUrlChange}
          fxEnabled={fxEnabled}
          onFxChange={handleFx}
          sfxEnabled={sfxEnabled}
          onSfxChange={handleSfx}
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
