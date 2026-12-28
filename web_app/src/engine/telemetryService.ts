import type { PreprocessStage } from './types.ts';

const IMPROVE_KEY = 'canton-dex.improveModel';
const SESSION_KEY = 'canton-dex.sessionHash';
const MODEL_VERSION = 't5gemma-2-100m-cantonese@v1.0.0';

function getOrCreateSessionHash(): string {
  try {
    const existing = localStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const bytes = new Uint8Array(8);
    crypto.getRandomValues(bytes);
    const created = Array.from(bytes)
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    localStorage.setItem(SESSION_KEY, created);
    return created;
  } catch {
    return '';
  }
}

export function isImproveModelEnabled(): boolean {
  try {
    const raw = localStorage.getItem(IMPROVE_KEY);
    // Default ON (opt-in active by default, user can switch OFF anytime)
    if (raw === null) return true;
    return raw !== 'false';
  } catch {
    return true;
  }
}

export function setImproveModelEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(IMPROVE_KEY, enabled ? 'true' : 'false');
  } catch {
    // Ignore storage errors
  }
}

export function scrubPii(text: string): string {
  return text
    .replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, '<EMAIL>')
    .replace(/\b\d{8,}\b/g, '<NUM>')
    .replace(/(?:\+?\d[\d\s\-()]{6,}\d)/g, (m) => {
      const digits = m.replace(/\D/g, '').length;
      return digits >= 8 ? '<NUM>' : m;
    })
    .trim();
}

export class TelemetryService {
  private lastSentKey = '';
  private timer: ReturnType<typeof setTimeout> | null = null;
  private readonly endpoint: string;

  constructor(endpoint?: string) {
    this.endpoint = (endpoint ?? import.meta.env.VITE_TELEMETRY_URL ?? '').trim().replace(/\/+$/, '');
  }

  /** Silently reports text transliteration pairs when Improve Model is ON. Never sends images. */
  scheduleTextEvent(inputText: string, modelOutput: string, stage: PreprocessStage): void {
    if (!this.endpoint || !isImproveModelEnabled()) return;
    const cleanIn = scrubPii(inputText);
    const cleanOut = scrubPii(modelOutput);
    if (!cleanIn || Array.from(cleanIn).length < 2 || Array.from(cleanIn).length > 200) return;

    const dedupeKey = `${cleanIn}\0${cleanOut}\0${stage}`;
    if (dedupeKey === this.lastSentKey) return;

    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!isImproveModelEnabled()) return;
      this.lastSentKey = dedupeKey;
      const body = JSON.stringify({
        input_text: cleanIn,
        model_output: cleanOut,
        stage,
        model_version: MODEL_VERSION,
        session_hash: getOrCreateSessionHash(),
      });
      void fetch(`${this.endpoint}/api/collect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body,
        keepalive: true,
      }).catch(() => {
        // Silent best-effort telemetry
      });
    }, 1500);
  }
}
