import type { LocalCantoneseModelRunner, LocalModelStatusEvent } from './types.ts';

const DEFAULT_MODEL_REPO = 'https://huggingface.co/micklee17/t5gemma-2-270m-hk-cantonese/resolve/main/';
const CACHE_NAME = 'canton-dex-models-v1';

export class WebCantoneseModelRunner implements LocalCantoneseModelRunner {
  private worker: Worker | null = null;
  private status: LocalModelStatusEvent = { status: 'idle' };
  private readonly listeners = new Set<(s: LocalModelStatusEvent) => void>();
  private readonly pending = new Map<number, (text: string | null) => void>();
  private nextId = 1;
  private customApiBaseUrl: string;
  private readonly repoBaseUrl: string;

  constructor(opts?: { customApiBaseUrl?: string; repoBaseUrl?: string }) {
    this.customApiBaseUrl = (opts?.customApiBaseUrl || import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
    this.repoBaseUrl = (opts?.repoBaseUrl || import.meta.env.VITE_MODEL_REPO || DEFAULT_MODEL_REPO).trim();
    if (this.customApiBaseUrl) {
      this.status = { status: 'ready', backend: 'cloud' };
    }
  }

  getStatus(): LocalModelStatusEvent {
    return this.status;
  }

  subscribe(listener: (s: LocalModelStatusEvent) => void): () => void {
    this.listeners.add(listener);
    listener(this.status);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private setStatus(next: LocalModelStatusEvent): void {
    this.status = next;
    for (const l of this.listeners) l(next);
  }

  setCustomApiBaseUrl(url: string): void {
    const cleaned = url.trim().replace(/\/+$/, '');
    this.customApiBaseUrl = cleaned;
    if (cleaned) {
      this.setStatus({ status: 'ready', backend: 'cloud' });
    } else if (!this.worker) {
      this.setStatus({ status: 'idle' });
    }
  }

  hasWebGpu(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator;
  }

  enableLocalModel(): void {
    if (this.worker || this.status.status === 'downloading' || this.status.status === 'loading') {
      return;
    }
    const worker = new Worker(
      new URL('./onnxT5Gemma2Worker.ts', import.meta.url),
      { type: 'module' },
    );
    this.worker = worker;
    worker.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
      const msg = ev.data;
      if (msg.type === 'status') {
        const next: LocalModelStatusEvent = {
          status: msg.status as LocalModelStatusEvent['status'],
          progress: typeof msg.progress === 'number' ? msg.progress : undefined,
          message: typeof msg.message === 'string' ? msg.message : undefined,
          backend: (msg.backend as LocalModelStatusEvent['backend']) ?? undefined,
        };
        if (this.customApiBaseUrl && next.status !== 'ready') return;
        this.setStatus(next);
      } else if (msg.type === 'result') {
        const id = msg.id as number;
        const resolve = this.pending.get(id);
        this.pending.delete(id);
        resolve?.(typeof msg.text === 'string' ? msg.text : null);
      }
    };
    worker.onerror = (err) => {
      this.setStatus({ status: 'error', message: err.message || 'Worker error' });
    };
    worker.postMessage({
      type: 'init',
      repoBaseUrl: this.repoBaseUrl,
      cacheName: CACHE_NAME,
    });
  }

  disableLocalModel(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'dispose' });
      this.worker.terminate();
      this.worker = null;
    }
    for (const resolve of this.pending.values()) resolve(null);
    this.pending.clear();
    if (this.customApiBaseUrl) {
      this.setStatus({ status: 'ready', backend: 'cloud' });
    } else {
      this.setStatus({ status: 'idle' });
    }
  }

  async rewrite(input: string): Promise<string | null> {
    if (!input.trim()) return null;

    if (this.customApiBaseUrl) {
      try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 8000);
        const res = await fetch(`${this.customApiBaseUrl}/api/rewrite`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: input }),
          signal: ctrl.signal,
        });
        clearTimeout(timer);
        if (res.ok) {
          const data = (await res.json()) as { output?: string };
          if (typeof data.output === 'string' && data.output.trim()) {
            return data.output.trim();
          }
        }
      } catch {
        // Silently degrade to local worker if running
      }
    }

    if (!this.worker || this.status.status !== 'ready' || this.status.backend === 'cloud') {
      return null;
    }

    return new Promise<string | null>((resolve) => {
      const id = this.nextId++;
      this.pending.set(id, resolve);
      this.worker!.postMessage({ type: 'infer', id, input });
    });
  }
}
