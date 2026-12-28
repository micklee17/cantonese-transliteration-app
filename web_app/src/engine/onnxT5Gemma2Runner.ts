import type { LocalCantoneseModelRunner, LocalModelStatusEvent } from './types.ts';

const DEFAULT_MODEL_REPO = 'https://huggingface.co/micklee17/t5gemma-2-100m-cantonese/resolve/main/';
const CACHE_NAME = 'canton-dex-models-v3';
const LEGACY_CACHE_NAMES = ['canton-dex-models-v1', 'canton-dex-models-v2'];

/**
 * Single-mode in-browser ONNX Runtime Web (WASM) runner.
 * Auto-downloads once from Hugging Face and caches permanently in Cache API.
 */
export class WebCantoneseModelRunner implements LocalCantoneseModelRunner {
  private worker: Worker | null = null;
  private status: LocalModelStatusEvent = { status: 'idle' };
  private readonly listeners = new Set<(s: LocalModelStatusEvent) => void>();
  private readonly pending = new Map<number, (text: string | null) => void>();
  private readonly cache = new Map<string, string>();
  private nextId = 1;
  private readonly repoBaseUrl: string;

  constructor(opts?: { repoBaseUrl?: string }) {
    this.repoBaseUrl = (opts?.repoBaseUrl || import.meta.env.VITE_MODEL_REPO || DEFAULT_MODEL_REPO).trim();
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

  /** Idempotently starts downloading/initializing the browser ONNX model. */
  start(): void {
    if (this.worker || this.status.status === 'downloading' || this.status.status === 'loading' || this.status.status === 'ready') {
      return;
    }
    if (typeof caches !== 'undefined') {
      for (const oldCache of LEGACY_CACHE_NAMES) {
        void caches.delete(oldCache).catch(() => {});
      }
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
          backend: (msg.backend as LocalModelStatusEvent['backend']) ?? 'wasm',
        };
        this.setStatus(next);
      } else if (msg.type === 'result') {
        if (typeof msg.error === 'string' && msg.error) {
          console.error('[CantoneseModel] worker infer error:', msg.error);
        }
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

  async rewrite(input: string): Promise<string | null> {
    const key = input.trim();
    if (!key) return null;
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    if (!this.worker || this.status.status !== 'ready') {
      return null;
    }
    return new Promise<string | null>((resolve) => {
      const id = this.nextId++;
      this.pending.set(id, (text) => {
        if (text) this.cache.set(key, text);
        resolve(text);
      });
      this.worker!.postMessage({ type: 'infer', id, input: key });
    });
  }
}
