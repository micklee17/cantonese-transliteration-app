import type { CantoneseTransliterationPipeline } from './transliterationPipeline.ts';
import type { OcrAnnotatedLine, OcrBox, OcrScanResult } from './types.ts';

const PPOCR_V5_DET_URL =
  'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx';
const PPOCR_V5_REC_URL =
  'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx';
const OCR_CACHE = 'canton-dex-ocr-v5';
const CJK_RE = /[\u3400-\u4DBF\u4E00-\u9FFF]/;

export type OcrStatus = 'idle' | 'loading' | 'ready' | 'error';

export class WebOcrService {
  private worker: Worker | null = null;
  private status: OcrStatus = 'idle';
  private initPromise: Promise<void> | null = null;
  private readonly pending = new Map<
    number,
    (items: Array<{ text: string; box: OcrBox; score: number }>) => void
  >();
  private nextId = 1;
  private readonly listeners = new Set<(s: OcrStatus) => void>();

  getStatus(): OcrStatus {
    return this.status;
  }

  subscribe(fn: (s: OcrStatus) => void): () => void {
    this.listeners.add(fn);
    fn(this.status);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(s: OcrStatus): void {
    this.status = s;
    for (const fn of this.listeners) fn(s);
  }

  ensureReady(): Promise<void> {
    if (this.status === 'ready') return Promise.resolve();
    if (this.initPromise) return this.initPromise;

    this.emit('loading');
    const base = import.meta.env.BASE_URL || '/';
    const cleanBase = base.endsWith('/') ? base : `${base}/`;
    const keysUrl = `${window.location.origin}${cleanBase}data/ppocrv5_dict.txt`;

    this.initPromise = new Promise<void>((resolve, reject) => {
      const worker = new Worker(new URL('./ocrWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker = worker;
      worker.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
        const msg = ev.data;
        if (msg.type === 'ready') {
          this.emit('ready');
          resolve();
        } else if (msg.type === 'error') {
          this.initPromise = null;
          this.emit('error');
          reject(new Error(String(msg.message || 'OCR init failed')));
        } else if (msg.type === 'result') {
          const id = msg.id as number;
          const cb = this.pending.get(id);
          this.pending.delete(id);
          cb?.((msg.items as Array<{ text: string; box: OcrBox; score: number }>) || []);
        }
      };
      worker.onerror = (err) => {
        this.initPromise = null;
        this.emit('error');
        reject(new Error(err.message || 'OCR worker failed'));
      };
      worker.postMessage({
        type: 'init',
        detUrl: PPOCR_V5_DET_URL,
        recUrl: PPOCR_V5_REC_URL,
        keysUrl,
        cacheName: OCR_CACHE,
      });
    });

    return this.initPromise;
  }

  async recognizeCanvas(
    canvas: HTMLCanvasElement,
    pipeline: CantoneseTransliterationPipeline,
  ): Promise<OcrScanResult> {
    const width = canvas.width;
    const height = canvas.height;
    if (width <= 0 || height <= 0) {
      return { lines: [], imageWidth: 0, imageHeight: 0 };
    }

    await this.ensureReady();
    if (!this.worker) return { lines: [], imageWidth: width, imageHeight: height };

    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return { lines: [], imageWidth: width, imageHeight: height };
    const imageData = ctx.getImageData(0, 0, width, height);
    const rgbaCopy = imageData.data.buffer.slice(0);

    const rawItems = await new Promise<Array<{ text: string; box: OcrBox; score: number }>>(
      (resolve) => {
        const id = this.nextId++;
        this.pending.set(id, resolve);
        this.worker!.postMessage(
          { type: 'recognize', id, width, height, rgba: rgbaCopy },
          [rgbaCopy],
        );
      },
    );

    return {
      lines: this.annotate(rawItems, pipeline),
      imageWidth: width,
      imageHeight: height,
    };
  }

  private annotate(
    items: Array<{ text: string; box: OcrBox; score?: number }>,
    pipeline: CantoneseTransliterationPipeline,
  ): OcrAnnotatedLine[] {
    const out: OcrAnnotatedLine[] = [];
    let idx = 0;
    for (const item of items) {
      const text = item.text.trim();
      if (!text || !CJK_RE.test(text)) continue;
      // Menu/sign OCR stays synchronous on L0/L1 so names are never hallucinated.
      const transliteration = pipeline.transliterateSync(text, true);
      if (!transliteration.tokens.some((t) => t.isCjk && t.mandarinPinyin)) continue;
      out.push({
        id: `line_${idx++}`,
        text,
        box: item.box,
        score: item.score ?? 1,
        transliteration,
      });
    }
    return out;
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.initPromise = null;
    this.pending.clear();
  }
}
