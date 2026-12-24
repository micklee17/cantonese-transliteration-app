/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web';

interface InitMsg {
  type: 'init';
  detUrl: string;
  recUrl: string;
  keysUrl: string;
  cacheName: string;
}

interface DetectMsg {
  type: 'recognize';
  id: number;
  width: number;
  height: number;
  rgba: ArrayBuffer;
}

type WorkerIn = InitMsg | DetectMsg;

interface RawBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

let detSession: ort.InferenceSession | null = null;
let recSession: ort.InferenceSession | null = null;
let dictChars: string[] = [];

const DET_MAX_SIDE = 1280;
const DET_THRESH = 0.25;
const BOX_MIN_AREA = 6;
const REC_HEIGHT = 48;
const REC_MAX_WIDTH = 960;

function post(msg: Record<string, unknown>): void {
  self.postMessage(msg);
}

async function fetchCached(url: string, cacheName: string): Promise<ArrayBuffer> {
  const hasCache = typeof caches !== 'undefined';
  const cache = hasCache ? await caches.open(cacheName) : null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit) return hit.arrayBuffer();
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const buf = await res.arrayBuffer();
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(buf, {
          status: 200,
          headers: { 'Content-Type': res.headers.get('Content-Type') || 'application/octet-stream' },
        }),
      );
    } catch {
      // Ignore quota errors
    }
  }
  return buf;
}

function resizeBilinearRgba(
  src: Uint8ClampedArray,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const xRatio = sw / dw;
  const yRatio = sh / dh;

  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * yRatio - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;

    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * xRatio - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;

      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;
      const di = (y * dw + x) * 4;

      for (let c = 0; c < 3; c++) {
        const top = src[i00 + c]! * (1 - fx) + src[i10 + c]! * fx;
        const bot = src[i01 + c]! * (1 - fx) + src[i11 + c]! * fx;
        out[di + c] = Math.round(top * (1 - fy) + bot * fy);
      }
      out[di + 3] = 255;
    }
  }
  return out;
}

function cropRgba(
  src: Uint8ClampedArray,
  sw: number,
  sh: number,
  box: RawBox,
): { data: Uint8ClampedArray; width: number; height: number } {
  const x0 = Math.max(0, Math.floor(box.x));
  const y0 = Math.max(0, Math.floor(box.y));
  const x1 = Math.min(sw, Math.ceil(box.x + box.width));
  const y1 = Math.min(sh, Math.ceil(box.y + box.height));
  const cw = Math.max(1, x1 - x0);
  const ch = Math.max(1, y1 - y0);
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcStart = ((y0 + y) * sw + x0) * 4;
    out.set(src.subarray(srcStart, srcStart + cw * 4), y * cw * 4);
  }
  return { data: out, width: cw, height: ch };
}

/** Connected-components box extraction on DBNet probability map. */
function extractTextBoxes(
  prob: Float32Array,
  mapW: number,
  mapH: number,
  origW: number,
  origH: number,
): RawBox[] {
  const visited = new Uint8Array(mapW * mapH);
  const boxes: RawBox[] = [];
  const scaleX = origW / mapW;
  const scaleY = origH / mapH;
  const stack = new Int32Array(mapW * mapH);

  for (let y = 0; y < mapH; y++) {
    for (let x = 0; x < mapW; x++) {
      const startIdx = y * mapW + x;
      if (visited[startIdx] || prob[startIdx]! < DET_THRESH) continue;

      let sp = 0;
      stack[sp++] = startIdx;
      visited[startIdx] = 1;
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let area = 0;
      let scoreSum = 0;

      while (sp > 0) {
        const cur = stack[--sp]!;
        const cy = Math.floor(cur / mapW);
        const cx = cur - cy * mapW;
        area++;
        scoreSum += prob[cur]!;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        if (cx > 0 && !visited[cur - 1] && prob[cur - 1]! >= DET_THRESH) {
          visited[cur - 1] = 1;
          stack[sp++] = cur - 1;
        }
        if (cx + 1 < mapW && !visited[cur + 1] && prob[cur + 1]! >= DET_THRESH) {
          visited[cur + 1] = 1;
          stack[sp++] = cur + 1;
        }
        if (cy > 0 && !visited[cur - mapW] && prob[cur - mapW]! >= DET_THRESH) {
          visited[cur - mapW] = 1;
          stack[sp++] = cur - mapW;
        }
        if (cy + 1 < mapH && !visited[cur + mapW] && prob[cur + mapW]! >= DET_THRESH) {
          visited[cur + mapW] = 1;
          stack[sp++] = cur + mapW;
        }
      }

      if (area < BOX_MIN_AREA) continue;
      const meanScore = scoreSum / area;
      if (meanScore < 0.35) continue;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      // Unclip slightly to match DBNet shrunken text kernels
      const pad = Math.max(2, Math.min(bw, bh) * 0.42);
      const rx = Math.max(0, (minX - pad) * scaleX);
      const ry = Math.max(0, (minY - pad * 1.15) * scaleY);
      const rw = Math.min(origW - rx, (bw + pad * 2) * scaleX);
      const rh = Math.min(origH - ry, (bh + pad * 2.3) * scaleY);

      if (rw < 6 || rh < 5) continue;
      boxes.push({ x: rx, y: ry, width: rw, height: rh });
    }
  }

  // Merge fragmented boxes on the same horizontal baseline (e.g. "一" + "站通")
  const merged: RawBox[] = [];
  boxes.sort((a, b) => (a.y + a.height / 2) - (b.y + b.height / 2) || a.x - b.x);
  for (const b of boxes) {
    let hit = false;
    for (const m of merged) {
      const cyB = b.y + b.height / 2;
      const cyM = m.y + m.height / 2;
      const minH = Math.min(b.height, m.height);
      const maxH = Math.max(b.height, m.height);
      const gap = Math.max(0, Math.max(b.x, m.x) - Math.min(b.x + b.width, m.x + m.width));
      if (Math.abs(cyB - cyM) <= minH * 0.6 && gap <= maxH * 1.4 && maxH / Math.max(1, minH) < 2.2) {
        const x0 = Math.min(m.x, b.x);
        const y0 = Math.min(m.y, b.y);
        const x1 = Math.max(m.x + m.width, b.x + b.width);
        const y1 = Math.max(m.y + m.height, b.y + b.height);
        m.x = x0;
        m.y = y0;
        m.width = x1 - x0;
        m.height = y1 - y0;
        hit = true;
        break;
      }
    }
    if (!hit) merged.push({ ...b });
  }

  // Sort reading order: top-to-bottom bands, left-to-right
  merged.sort((a, b) => {
    const midYDiff = (a.y + a.height / 2) - (b.y + b.height / 2);
    const tol = Math.min(a.height, b.height) * 0.55;
    if (Math.abs(midYDiff) > tol) return midYDiff;
    return a.x - b.x;
  });

  return merged.slice(0, 60);
}

function ctcGreedyDecode(
  logits: Float32Array,
  timeSteps: number,
  vocabSize: number,
): { text: string; score: number } {
  let prevIdx = 0;
  const chars: string[] = [];
  let confSum = 0;
  let confCount = 0;

  for (let t = 0; t < timeSteps; t++) {
    const base = t * vocabSize;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let c = 0; c < vocabSize; c++) {
      const v = logits[base + c]!;
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prevIdx) {
      const ch = dictChars[bestIdx - 1];
      if (ch !== undefined) {
        chars.push(ch);
        confSum += bestVal;
        confCount++;
      }
    }
    prevIdx = bestIdx;
  }

  return {
    text: chars.join('').trim(),
    score: confCount > 0 ? confSum / confCount : 0,
  };
}

async function initOcr(msg: InitMsg): Promise<void> {
  const isolated = typeof self !== 'undefined' && Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  const hw = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = isolated ? Math.min(4, Math.max(2, hw)) : 1;
  ort.env.wasm.proxy = false;

  const [detBuf, recBuf, keysBuf] = await Promise.all([
    fetchCached(msg.detUrl, msg.cacheName),
    fetchCached(msg.recUrl, msg.cacheName),
    fetchCached(msg.keysUrl, msg.cacheName),
  ]);

  const rawKeys = new TextDecoder('utf-8').decode(keysBuf);
  dictChars = rawKeys.split(/\r?\n/);
  // Strip trailing empty line if present, keep space at end as PP-OCR convention
  if (dictChars.length > 0 && dictChars[dictChars.length - 1] === '') {
    dictChars.pop();
  }
  dictChars.push(' ');

  const opts: ort.InferenceSession.SessionOptions = {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  };

  detSession = await ort.InferenceSession.create(detBuf, opts);
  recSession = await ort.InferenceSession.create(recBuf, opts);
  post({ type: 'ready' });
}

async function recognize(msg: DetectMsg): Promise<Array<{ text: string; box: RawBox; score: number }>> {
  if (!detSession || !recSession) throw new Error('OCR not initialized');
  const srcRgba = new Uint8ClampedArray(msg.rgba);
  const { width: origW, height: origH } = msg;

  // Resize preserving aspect ratio, multiples of 32
  const maxDim = Math.max(origW, origH);
  const ratio = maxDim > DET_MAX_SIDE ? DET_MAX_SIDE / maxDim : 1;
  const dw = Math.max(32, Math.round((origW * ratio) / 32) * 32);
  const dh = Math.max(32, Math.round((origH * ratio) / 32) * 32);
  const resized = resizeBilinearRgba(srcRgba, origW, origH, dw, dh);

  // ImageNet normalization (BGR order expected by PaddleOCR PP-OCRv4)
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const detInput = new Float32Array(3 * dw * dh);
  const plane = dw * dh;
  for (let i = 0; i < plane; i++) {
    const r = resized[i * 4]! / 255;
    const g = resized[i * 4 + 1]! / 255;
    const b = resized[i * 4 + 2]! / 255;
    detInput[i] = (b - mean[0]!) / std[0]!;
    detInput[plane + i] = (g - mean[1]!) / std[1]!;
    detInput[plane * 2 + i] = (r - mean[2]!) / std[2]!;
  }

  const detInName = detSession.inputNames[0]!;
  const detTensor = new ort.Tensor('float32', detInput, [1, 3, dh, dw]);
  const detOut = await detSession.run({ [detInName]: detTensor });
  detTensor.dispose();
  const detOutTensor = detOut[detSession.outputNames[0]!]!;
  const probMap = Float32Array.from(detOutTensor.data as Float32Array);
  detOutTensor.dispose();

  const boxes = extractTextBoxes(probMap, dw, dh, origW, origH);
  const results: Array<{ text: string; box: RawBox; score: number }> = [];
  const recInName = recSession.inputNames[0]!;
  const recOutName = recSession.outputNames[0]!;

  for (const box of boxes) {
    // Skip tall vertical slivers or micro boxes that are unlikely horizontal lines
    const crop = cropRgba(srcRgba, origW, origH, box);
    if (crop.width < 8 || crop.height < 6) continue;

    const scale = REC_HEIGHT / crop.height;
    const rw = Math.min(REC_MAX_WIDTH, Math.max(32, Math.ceil((crop.width * scale) / 4) * 4));
    const rc = resizeBilinearRgba(crop.data, crop.width, crop.height, rw, REC_HEIGHT);
    const recPlane = rw * REC_HEIGHT;
    const recInput = new Float32Array(3 * recPlane);
    for (let i = 0; i < recPlane; i++) {
      const r = rc[i * 4]! / 255;
      const g = rc[i * 4 + 1]! / 255;
      const b = rc[i * 4 + 2]! / 255;
      recInput[i] = (b - 0.5) / 0.5;
      recInput[recPlane + i] = (g - 0.5) / 0.5;
      recInput[recPlane * 2 + i] = (r - 0.5) / 0.5;
    }

    const recTensor = new ort.Tensor('float32', recInput, [1, 3, REC_HEIGHT, rw]);
    const recOut = await recSession.run({ [recInName]: recTensor });
    recTensor.dispose();
    const outTensor = recOut[recOutName]!;
    const dims = outTensor.dims;
    const timeSteps = dims[1] ?? 0;
    const vocabSize = dims[2] ?? 0;
    const decoded = ctcGreedyDecode(outTensor.data as Float32Array, timeSteps, vocabSize);
    outTensor.dispose();

    if (decoded.text && decoded.score >= 0.35) {
      results.push({ text: decoded.text, box, score: decoded.score });
    }
  }

  return results;
}

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    try {
      await initOcr(msg);
    } catch (err) {
      post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
    }
  } else if (msg.type === 'recognize') {
    try {
      const items = await recognize(msg);
      post({ type: 'result', id: msg.id, items });
    } catch (err) {
      post({
        type: 'result',
        id: msg.id,
        items: [],
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
