/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web';
import { T5Gemma2BpeTokenizer } from './t5gemma2Tokenizer.ts';

interface InitMessage {
  type: 'init';
  repoBaseUrl: string;
  cacheName: string;
}

interface InferMessage {
  type: 'infer';
  id: number;
  input: string;
}

interface DisposeMessage {
  type: 'dispose';
}

type WorkerIn = InitMessage | InferMessage | DisposeMessage;

const DEFAULT_NUM_DECODER_LAYERS = 4;
const HEAD_DIM = 256;
const MAX_SRC_TOKENS = 64;
const NO_REPEAT_NGRAM = 3;

let tokenizer: T5Gemma2BpeTokenizer | null = null;
let encSession: ort.InferenceSession | null = null;
let decSession: ort.InferenceSession | null = null;
let numDecoderLayers = DEFAULT_NUM_DECODER_LAYERS;
let activeBackend: 'webgpu' | 'wasm' = 'wasm';

function post(msg: Record<string, unknown>): void {
  self.postMessage(msg);
}

async function fetchWithCache(
  url: string,
  cacheName: string,
  onProgress?: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  const hasCache = typeof caches !== 'undefined';
  const cache = hasCache ? await caches.open(cacheName) : null;
  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = await cached.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength);
      return buf;
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const total = Number.parseInt(res.headers.get('Content-Length') || '0', 10) || 0;
  if (!res.body) {
    const buf = await res.arrayBuffer();
    if (cache) {
      await cache.put(url, new Response(buf, { headers: res.headers }));
    }
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total);
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.buffer, {
          status: 200,
          headers: { 'Content-Type': res.headers.get('Content-Type') || 'application/octet-stream' },
        }),
      );
    } catch {
      // Ignore quota errors
    }
  }

  return merged.buffer;
}

function applyNoRepeatNgramMask(
  logits: Float32Array,
  sequence: readonly number[],
  ngramSize: number,
): void {
  if (ngramSize <= 1 || sequence.length < ngramSize - 1) return;
  const prefixLen = ngramSize - 1;
  const tailStart = sequence.length - prefixLen;
  const limit = sequence.length - ngramSize + 1;
  for (let i = 0; i < limit; i++) {
    let matches = true;
    for (let j = 0; j < prefixLen; j++) {
      if (sequence[i + j] !== sequence[tailStart + j]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      const bannedId = sequence[i + prefixLen]!;
      if (bannedId >= 0 && bannedId < logits.length) {
        logits[bannedId] = -1e9;
      }
    }
  }
}

function computeMaxNewTokens(input: string): number {
  const len = Array.from(input).length;
  return Math.min(48, Math.max(8, Math.ceil(len * 1.4) + 4));
}

async function initModels(msg: InitMessage): Promise<void> {
  const base = msg.repoBaseUrl.endsWith('/') ? msg.repoBaseUrl : `${msg.repoBaseUrl}/`;
  const tLoadStart = performance.now();

  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  const files = [
    { key: 'tokenizer', url: `${base}tokenizer.json`, estBytes: 500_197 },
    { key: 'encoder', url: `${base}onnx/encoder_model_fp16.onnx`, estBytes: 159_776_269 },
    { key: 'decoder', url: `${base}onnx/decoder_model_fp16.onnx`, estBytes: 90_894_771 },
  ];
  const totalEst = files.reduce((s, f) => s + f.estBytes, 0);
  let finishedBytes = 0;

  post({ type: 'status', status: 'downloading', progress: 0 });
  const buffers: Record<string, ArrayBuffer> = {};

  for (const file of files) {
    buffers[file.key] = await fetchWithCache(file.url, msg.cacheName, (loaded, total) => {
      const curTotal = total > 0 ? total : file.estBytes;
      const pct = Math.min(0.99, (finishedBytes + Math.min(loaded, curTotal)) / totalEst);
      post({ type: 'status', status: 'downloading', progress: pct });
    });
    finishedBytes += buffers[file.key]!.byteLength;
  }

  post({ type: 'status', status: 'loading', progress: 1 });
  const tokText = new TextDecoder('utf-8').decode(buffers.tokenizer);
  tokenizer = T5Gemma2BpeTokenizer.fromJsonString(tokText);

  activeBackend = 'wasm';
  const wasmOpts: ort.InferenceSession.SessionOptions = {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  };
  encSession = await ort.InferenceSession.create(buffers.encoder!, wasmOpts);
  decSession = await ort.InferenceSession.create(buffers.decoder!, wasmOpts);
  const detectedLayers = decSession.inputNames.filter((n) => n.startsWith('past_self_k_')).length;
  numDecoderLayers = detectedLayers > 0 ? detectedLayers : DEFAULT_NUM_DECODER_LAYERS;

  console.info(
    `[CantoneseModel] ready backend=wasm threads=1 layers=${numDecoderLayers} load=${Math.round(performance.now() - tLoadStart)}ms`,
  );
  post({ type: 'status', status: 'ready', backend: activeBackend });
}

async function runInfer(src: string): Promise<string> {
  if (!tokenizer || !encSession || !decSession) {
    throw new Error('Model not initialized');
  }
  let ids = tokenizer.encode(src, true);
  if (ids.length > MAX_SRC_TOKENS) ids = ids.slice(0, MAX_SRC_TOKENS);
  const seqLen = ids.length;
  const maxNew = computeMaxNewTokens(src);

  const inputIds = new ort.Tensor('int64', BigInt64Array.from(ids.map((x) => BigInt(x))), [1, seqLen]);
  const attnMask = new ort.Tensor('int64', BigInt64Array.from(ids.map(() => 1n)), [1, seqLen]);

  const crossKvs = await encSession.run({
    input_ids: inputIds,
    attention_mask: attnMask,
  });

  const emptyKv = new ort.Tensor('float32', new Float32Array(0), [1, 1, 0, HEAD_DIM]);
  let pastSelfKvs: Record<string, ort.Tensor> = {};
  for (let i = 0; i < numDecoderLayers; i++) {
    pastSelfKvs[`past_self_k_${i}`] = emptyKv;
    pastSelfKvs[`past_self_v_${i}`] = emptyKv;
  }

  let curToken = tokenizer.bosId;
  const fullSeq: number[] = [tokenizer.bosId];
  const generated: number[] = [];

  for (let step = 0; step < maxNew; step++) {
    const curIds = new ort.Tensor('int64', BigInt64Array.from([BigInt(curToken)]), [1, 1]);
    const posIds = new ort.Tensor('int64', BigInt64Array.from([BigInt(step)]), [1, 1]);

    const feed: Record<string, ort.Tensor> = {
      input_ids: curIds,
      position_ids: posIds,
      encoder_attention_mask: attnMask,
      ...crossKvs,
      ...pastSelfKvs,
    };

    const outs = await decSession.run(feed);
    curIds.dispose();
    posIds.dispose();

    const logitsTensor = outs.logits;
    if (!logitsTensor) throw new Error('Missing logits output');
    const rawLogits = (await logitsTensor.getData()) as Float32Array;
    const vocabLen = tokenizer.vocabSize;
    const startOffset = rawLogits.length > vocabLen ? rawLogits.length - vocabLen : 0;
    const stepLogits = Float32Array.from(rawLogits.subarray(startOffset));
    logitsTensor.dispose();

    applyNoRepeatNgramMask(stepLogits, fullSeq, NO_REPEAT_NGRAM);

    let nextTok = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < stepLogits.length; i++) {
      const score = stepLogits[i]!;
      if (score > bestScore) {
        bestScore = score;
        nextTok = i;
      }
    }

    if (step > 0) {
      for (const prev of Object.values(pastSelfKvs)) {
        if (prev !== emptyKv) prev.dispose();
      }
      pastSelfKvs = {};
    }

    if (nextTok === tokenizer.eosId) {
      for (const [k, v] of Object.entries(outs)) {
        if (k !== 'logits') v.dispose();
      }
      break;
    }

    generated.push(nextTok);
    fullSeq.push(nextTok);
    curToken = nextTok;

    const nextPast: Record<string, ort.Tensor> = {};
    for (const [k, v] of Object.entries(outs)) {
      if (k === 'logits') continue;
      if (k.startsWith('present_self_k_')) {
        nextPast[k.replace('present_self_k_', 'past_self_k_')] = v;
      } else if (k.startsWith('present_self_v_')) {
        nextPast[k.replace('present_self_v_', 'past_self_v_')] = v;
      } else {
        v.dispose();
      }
    }
    pastSelfKvs = nextPast;
  }

  for (const v of Object.values(pastSelfKvs)) {
    if (v !== emptyKv) v.dispose();
  }
  emptyKv.dispose();
  for (const v of Object.values(crossKvs)) {
    v.dispose();
  }
  inputIds.dispose();
  attnMask.dispose();

  return tokenizer.decode(generated, true).trim();
}

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    try {
      await initModels(msg);
    } catch (err) {
      post({
        type: 'status',
        status: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
  } else if (msg.type === 'infer') {
    try {
      const t0 = performance.now();
      const text = await runInfer(msg.input);
      console.info(`[CantoneseModel] infer ${Math.round(performance.now() - t0)}ms input_len=${Array.from(msg.input).length}`);
      post({ type: 'result', id: msg.id, text });
    } catch (err) {
      post({
        type: 'result',
        id: msg.id,
        text: null,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  } else if (msg.type === 'dispose') {
    await encSession?.release();
    await decSession?.release();
    encSession = null;
    decSession = null;
    tokenizer = null;
    post({ type: 'disposed' });
  }
};
