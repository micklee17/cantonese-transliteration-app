export type TransliterationMode = 'mandarinPinyin' | 'jyutping';

export interface TransliterationToken {
  readonly character: string;
  readonly isCjk: boolean;
  readonly jyutping?: string;
  readonly tonelessJyutping?: string;
  readonly mandarinPinyin?: string;
  readonly phraseGroupId: number;
}

export interface TransliterationResult {
  readonly sourceText: string;
  readonly processedText: string;
  readonly tokens: readonly TransliterationToken[];
  readonly stage: PreprocessStage;
}

export type PreprocessStage =
  | 'empty'
  | 'whitelist'
  | 'pureCantonese'
  | 'colloquialCache'
  | 'localModel'
  | 'cloudModel'
  | 'passthrough';

export interface PreprocessOutcome {
  readonly text: string;
  readonly stage: PreprocessStage;
}

export interface LocalModelStatusEvent {
  readonly status: 'idle' | 'downloading' | 'loading' | 'ready' | 'error';
  readonly progress?: number;
  readonly message?: string;
  readonly backend?: 'webgpu' | 'wasm' | 'cloud';
}

export interface LocalCantoneseModelRunner {
  rewrite(input: string): Promise<string | null>;
  getStatus(): LocalModelStatusEvent;
}

export interface TextPreprocessor {
  preprocessSync(input: string): PreprocessOutcome;
  preprocess(input: string): Promise<PreprocessOutcome>;
}

export interface OcrBox {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface OcrAnnotatedLine {
  readonly id: string;
  readonly text: string;
  readonly box: OcrBox;
  readonly score: number;
  readonly transliteration: TransliterationResult;
}

export interface OcrScanResult {
  readonly lines: readonly OcrAnnotatedLine[];
  readonly imageWidth: number;
  readonly imageHeight: number;
}

export function annotationFor(
  token: TransliterationToken,
  mode: TransliterationMode = 'mandarinPinyin',
): string | undefined {
  if (!token.isCjk) return undefined;
  return mode === 'jyutping'
    ? (token.jyutping ?? token.tonelessJyutping)
    : token.mandarinPinyin;
}

export function formattedPronunciation(
  result: TransliterationResult,
  mode: TransliterationMode = 'mandarinPinyin',
): string {
  const parts: string[] = [];
  for (const token of result.tokens) {
    const reading = annotationFor(token, mode);
    if (reading) parts.push(reading);
  }
  return parts.join(' ');
}

export function formattedCopyText(
  result: TransliterationResult,
  mode: TransliterationMode = 'mandarinPinyin',
): string {
  const pron = formattedPronunciation(result, mode);
  if (!pron) return result.processedText;
  return `${result.processedText}\n${pron}`;
}
