import { useEffect, useRef, useState } from 'react';
import type { WebCantoneseModelRunner } from '../engine/onnxT5Gemma2Runner.ts';
import type { TelemetryService } from '../engine/telemetryService.ts';
import type { CantoneseTransliterationPipeline } from '../engine/transliterationPipeline.ts';
import type { WebCantoneseTtsService } from '../engine/ttsService.ts';
import {
  formattedCopyText,
  formattedPronunciation,
  type LocalModelStatusEvent,
  type TransliterationResult,
} from '../engine/types.ts';
import { playPixelBeep } from '../utils/pixelSfx.ts';
import { IconClose, IconCopy, IconPaste, IconSpeaker, IconStop } from './PixelIcons.tsx';
import { RubyTextView } from './RubyTextView.tsx';

interface Props {
  pipeline: CantoneseTransliterationPipeline;
  modelRunner: WebCantoneseModelRunner;
  modelStatus: LocalModelStatusEvent;
  ttsService: WebCantoneseTtsService;
  telemetry: TelemetryService;
  text: string;
  onTextChange: (next: string) => void;
  sfxEnabled: boolean;
  onToast: (msg: string) => void;
}

const SPEED_OPTIONS = [
  { label: '慢', value: 0.72 },
  { label: '中', value: 0.9 },
  { label: '快', value: 1.15 },
] as const;

export function TextInputScreen({
  pipeline,
  modelRunner,
  modelStatus,
  ttsService,
  telemetry,
  text,
  onTextChange,
  sfxEnabled,
  onToast,
}: Props) {
  const [colloquial, setColloquial] = useState(true);
  const [isInferring, setIsInferring] = useState(false);
  const [activeTtsText, setActiveTtsText] = useState<string | null>(ttsService.getActiveText());
  const [ttsRate, setTtsRate] = useState<number>(ttsService.getRate());
  const [result, setResult] = useState<TransliterationResult>(() =>
    pipeline.transliterateSync(text, true),
  );
  const reqIdRef = useRef(0);

  useEffect(() => {
    return ttsService.subscribe(() => {
      setActiveTtsText(ttsService.getActiveText());
      setTtsRate(ttsService.getRate());
    });
  }, [ttsService]);

  useEffect(() => {
    const reqId = ++reqIdRef.current;
    const syncRes = pipeline.transliterateSync(text, colloquial);
    setResult(syncRes);
    setIsInferring(false);

    if (!text.trim()) return;

    if (colloquial && modelStatus.status === 'ready') {
      const timer = setTimeout(async () => {
        if (reqId !== reqIdRef.current) return;
        setIsInferring(true);
        try {
          const asyncRes = await pipeline.transliterate(text, true);
          if (reqId !== reqIdRef.current) return;
          setIsInferring(false);
          setResult(asyncRes);
          telemetry.scheduleTextEvent(text, asyncRes.processedText, asyncRes.stage);
        } catch {
          if (reqId === reqIdRef.current) setIsInferring(false);
        }
      }, 280);
      return () => clearTimeout(timer);
    }

    telemetry.scheduleTextEvent(text, syncRes.processedText, syncRes.stage);
  }, [text, colloquial, pipeline, modelRunner, modelStatus.status, telemetry]);

  const hasInput = text.trim().length > 0;
  const pron = formattedPronunciation(result, 'mandarinPinyin');
  const hasPron = pron.length > 0;
  const norm = (s: string) => s.replace(/\s+/g, ' ').trim();
  const hasRewrite = colloquial && norm(result.processedText) !== norm(text) && norm(result.processedText).length > 0;
  const fullText = result.processedText.trim();
  const isSpeakingFull = activeTtsText === fullText;

  const handlePaste = async () => {
    try {
      const pasted = (await navigator.clipboard.readText()).trim();
      if (pasted) {
        playPixelBeep(sfxEnabled, 740);
        onTextChange(pasted);
      }
    } catch {
      onToast('請手動貼上');
    }
  };

  const handleCopy = async () => {
    const payload = formattedCopyText(result, 'mandarinPinyin');
    if (!payload.trim()) return;
    try {
      await navigator.clipboard.writeText(payload);
      playPixelBeep(sfxEnabled, 880);
      onToast('已複製');
    } catch {
      onToast('複製失敗');
    }
  };

  const dotClass =
    isInferring || modelStatus.status === 'loading' || modelStatus.status === 'downloading'
      ? 'loading'
      : modelStatus.status === 'ready'
        ? 'ready'
        : modelStatus.status === 'error'
          ? 'error'
          : 'idle';

  return (
    <main className="input-screen">
      <section className="px-card">
        <div className="input-row">
          <textarea
            className="px-textarea"
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder="輸入中文"
            rows={3}
            aria-label="輸入中文"
          />
          <div className="input-side-actions">
            {hasInput && (
              <button
                type="button"
                className="px-btn px-btn-icon"
                aria-label="清除"
                title="清除"
                onClick={() => {
                  ttsService.stop();
                  playPixelBeep(sfxEnabled, 420);
                  onTextChange('');
                }}
              >
                <IconClose size={14} />
              </button>
            )}
            <button
              type="button"
              className="px-btn px-btn-icon"
              aria-label="貼上"
              title="貼上"
              onClick={handlePaste}
            >
              <IconPaste size={14} />
            </button>
          </div>
        </div>

        <div className="input-footer-row">
          <span>粵語口語</span>
          <span className={`status-dot ${dotClass}`} aria-hidden="true" />
          <div style={{ flex: 1 }} />
          <button
            type="button"
            role="switch"
            aria-checked={colloquial}
            aria-label="粵語口語"
            className={`px-switch${colloquial ? ' on' : ''}`}
            onClick={() => {
              ttsService.stop();
              playPixelBeep(sfxEnabled, colloquial ? 480 : 720);
              setColloquial((v) => !v);
            }}
          >
            <span className="px-switch-knob" />
          </button>
        </div>
      </section>

      {hasInput && (
        <section className={`px-card${hasPron ? ' px-card-accent' : ''}`}>
          <RubyTextView
            result={result}
            mode="mandarinPinyin"
            highlightedText={activeTtsText}
            onPhraseTap={(phrase) => {
              playPixelBeep(sfxEnabled, 700, 0.03);
              ttsService.speak(phrase);
            }}
          />

          {hasRewrite && (
            <div className="rewrite-line" data-testid="colloquial-rewrite">
              {result.processedText}
            </div>
          )}

          {hasPron && (
            <>
              <div className="pinyin-output" data-testid="pinyin-output">
                {pron}
              </div>
              <div className="output-actions">
                <div className="speed-pills">
                  {SPEED_OPTIONS.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`px-btn${Math.abs(ttsRate - opt.value) < 0.05 ? ' px-btn-primary' : ''}`}
                      style={{ fontSize: 12, padding: '6px 8px' }}
                      onClick={() => {
                        playPixelBeep(sfxEnabled, 600, 0.03);
                        ttsService.setRate(opt.value);
                      }}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className="px-btn px-btn-primary"
                    aria-label={isSpeakingFull ? '停止' : '朗讀'}
                    onClick={() => ttsService.speak(fullText)}
                  >
                    {isSpeakingFull ? <IconStop size={14} /> : <IconSpeaker size={14} />}
                  </button>
                  <button
                    type="button"
                    className="px-btn"
                    aria-label="複製"
                    onClick={handleCopy}
                  >
                    <IconCopy size={14} />
                  </button>
                </div>
              </div>
            </>
          )}
        </section>
      )}
    </main>
  );
}
