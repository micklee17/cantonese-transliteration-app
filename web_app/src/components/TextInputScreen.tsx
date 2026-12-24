import { useEffect, useRef, useState } from 'react';
import type { UiStrings } from '../i18n/uiStrings.ts';
import type { TelemetryService } from '../engine/telemetryService.ts';
import type { CantoneseTransliterationPipeline } from '../engine/transliterationPipeline.ts';
import type { WebCantoneseTtsService } from '../engine/ttsService.ts';
import {
  formattedCopyText,
  formattedPronunciation,
  type LocalModelStatusEvent,
  type TransliterationResult,
} from '../engine/types.ts';
import { IconClose, IconCopy, IconPaste, IconSpeaker, IconStop } from './PixelIcons.tsx';
import { RubyTextView } from './RubyTextView.tsx';

interface Props {
  pipeline: CantoneseTransliterationPipeline;
  modelStatus: LocalModelStatusEvent;
  ttsService: WebCantoneseTtsService;
  telemetry: TelemetryService;
  strings: UiStrings;
  text: string;
  onTextChange: (next: string) => void;
  onToast: (msg: string) => void;
}

export function TextInputScreen({
  pipeline,
  modelStatus,
  ttsService,
  telemetry,
  strings,
  text,
  onTextChange,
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

  const speedOptions = [
    { label: strings.speedSlow, value: 0.72 },
    { label: strings.speedNormal, value: 0.9 },
    { label: strings.speedFast, value: 1.15 },
  ] as const;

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
      }, 240);
      return () => clearTimeout(timer);
    }

    telemetry.scheduleTextEvent(text, syncRes.processedText, syncRes.stage);
  }, [text, colloquial, pipeline, modelStatus.status, telemetry]);

  const hasInput = text.trim().length > 0;
  const pron = formattedPronunciation(result, 'mandarinPinyin');
  const hasPron = pron.length > 0;
  const norm = (s: string) => s.replace(/\s+/g, ' ').trim();
  const hasRewrite =
    colloquial &&
    norm(result.processedText) !== norm(text) &&
    norm(result.processedText).length > 0;
  const fullText = result.processedText.trim();
  const isSpeakingFull = activeTtsText === fullText;

  const handlePaste = async () => {
    try {
      const pasted = (await navigator.clipboard.readText()).trim();
      if (pasted) onTextChange(pasted);
    } catch {
      onToast(strings.pasteManual);
    }
  };

  const handleCopy = async () => {
    const payload = formattedCopyText(result, 'mandarinPinyin');
    if (!payload.trim()) return;
    try {
      await navigator.clipboard.writeText(payload);
      onToast(strings.copied);
    } catch {
      onToast(strings.copyFailed);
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

  const progressBadge =
    modelStatus.status === 'downloading'
      ? ` ${Math.round((modelStatus.progress ?? 0) * 100)}%`
      : '';

  return (
    <main className="input-screen">
      <section className="px-card">
        <div className="input-row">
          <textarea
            className="px-textarea"
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder={strings.inputPlaceholder}
            rows={3}
            aria-label={strings.inputPlaceholder}
          />
          <div className="input-side-actions">
            {hasInput && (
              <button
                type="button"
                className="px-btn px-btn-icon"
                aria-label={strings.clear}
                title={strings.clear}
                onClick={() => {
                  ttsService.stop();
                  onTextChange('');
                }}
              >
                <IconClose size={14} />
              </button>
            )}
            <button
              type="button"
              className="px-btn px-btn-icon"
              aria-label={strings.paste}
              title={strings.paste}
              onClick={handlePaste}
            >
              <IconPaste size={14} />
            </button>
          </div>
        </div>
      </section>

      {hasInput && (
        <section className={`px-card${hasPron ? ' px-card-accent' : ''}`}>
          {/* Spoken / Written switch inside the output card */}
          <div className="output-header-row">
            <div className="seg-group" role="group" aria-label={`${strings.spoken} / ${strings.written}`}>
              <button
                type="button"
                className={`seg-btn${colloquial ? ' active' : ''}`}
                aria-pressed={colloquial}
                onClick={() => {
                  ttsService.stop();
                  setColloquial(true);
                }}
              >
                <span>{strings.spoken}</span>
                <span className={`status-dot ${dotClass}`} aria-hidden="true" />
                {progressBadge && <span className="status-pct">{progressBadge}</span>}
              </button>
              <button
                type="button"
                className={`seg-btn${!colloquial ? ' active' : ''}`}
                aria-pressed={!colloquial}
                onClick={() => {
                  ttsService.stop();
                  setColloquial(false);
                }}
              >
                {strings.written}
              </button>
            </div>
          </div>

          <RubyTextView
            result={result}
            mode="mandarinPinyin"
            highlightedText={activeTtsText}
            onPhraseTap={(phrase) => ttsService.speak(phrase)}
          />

          {hasRewrite && (
            <div className="rewrite-line" data-testid="colloquial-rewrite">
              {result.processedText}
            </div>
          )}

          {hasPron && (
            <div className="output-actions">
              <div className="speed-pills">
                {speedOptions.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`px-btn${Math.abs(ttsRate - opt.value) < 0.05 ? ' px-btn-primary' : ''}`}
                    style={{ fontSize: 12, padding: '6px 10px' }}
                    onClick={() => ttsService.setRate(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="px-btn px-btn-primary"
                  aria-label={isSpeakingFull ? strings.stop : strings.speak}
                  onClick={() => ttsService.speak(fullText)}
                >
                  {isSpeakingFull ? <IconStop size={14} /> : <IconSpeaker size={14} />}
                </button>
                <button
                  type="button"
                  className="px-btn"
                  aria-label={strings.copy}
                  onClick={handleCopy}
                >
                  <IconCopy size={14} />
                </button>
              </div>
            </div>
          )}
        </section>
      )}
    </main>
  );
}
