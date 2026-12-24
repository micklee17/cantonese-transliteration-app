import { useEffect, useRef, useState } from 'react';
import type { TelemetryService } from '../engine/telemetryService.ts';
import type { CantoneseTransliterationPipeline } from '../engine/transliterationPipeline.ts';
import type { WebCantoneseTtsService } from '../engine/ttsService.ts';
import {
  formattedCopyText,
  formattedPronunciation,
  type LocalModelStatusEvent,
  type TransliterationResult,
} from '../engine/types.ts';
import type { UiStrings } from '../i18n/uiStrings.ts';
import {
  addHistoryEntry,
  clearHistory,
  loadHistory,
  removeHistoryEntry,
  type HistoryEntry,
} from '../utils/historyStore.ts';
import {
  IconClose,
  IconCopy,
  IconDino,
  IconHistory,
  IconMouth,
  IconPaste,
  IconSpeaker,
  IconStop,
} from './PixelIcons.tsx';
import { RubyTextView } from './RubyTextView.tsx';

interface Props {
  pipeline: CantoneseTransliterationPipeline;
  modelStatus: LocalModelStatusEvent;
  ttsService: WebCantoneseTtsService;
  telemetry: TelemetryService;
  strings: UiStrings;
  text: string;
  onTextChange: (next: string) => void;
  onOpenDino: () => void;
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
  onOpenDino,
  onToast,
}: Props) {
  // Default is Written Cantonese; tapping the mouth icon activates Spoken Cantonese
  const [colloquial, setColloquial] = useState(false);
  const [isFocused, setIsFocused] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>(() => loadHistory());
  const [activeTtsText, setActiveTtsText] = useState<string | null>(ttsService.getActiveText());
  const [ttsRate, setTtsRate] = useState<number>(ttsService.getRate());
  const [result, setResult] = useState<TransliterationResult>(() =>
    pipeline.transliterateSync(text, false),
  );
  const reqIdRef = useRef(0);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const instantSpokenRef = useRef(false);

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

  // Auto-size textarea smoothly when text is present
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    if (!text.trim()) {
      el.style.height = '';
      return;
    }
    el.style.height = 'auto';
    el.style.height = `${Math.min(260, Math.max(68, el.scrollHeight))}px`;
  }, [text]);

  useEffect(() => {
    const reqId = ++reqIdRef.current;
    const syncRes = pipeline.transliterateSync(text, colloquial);
    setResult(syncRes);

    if (!text.trim()) {
      instantSpokenRef.current = false;
      return;
    }

    const histTimer = setTimeout(() => {
      if (reqId === reqIdRef.current) {
        setHistory(addHistoryEntry(text, syncRes.processedText));
      }
    }, 1500);

    if (colloquial && modelStatus.status === 'ready') {
      const delay = instantSpokenRef.current ? 0 : 220;
      instantSpokenRef.current = false;
      const timer = setTimeout(async () => {
        if (reqId !== reqIdRef.current) return;
        try {
          const asyncRes = await pipeline.transliterate(text, true);
          if (reqId !== reqIdRef.current) return;
          setResult(asyncRes);
          setHistory(addHistoryEntry(text, asyncRes.processedText));
          telemetry.scheduleTextEvent(text, asyncRes.processedText, asyncRes.stage);
        } catch {
          // Silently fall back to sync result
        }
      }, delay);
      return () => {
        clearTimeout(histTimer);
        clearTimeout(timer);
      };
    }

    instantSpokenRef.current = false;
    telemetry.scheduleTextEvent(text, syncRes.processedText, syncRes.stage);
    return () => clearTimeout(histTimer);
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
  const showHistory = !hasInput && isFocused && history.length > 0;

  const handlePaste = async () => {
    try {
      const pasted = (await navigator.clipboard.readText()).trim();
      if (pasted) {
        onTextChange(pasted);
        textareaRef.current?.focus();
      }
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

  const toggleSpoken = () => {
    ttsService.stop();
    if (!colloquial) instantSpokenRef.current = true;
    setColloquial((v) => !v);
  };

  return (
    <main className={`input-screen${!hasInput ? ' input-empty' : ''}`}>
      <section className={`px-card input-card${!hasInput ? ' input-card-hero' : ''}`}>
        <div className="input-row">
          <textarea
            ref={textareaRef}
            className={`px-textarea${!hasInput ? ' hero-textarea' : ''}`}
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            onFocus={() => setIsFocused(true)}
            onBlur={() => {
              // Small delay lets clicks on history items register before hiding
              setTimeout(() => setIsFocused(false), 160);
            }}
            placeholder={strings.inputPlaceholder}
            rows={hasInput ? 2 : 3}
            aria-label={strings.inputPlaceholder}
          />
          {hasInput && (
            <div className="input-side-actions">
              <button
                type="button"
                className="px-btn px-btn-icon"
                aria-label={strings.clear}
                title={strings.clear}
                onClick={() => {
                  ttsService.stop();
                  onTextChange('');
                  textareaRef.current?.focus();
                }}
              >
                <IconClose size={14} />
              </button>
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
          )}
        </div>

        {/* Inline History inside the big box when focused & empty */}
        {showHistory && (
          <div className="history-panel" data-testid="history-list">
            <div className="history-header">
              <span>{strings.history}</span>
              <button
                type="button"
                className="history-clear-btn"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setHistory(clearHistory())}
              >
                {strings.clearHistory}
              </button>
            </div>
            <div className="history-list">
              {history.map((item) => (
                <div key={item.text} className="history-item">
                  <button
                    type="button"
                    className="history-item-main"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      onTextChange(item.text);
                      setIsFocused(false);
                    }}
                  >
                    <IconHistory size={14} className="history-icon" />
                    <div className="history-texts">
                      <span className="history-src">{item.text}</span>
                      {item.preview && item.preview !== item.text && (
                        <span className="history-preview">{item.preview}</span>
                      )}
                    </div>
                  </button>
                  <button
                    type="button"
                    className="history-del-btn"
                    aria-label={strings.clear}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => setHistory(removeHistoryEntry(item.text))}
                  >
                    <IconClose size={11} />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Google Translate-style bottom bar inside empty hero box + Dino easter egg */}
        {!hasInput && (
          <div className="input-hero-footer">
            <button type="button" className="px-btn" onClick={handlePaste}>
              <IconPaste size={14} />
              <span>{strings.paste}</span>
            </button>
            <button
              type="button"
              className="dino-trigger"
              aria-label={strings.dinoTitle}
              title={strings.dinoTitle}
              onClick={onOpenDino}
            >
              <IconDino size={20} />
            </button>
          </div>
        )}
      </section>

      {hasInput && (
        <section className={`px-card${hasPron ? ' px-card-accent' : ''}`}>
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
                    style={{ fontSize: 12, padding: '6px 9px' }}
                    onClick={() => ttsService.setRate(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className={`px-btn${colloquial ? ' px-btn-primary' : ''}`}
                  aria-pressed={colloquial}
                  aria-label={strings.spoken}
                  title={strings.spokenTip}
                  data-testid="spoken-mouth-btn"
                  onClick={toggleSpoken}
                >
                  <IconMouth size={16} />
                </button>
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
