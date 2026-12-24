import { useCallback, useEffect, useRef, useState } from 'react';
import type { OcrStatus, WebOcrService } from '../engine/ocrService.ts';
import type { CantoneseTransliterationPipeline } from '../engine/transliterationPipeline.ts';
import type { WebCantoneseTtsService } from '../engine/ttsService.ts';
import {
  formattedCopyText,
  type OcrAnnotatedLine,
  type OcrScanResult,
} from '../engine/types.ts';
import { playPixelBeep } from '../utils/pixelSfx.ts';
import { DenseOcrCanvas } from './DenseOcrCanvas.tsx';
import { IconCamera, IconCopy, IconSend, IconSpeaker, IconUpload } from './PixelIcons.tsx';
import { RubyTextView } from './RubyTextView.tsx';

interface Props {
  pipeline: CantoneseTransliterationPipeline;
  ocrService: WebOcrService;
  ttsService: WebCantoneseTtsService;
  sfxEnabled: boolean;
  onSendToInput: (text: string) => void;
  onToast: (msg: string) => void;
}

export function CameraScanScreen({
  pipeline,
  ocrService,
  ttsService,
  sfxEnabled,
  onSendToInput,
  onToast,
}: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [cameraError, setCameraError] = useState<string | null>(null);
  const [ocrStatus, setOcrStatus] = useState<OcrStatus>(ocrService.getStatus());
  const [isFrozen, setIsFrozen] = useState(false);
  const [frozenUrl, setFrozenUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [scanResult, setScanResult] = useState<OcrScanResult>({
    lines: [],
    imageWidth: 0,
    imageHeight: 0,
  });
  const [liveLine, setLiveLine] = useState<OcrAnnotatedLine | null>(null);
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'canvas' | 'list'>('canvas');

  useEffect(() => ocrService.subscribe(setOcrStatus), [ocrService]);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('請使用 HTTPS 或上傳圖片');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
    } catch {
      setCameraError('無法開啟相機，請上傳圖片');
    }
  }, []);

  useEffect(() => {
    if (!isFrozen) {
      void startCamera();
    } else {
      stopStream();
    }
    return () => stopStream();
  }, [isFrozen, startCamera, stopStream]);

  // Live reticle scan (only crops the center band so live view never floods the screen)
  useEffect(() => {
    if (isFrozen || cameraError || ocrStatus !== 'ready') return;
    let busy = false;
    const timer = setInterval(async () => {
      const video = videoRef.current;
      if (busy || !video || video.readyState < 2 || !video.videoWidth) return;
      busy = true;
      try {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const cw = Math.round(vw * 0.8);
        const ch = Math.round(vh * 0.16);
        const sx = Math.round((vw - cw) / 2);
        const sy = Math.round((vh - ch) * 0.44);
        const canvas = document.createElement('canvas');
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, sx, sy, cw, ch, 0, 0, cw, ch);
        const res = await ocrService.recognizeCanvas(canvas, pipeline);
        setLiveLine(res.lines[0] ?? null);
      } catch {
        // Ignore transient frame errors
      } finally {
        busy = false;
      }
    }, 1100);
    return () => clearInterval(timer);
  }, [isFrozen, cameraError, ocrStatus, ocrService, pipeline]);

  useEffect(() => {
    return () => {
      if (frozenUrl) URL.revokeObjectURL(frozenUrl);
    };
  }, [frozenUrl]);

  const runOcrOnCanvas = async (canvas: HTMLCanvasElement, url: string) => {
    setIsProcessing(true);
    setFrozenUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return url;
    });
    setIsFrozen(true);
    setSelectedLineId(null);
    setViewMode('canvas');
    setScanResult({ lines: [], imageWidth: canvas.width, imageHeight: canvas.height });

    try {
      const res = await ocrService.recognizeCanvas(canvas, pipeline);
      setScanResult(res);
      if (res.lines.length === 0) onToast('未偵測到中文');
    } catch {
      onToast('辨識失敗');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleCapture = async () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || isProcessing) return;
    playPixelBeep(sfxEnabled, 820);
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/jpeg', 0.92));
    const url = blob ? URL.createObjectURL(blob) : canvas.toDataURL('image/jpeg', 0.92);
    await runOcrOnCanvas(canvas, url);
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    playPixelBeep(sfxEnabled, 740);
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      const maxDim = 1600;
      const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      await runOcrOnCanvas(canvas, url);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      onToast('無法讀取圖片');
    };
    img.src = url;
  };

  const handleResume = () => {
    ttsService.stop();
    playPixelBeep(sfxEnabled, 520);
    setIsFrozen(false);
    setSelectedLineId(null);
    setLiveLine(null);
    setScanResult({ lines: [], imageWidth: 0, imageHeight: 0 });
  };

  const selectedIndex = scanResult.lines.findIndex((l) => l.id === selectedLineId);
  const selectedLine = selectedIndex >= 0 ? scanResult.lines[selectedIndex]! : null;

  const stepLine = (delta: number) => {
    if (scanResult.lines.length === 0) return;
    const base = selectedIndex >= 0 ? selectedIndex : 0;
    const nextIdx = (base + delta + scanResult.lines.length) % scanResult.lines.length;
    const target = scanResult.lines[nextIdx]!;
    setSelectedLineId(target.id);
    playPixelBeep(sfxEnabled, 680, 0.03);
  };

  const selectAndSpeak = (line: OcrAnnotatedLine | null) => {
    setSelectedLineId(line?.id ?? null);
    if (line) {
      playPixelBeep(sfxEnabled, 700, 0.03);
    }
  };

  const copySelected = async () => {
    if (!selectedLine) return;
    try {
      await navigator.clipboard.writeText(formattedCopyText(selectedLine.transliteration, 'mandarinPinyin'));
      playPixelBeep(sfxEnabled, 880);
      onToast('已複製');
    } catch {
      onToast('複製失敗');
    }
  };

  return (
    <main className="scan-screen">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        style={{ display: 'none' }}
        onChange={handleFileChange}
      />

      {isFrozen && viewMode === 'list' ? (
        <div className="scan-list-view">
          {scanResult.lines.map((line) => {
            const active = line.id === selectedLineId;
            return (
              <button
                key={line.id}
                type="button"
                className={`scan-list-item${active ? ' selected' : ''}`}
                onClick={() => {
                  selectAndSpeak(line);
                  ttsService.speak(line.transliteration.processedText);
                }}
              >
                <RubyTextView result={line.transliteration} compact />
              </button>
            );
          })}
          {scanResult.lines.length === 0 && (
            <div className="empty-camera-box">
              <span>{isProcessing ? '辨識中...' : '未偵測到中文'}</span>
            </div>
          )}
        </div>
      ) : (
        <div className="scan-viewport">
          {isFrozen && frozenUrl ? (
            <>
              <div className="scan-view-toggle">
                <button
                  type="button"
                  className={`px-btn${viewMode === 'canvas' ? ' px-btn-primary' : ''}`}
                  style={{ fontSize: 12, padding: '5px 8px' }}
                  onClick={() => setViewMode('canvas')}
                >
                  原圖
                </button>
                <button
                  type="button"
                  className="px-btn"
                  style={{ fontSize: 12, padding: '5px 8px' }}
                  onClick={() => setViewMode('list')}
                >
                  清單 ({scanResult.lines.length})
                </button>
              </div>
              <DenseOcrCanvas
                imageUrl={frozenUrl}
                scanResult={scanResult}
                selectedLineId={selectedLineId}
                onSelectLine={selectAndSpeak}
              />
            </>
          ) : cameraError ? (
            <div className="empty-camera-box">
              <span>{cameraError}</span>
              <button
                type="button"
                className="px-btn px-btn-primary"
                onClick={() => fileInputRef.current?.click()}
              >
                <IconUpload size={14} />
                <span>上傳圖片</span>
              </button>
            </div>
          ) : (
            <>
              <video ref={videoRef} className="scan-video" playsInline muted />
              <div className="scan-reticle" aria-hidden="true">
                <span className="scan-reticle-corner tl" />
                <span className="scan-reticle-corner tr" />
                <span className="scan-reticle-corner bl" />
                <span className="scan-reticle-corner br" />
              </div>
              {ocrStatus === 'idle' && (
                <div style={{ position: 'absolute', bottom: 16, zIndex: 8 }}>
                  <button
                    type="button"
                    className="px-btn px-btn-primary"
                    onClick={() => void ocrService.ensureReady().catch(() => onToast('OCR 載入失敗'))}
                  >
                    啟用 OCR
                  </button>
                </div>
              )}
              {ocrStatus === 'loading' && (
                <div className="ocr-callout" style={{ bottom: 18, left: '50%', transform: 'translateX(-50%)' }}>
                  OCR LOADING...
                </div>
              )}
            </>
          )}
        </div>
      )}

      {isFrozen && viewMode === 'list' && (
        <div style={{ background: 'var(--surface)', padding: '6px 12px', borderTop: '2px solid var(--border)', display: 'flex', gap: 6 }}>
          <button
            type="button"
            className="px-btn"
            style={{ fontSize: 12, padding: '5px 8px' }}
            onClick={() => setViewMode('canvas')}
          >
            原圖
          </button>
          <button
            type="button"
            className="px-btn px-btn-primary"
            style={{ fontSize: 12, padding: '5px 8px' }}
            onClick={() => setViewMode('list')}
          >
            清單 ({scanResult.lines.length})
          </button>
        </div>
      )}

      <div className="scan-bottom-panel">
        {/* Live reticle single-line readout OR Frozen Tap-to-Annotate Focus Inspector */}
        {!isFrozen && liveLine && (
          <div className="focus-inspector">
            <RubyTextView
              result={liveLine.transliteration}
              compact
              onPhraseTap={(p) => ttsService.speak(p)}
            />
          </div>
        )}

        {isFrozen && isProcessing && (
          <div style={{ fontFamily: 'var(--font-px)', fontSize: 12, color: 'var(--accent-2)', textAlign: 'center' }}>
            OCR...
          </div>
        )}

        {isFrozen && !isProcessing && selectedLine && (
          <div className="focus-inspector" data-testid="focus-inspector">
            <RubyTextView
              result={selectedLine.transliteration}
              compact
              onPhraseTap={(p) => ttsService.speak(p)}
            />
            <div className="focus-inspector-bar">
              <div style={{ display: 'flex', gap: 4 }}>
                <button
                  type="button"
                  className="px-btn"
                  style={{ padding: '5px 9px', fontFamily: 'var(--font-px)' }}
                  aria-label="上一行"
                  onClick={() => stepLine(-1)}
                >
                  &lt;
                </button>
                <button
                  type="button"
                  className="px-btn"
                  style={{ padding: '5px 9px', fontFamily: 'var(--font-px)' }}
                  aria-label="下一行"
                  onClick={() => stepLine(1)}
                >
                  &gt;
                </button>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  type="button"
                  className="px-btn px-btn-primary"
                  style={{ padding: '6px 9px' }}
                  aria-label="朗讀"
                  onClick={() => ttsService.speak(selectedLine.transliteration.processedText)}
                >
                  <IconSpeaker size={14} />
                </button>
                <button
                  type="button"
                  className="px-btn"
                  style={{ padding: '6px 9px' }}
                  aria-label="複製"
                  onClick={copySelected}
                >
                  <IconCopy size={14} />
                </button>
                <button
                  type="button"
                  className="px-btn"
                  style={{ padding: '6px 9px' }}
                  aria-label="送至輸入"
                  onClick={() => onSendToInput(selectedLine.text)}
                >
                  <IconSend size={14} />
                </button>
              </div>
            </div>
          </div>
        )}

        <div className="scan-controls">
          <button
            type="button"
            className="px-btn"
            onClick={() => fileInputRef.current?.click()}
            aria-label="上傳圖片"
          >
            <IconUpload size={14} />
            <span>圖片</span>
          </button>

          {isFrozen ? (
            <button
              type="button"
              className="px-btn px-btn-primary"
              style={{ padding: '12px 18px' }}
              onClick={handleResume}
            >
              返回掃描
            </button>
          ) : (
            <button
              type="button"
              className="shutter-btn"
              aria-label="拍照"
              disabled={!!cameraError || isProcessing}
              onClick={handleCapture}
            >
              <IconCamera size={22} />
            </button>
          )}

          <button
            type="button"
            className="px-btn"
            disabled={!isFrozen || scanResult.lines.length === 0}
            onClick={() => onSendToInput(scanResult.lines.map((l) => l.text).join('\n'))}
            aria-label="全部送至輸入"
          >
            <IconSend size={14} />
            <span>全部</span>
          </button>
        </div>
      </div>
    </main>
  );
}
