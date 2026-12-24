import { useEffect, useRef, useState } from 'react';
import type { UiStrings } from '../i18n/uiStrings.ts';
import { formattedPronunciation, type OcrAnnotatedLine, type OcrScanResult } from '../engine/types.ts';

interface Props {
  imageUrl: string;
  scanResult: OcrScanResult;
  selectedLineId: string | null;
  showAllCallouts: boolean;
  strings: UiStrings;
  onSelectLine: (line: OcrAnnotatedLine | null) => void;
}

/**
 * Dense-text OCR canvas with Google Translate-style overlay toggle:
 * - Default (`showAllCallouts = false`): faint underline/frame only; tap a line for ONE callout.
 * - Overlay ON (`showAllCallouts = true`): shows compact callouts above/below every detected line.
 * - Supports drag pan + mouse wheel / button / pinch zoom.
 */
export function DenseOcrCanvas({
  imageUrl,
  scanResult,
  selectedLineId,
  showAllCallouts,
  strings,
  onSelectLine,
}: Props) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [stageSize, setStageSize] = useState({ w: 360, h: 420 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; panX: number; panY: number; moved: boolean }>({
    active: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
    moved: false,
  });
  const pinchRef = useRef<{ dist: number; startZoom: number } | null>(null);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      setStageSize({ w: el.clientWidth || 360, h: el.clientHeight || 420 });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [imageUrl]);

  const imgW = scanResult.imageWidth || 1;
  const imgH = scanResult.imageHeight || 1;
  const fitScale = Math.min(stageSize.w / imgW, stageSize.h / imgH);
  const drawW = imgW * fitScale;
  const drawH = imgH * fitScale;
  const baseOffsetX = (stageSize.w - drawW) / 2;
  const baseOffsetY = (stageSize.h - drawH) / 2;

  const selectedLine = scanResult.lines.find((l) => l.id === selectedLineId) ?? null;

  const clampZoom = (next: number) => Math.min(4, Math.max(1, next));

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('.ocr-hotspot')) return;
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      panX: pan.x,
      panY: pan.y,
      moved: false,
    };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) dragRef.current.moved = true;
    setPan({ x: dragRef.current.panX + dx, y: dragRef.current.panY + dy });
  };

  const onPointerUp = () => {
    if (dragRef.current.active && !dragRef.current.moved) {
      onSelectLine(null);
    }
    dragRef.current.active = false;
  };

  const onWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    setZoom((z) => {
      const next = clampZoom(z * factor);
      if (next === 1) setPan({ x: 0, y: 0 });
      return next;
    });
  };

  const onTouchStart = (e: React.TouchEvent<HTMLDivElement>) => {
    if (e.touches.length === 2) {
      const t0 = e.touches[0]!;
      const t1 = e.touches[1]!;
      pinchRef.current = {
        dist: Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY),
        startZoom: zoom,
      };
    }
  };

  const onTouchMove = (e: React.TouchEvent<HTMLDivElement>) => {
    if (e.touches.length === 2 && pinchRef.current) {
      const t0 = e.touches[0]!;
      const t1 = e.touches[1]!;
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      const next = clampZoom(pinchRef.current.startZoom * (dist / Math.max(1, pinchRef.current.dist)));
      setZoom(next);
      if (next === 1) setPan({ x: 0, y: 0 });
    }
  };

  const onTouchEnd = () => {
    pinchRef.current = null;
  };

  return (
    <div
      ref={stageRef}
      className="dense-stage"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onWheel={onWheel}
      onTouchStart={onTouchStart}
      onTouchMove={onTouchMove}
      onTouchEnd={onTouchEnd}
    >
      <div className="scan-zoom-bar">
        <button
          type="button"
          className="px-btn"
          style={{ fontSize: 12, padding: '5px 8px' }}
          aria-label={strings.zoomOut}
          onClick={() => {
            const next = clampZoom(zoom / 1.3);
            setZoom(next);
            if (next === 1) setPan({ x: 0, y: 0 });
          }}
        >
          -
        </button>
        <button
          type="button"
          className="px-btn"
          style={{ fontSize: 11, padding: '5px 7px', fontFamily: 'var(--font-px)' }}
          onClick={() => {
            setZoom(1);
            setPan({ x: 0, y: 0 });
          }}
        >
          {Math.round(zoom * 100)}%
        </button>
        <button
          type="button"
          className="px-btn"
          style={{ fontSize: 12, padding: '5px 8px' }}
          aria-label={strings.zoomIn}
          onClick={() => setZoom((z) => clampZoom(z * 1.3))}
        >
          +
        </button>
      </div>

      <div
        className="dense-transform"
        style={{
          width: drawW,
          height: drawH,
          transform: `translate(${baseOffsetX + pan.x}px, ${baseOffsetY + pan.y}px) scale(${zoom})`,
        }}
      >
        <img
          src={imageUrl}
          alt=""
          className="dense-image"
          style={{ width: drawW, height: drawH }}
          draggable={false}
        />

        {/* Faint hotspot frames ONLY — zero clutter until tapped */}
        {scanResult.lines.map((line) => {
          const isSelected = line.id === selectedLineId;
          return (
            <button
              key={line.id}
              type="button"
              className={`ocr-hotspot${isSelected ? ' selected' : ''}`}
              aria-label={line.text}
              style={{
                left: line.box.x * fitScale,
                top: line.box.y * fitScale,
                width: Math.max(18, line.box.width * fitScale),
                height: Math.max(14, line.box.height * fitScale),
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSelectLine(line);
              }}
            />
          );
        })}

        {/* Callout pills: either all detected lines OR only the tapped line */}
        {(showAllCallouts ? scanResult.lines : selectedLine ? [selectedLine] : []).map((line) => {
          const pron = formattedPronunciation(line.transliteration, 'mandarinPinyin');
          if (!pron) return null;
          const isSelected = line.id === selectedLineId;
          const bx = line.box.x * fitScale;
          const by = line.box.y * fitScale;
          const bh = line.box.height * fitScale;
          const placeBelow = by < 30;
          const calloutTop = placeBelow ? by + bh + 4 : Math.max(2, by - 26);
          const calloutLeft = Math.max(4, Math.min(drawW - 140, bx));
          return (
            <div
              key={`c_${line.id}`}
              className={`ocr-callout${showAllCallouts && !isSelected ? ' compact' : ''}`}
              data-testid={isSelected ? 'active-ocr-callout' : 'ocr-callout-item'}
              style={{
                left: calloutLeft,
                top: calloutTop,
                maxWidth: Math.max(120, drawW - calloutLeft - 4),
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
            >
              {pron}
            </div>
          );
        })}
      </div>
    </div>
  );
}
