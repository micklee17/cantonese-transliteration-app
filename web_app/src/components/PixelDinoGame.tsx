import { useEffect, useRef, useState } from 'react';
import type { UiStrings } from '../i18n/uiStrings.ts';
import type { ColorScheme, FestiveTheme } from '../themes/festiveThemes.ts';
import { IconClose } from './PixelIcons.tsx';

interface Props {
  open: boolean;
  onClose: () => void;
  theme: FestiveTheme;
  colorScheme: ColorScheme;
  strings: UiStrings;
}

interface Obstacle {
  x: number;
  w: number;
  h: number;
  kind: 'cactus' | 'dimsum';
}

const HIGH_KEY = 'canton-dex.dinoHigh';
const W = 320;
const H = 130;
const GROUND_Y = 108;
const DINO_X = 28;
const DINO_W = 20;
const DINO_H = 22;
const GRAVITY = 0.62;
const JUMP_V = -9.6;
const CHEERS = ['好嘢！', '勁呀！', '犀利！', '世一！'];

function readHigh(): number {
  try {
    return Number.parseInt(localStorage.getItem(HIGH_KEY) || '0', 10) || 0;
  } catch {
    return 0;
  }
}

function saveHigh(score: number): void {
  try {
    localStorage.setItem(HIGH_KEY, String(score));
  } catch {
    // ignore storage errors
  }
}

export function PixelDinoGame({ open, onClose, theme, colorScheme, strings }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [score, setScore] = useState(0);
  const [high, setHigh] = useState<number>(() => readHigh());
  const [gameOver, setGameOver] = useState(false);
  const [cheer, setCheer] = useState<string | null>(null);

  const stateRef = useRef({
    running: true,
    over: false,
    dinoY: GROUND_Y - DINO_H,
    vy: 0,
    speed: 3.1,
    dist: 0,
    nextSpawn: 68,
    tick: 0,
    lastMilestone: 0,
    cheerTimer: 0,
    obstacles: [] as Obstacle[],
  });

  const palette = theme.palettes[colorScheme];
  const isChristmas = theme.id === 'christmas';

  const jump = () => {
    const s = stateRef.current;
    if (s.over) {
      s.running = true;
      s.over = false;
      s.dinoY = GROUND_Y - DINO_H;
      s.vy = 0;
      s.speed = 3.1;
      s.dist = 0;
      s.nextSpawn = 68;
      s.tick = 0;
      s.lastMilestone = 0;
      s.cheerTimer = 0;
      s.obstacles = [];
      setScore(0);
      setGameOver(false);
      setCheer(null);
      return;
    }
    if (s.dinoY >= GROUND_Y - DINO_H - 1) {
      s.vy = JUMP_V;
    }
  };

  useEffect(() => {
    if (!open) return;
    const s = stateRef.current;
    s.running = true;
    s.over = false;
    s.dinoY = GROUND_Y - DINO_H;
    s.vy = 0;
    s.speed = 3.1;
    s.dist = 0;
    s.nextSpawn = 68;
    s.tick = 0;
    s.lastMilestone = 0;
    s.cheerTimer = 0;
    s.obstacles = [];
    setScore(0);
    setGameOver(false);
    setCheer(null);

    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Escape') {
        onClose();
        return;
      }
      if (e.code === 'Space' || e.code === 'ArrowUp') {
        e.preventDefault();
        jump();
      }
    };
    window.addEventListener('keydown', onKey);

    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    let raf = 0;

    const drawDino = (y: number, legFrame: number) => {
      if (!ctx) return;
      const x = DINO_X;
      ctx.fillStyle = palette.text;
      // Head
      ctx.fillRect(x + 8, y, 11, 7);
      ctx.fillRect(x + 9, y + 7, 6, 2);
      // Eye
      ctx.fillStyle = palette.bg;
      ctx.fillRect(x + 12, y + 2, 2, 2);
      // Body & tail
      ctx.fillStyle = palette.text;
      ctx.fillRect(x + 4, y + 7, 9, 10);
      ctx.fillRect(x + 12, y + 10, 4, 2);
      ctx.fillRect(x, y + 9, 4, 5);
      ctx.fillRect(x - 2, y + 7, 3, 4);
      // Legs
      if (legFrame === 0) {
        ctx.fillRect(x + 5, y + 17, 3, 5);
        ctx.fillRect(x + 10, y + 17, 3, 3);
      } else {
        ctx.fillRect(x + 5, y + 17, 3, 3);
        ctx.fillRect(x + 10, y + 17, 3, 5);
      }
      // Christmas Santa hat
      if (isChristmas) {
        ctx.fillStyle = '#e63946';
        ctx.fillRect(x + 8, y - 4, 8, 4);
        ctx.fillRect(x + 6, y - 6, 4, 2);
        ctx.fillStyle = '#f7f3e8';
        ctx.fillRect(x + 7, y - 1, 10, 2);
        ctx.fillRect(x + 4, y - 5, 2, 2);
      }
    };

    const drawObstacle = (o: Obstacle) => {
      if (!ctx) return;
      const top = GROUND_Y - o.h;
      if (o.kind === 'cactus') {
        ctx.fillStyle = palette.accent;
        ctx.fillRect(o.x + 4, top, o.w - 8, o.h);
        ctx.fillRect(o.x, top + 6, 4, 3);
        ctx.fillRect(o.x, top + 3, 2, 6);
        ctx.fillRect(o.x + o.w - 4, top + 9, 4, 3);
        ctx.fillRect(o.x + o.w - 2, top + 5, 2, 7);
      } else {
        // Pixel dim sum steamer basket
        ctx.fillStyle = palette.accent2;
        ctx.fillRect(o.x, top + 5, o.w, o.h - 5);
        ctx.fillStyle = palette.borderStrong;
        ctx.fillRect(o.x, top + 10, o.w, 2);
        // Cute steamed buns peeking on top
        ctx.fillStyle = palette.text;
        ctx.fillRect(o.x + 2, top + 1, 5, 4);
        ctx.fillRect(o.x + 9, top + 1, 5, 4);
      }
    };

    const loop = () => {
      if (!ctx) return;
      s.tick++;

      if (!s.over) {
        s.vy += GRAVITY;
        s.dinoY = Math.min(GROUND_Y - DINO_H, s.dinoY + s.vy);
        s.speed = Math.min(6.4, 3.1 + s.dist * 0.00045);
        s.dist += s.speed;

        const pts = Math.floor(s.dist / 10);
        if (s.tick % 4 === 0) setScore(pts);
        if (pts > 0 && pts % 100 === 0 && pts !== s.lastMilestone) {
          s.lastMilestone = pts;
          s.cheerTimer = 70;
          setCheer(CHEERS[Math.floor((pts / 100 - 1) % CHEERS.length)]!);
        }
        if (s.cheerTimer > 0) {
          s.cheerTimer--;
          if (s.cheerTimer === 0) setCheer(null);
        }

        s.nextSpawn--;
        if (s.nextSpawn <= 0) {
          const isDimsum = Math.random() < 0.42;
          s.obstacles.push(
            isDimsum
              ? { x: W + 6, w: 16, h: 16, kind: 'dimsum' }
              : { x: W + 6, w: 14, h: 18 + Math.round(Math.random() * 6), kind: 'cactus' },
          );
          s.nextSpawn = Math.max(40, Math.round(58 + Math.random() * 46 - s.speed * 3));
        }

        for (const o of s.obstacles) o.x -= s.speed;
        s.obstacles = s.obstacles.filter((o) => o.x + o.w > -10);

        // Forgiving hitbox
        const dx0 = DINO_X + 4;
        const dx1 = DINO_X + DINO_W - 4;
        const dy0 = s.dinoY + 3;
        const dy1 = s.dinoY + DINO_H - 2;
        for (const o of s.obstacles) {
          const ox0 = o.x + 2;
          const ox1 = o.x + o.w - 2;
          const oy0 = GROUND_Y - o.h + 2;
          if (dx1 > ox0 && dx0 < ox1 && dy1 > oy0 && dy0 < GROUND_Y) {
            s.over = true;
            setGameOver(true);
            setScore(pts);
            setHigh((prev) => {
              const best = Math.max(prev, pts);
              if (best > prev) saveHigh(best);
              return best;
            });
            break;
          }
        }
      }

      // Draw frame
      ctx.fillStyle = palette.bg;
      ctx.fillRect(0, 0, W, H);

      // Subtle horizon clouds/dots
      ctx.fillStyle = palette.border;
      for (let i = 0; i < 6; i++) {
        const cx = ((i * 74 - s.dist * 0.25) % (W + 40) + (W + 40)) % (W + 40) - 20;
        ctx.fillRect(Math.round(cx), 26 + (i % 3) * 14, 14, 3);
      }

      // Ground line & pebbles
      ctx.fillStyle = palette.borderStrong;
      ctx.fillRect(0, GROUND_Y, W, 2);
      ctx.fillStyle = palette.textMuted;
      for (let i = 0; i < 12; i++) {
        const gx = ((i * 32 - s.dist) % W + W) % W;
        ctx.fillRect(Math.round(gx), GROUND_Y + 6 + (i % 2) * 3, (i % 3) + 2, 2);
      }

      for (const o of s.obstacles) drawObstacle(o);
      drawDino(Math.round(s.dinoY), Math.floor(s.tick / 7) % 2);

      raf = requestAnimationFrame(loop);
    };

    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('keydown', onKey);
    };
  }, [open, palette, isChristmas, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={strings.dinoTitle}
      onClick={onClose}
    >
      <div className="modal-panel dino-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span className="modal-title" style={{ fontFamily: 'var(--font-px)', fontSize: 13 }}>
            {strings.dinoTitle}
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontFamily: 'var(--font-px)', fontSize: 11, color: 'var(--text-muted)' }}>
              HI {String(high).padStart(4, '0')} · {String(score).padStart(4, '0')}
            </span>
            <button
              type="button"
              className="px-btn px-btn-icon"
              aria-label={strings.close}
              onClick={onClose}
            >
              <IconClose size={14} />
            </button>
          </div>
        </div>

        <div className="dino-stage" onPointerDown={jump} role="button" tabIndex={0} aria-label={strings.dinoHint}>
          <canvas ref={canvasRef} width={W} height={H} className="dino-canvas" />
          {cheer && !gameOver && <span className="dino-cheer">{cheer}</span>}
          {gameOver && (
            <div className="dino-gameover">
              <span style={{ fontFamily: 'var(--font-px)', fontSize: 13, color: 'var(--accent-2)' }}>
                GAME OVER
              </span>
              <button
                type="button"
                className="px-btn px-btn-primary"
                onClick={(e) => {
                  e.stopPropagation();
                  jump();
                }}
              >
                {strings.dinoRestart}
              </button>
            </div>
          )}
        </div>

        <div style={{ fontSize: 12, color: 'var(--text-muted)', textAlign: 'center' }}>
          {strings.dinoHint}
        </div>
      </div>
    </div>
  );
}
