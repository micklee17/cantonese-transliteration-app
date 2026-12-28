import { useEffect, useRef } from 'react';
import type { ColorScheme, FestiveTheme } from './festiveThemes.ts';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  alt: boolean;
  phase: number;
}

interface Props {
  theme: FestiveTheme;
  colorScheme: ColorScheme;
  enabled: boolean;
}

export function PixelCanvasBackdrop({ theme, colorScheme, enabled }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !enabled || !theme.supportsFx) return;

    const prefersReduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const palette = theme.palettes[colorScheme];
    const baseAlpha = colorScheme === 'light' ? 0.16 : 0.24;

    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    const onResize = () => {
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    };
    window.addEventListener('resize', onResize);

    const count = theme.particleKind === 'snow' ? 36 : 20;
    const particles: Particle[] = Array.from({ length: count }, (_, idx) => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.45,
      vy:
        theme.particleKind === 'lantern' || theme.particleKind === 'moon'
          ? -(0.2 + Math.random() * 0.35)
          : 0.3 + Math.random() * 0.65,
      size: idx % 4 === 0 ? 6 : 4,
      alt: idx % 5 === 0,
      phase: Math.random() * Math.PI * 2,
    }));

    let raf = 0;
    let tick = 0;
    const step = () => {
      tick++;
      ctx.clearRect(0, 0, width, height);
      ctx.globalAlpha = baseAlpha;

      if (theme.particleKind === 'moon') {
        ctx.fillStyle = palette.particle;
        ctx.globalAlpha = colorScheme === 'light' ? 0.1 : 0.14;
        ctx.fillRect(width - 76, 84, 36, 36);
        ctx.fillRect(width - 80, 90, 44, 24);
        ctx.globalAlpha = baseAlpha;
      }

      for (const p of particles) {
        p.x += p.vx + Math.sin(tick * 0.02 + p.phase) * 0.2;
        p.y += p.vy;

        if (p.vy > 0 && p.y > height + 16) {
          p.y = -12;
          p.x = Math.random() * width;
        } else if (p.vy < 0 && p.y < -16) {
          p.y = height + 12;
          p.x = Math.random() * width;
        }
        if (p.x < -16) p.x = width + 12;
        if (p.x > width + 16) p.x = -12;

        const px = Math.round(p.x / 2) * 2;
        const py = Math.round(p.y / 2) * 2;
        ctx.fillStyle = p.alt ? palette.particleAlt : palette.particle;

        if (theme.particleKind === 'snow') {
          ctx.fillRect(px, py, p.size, p.size);
          if (p.size >= 6) {
            ctx.fillRect(px + 2, py - 2, 2, p.size + 4);
            ctx.fillRect(px - 2, py + 2, p.size + 4, 2);
          }
        } else if (theme.particleKind === 'lantern') {
          ctx.fillRect(px, py, 8, 10);
          ctx.fillStyle = palette.particleAlt;
          ctx.fillRect(px + 2, py + 10, 4, 3);
        } else if (theme.particleKind === 'firework') {
          ctx.fillRect(px, py, p.size, p.size);
          if (Math.sin(tick * 0.08 + p.phase) > 0.6) {
            ctx.fillRect(px - 6, py, 2, 2);
            ctx.fillRect(px + 8, py, 2, 2);
            ctx.fillRect(px, py - 6, 2, 2);
            ctx.fillRect(px, py + 8, 2, 2);
          }
        } else if (theme.particleKind === 'bat') {
          const wing = Math.sin(tick * 0.14 + p.phase) > 0 ? -2 : 2;
          ctx.fillRect(px, py, 4, 4);
          ctx.fillRect(px - 6, py + wing, 6, 2);
          ctx.fillRect(px + 4, py + wing, 6, 2);
        } else if (theme.particleKind === 'matrix') {
          ctx.fillRect(px, py, 2, 8);
          ctx.fillRect(px, py + 10, 2, 2);
        } else {
          ctx.fillRect(px, py, 6, 8);
        }
      }

      raf = requestAnimationFrame(step);
    };

    raf = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', onResize);
    };
  }, [theme, colorScheme, enabled]);

  if (!enabled || !theme.supportsFx) return null;

  return (
    <canvas
      ref={canvasRef}
      className="pixel-backdrop-canvas"
      aria-hidden="true"
    />
  );
}
