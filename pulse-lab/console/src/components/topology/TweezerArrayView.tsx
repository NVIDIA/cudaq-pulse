import { useState, useEffect, useCallback, useRef, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const GRID = 6;
const TOTAL = GRID * GRID;
const FRAME_MS = 60;

function mulberry32(seed: number) {
  let s = seed;
  return () => {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sitePos(idx: number, cellSize: number, ox: number, oy: number) {
  return {
    x: ox + (idx % GRID) * cellSize + cellSize / 2,
    y: oy + Math.floor(idx / GRID) * cellSize + cellSize / 2,
  };
}

function siteNeighbors(idx: number): number[] {
  const r = Math.floor(idx / GRID),
    c = idx % GRID,
    n: number[] = [];
  if (c > 0) n.push(idx - 1);
  if (c < GRID - 1) n.push(idx + 1);
  if (r > 0) n.push(idx - GRID);
  if (r < GRID - 1) n.push(idx + GRID);
  return n;
}

const LASER_COLORS = ["#00bfff", "#ff6b9d", "#ffd700", "#7c4dff"];

function createAnimState() {
  const rng = mulberry32(42);
  const occupied = Array.from({ length: TOTAL }, () => rng() < 0.85);
  const fade = new Float32Array(TOTAL);
  for (let i = 0; i < TOTAL; i++) fade[i] = occupied[i] ? 1 : 0;
  return {
    occupied,
    fade,
    jx: new Float32Array(TOTAL),
    jy: new Float32Array(TOTAL),
    moveFrom: -1,
    moveTo: -1,
    moveT: 0,
    ryA: -1,
    ryB: -1,
    ryRadius: 0,
    ryAlpha: 0,
    ryPhase: 0,
    ryTimer: 0,
    laserTargets: [] as number[],
    laserAlpha: 0,
    laserColor: "#00bfff",
    rearrangements: 0,
    frame: 0,
    rng,
  };
}

/**
 * Animated overhead view of a 6×6 neutral-atom optical tweezer array.
 * Renders trapping beams, atom thermal motion, loading/loss cycles,
 * rearrangement shuttling, and Rydberg blockade gate visualizations.
 */
const TweezerArrayView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [stats, setStats] = useState({ filled: 0, rearrangements: 0 });
  const a = useRef(createAnimState());

  const tick = useCallback(() => {
    const s = a.current;
    const rng = s.rng;
    s.frame++;

    for (let i = 0; i < TOTAL; i++) {
      if (!s.occupied[i] || i === s.moveFrom) continue;
      s.jx[i] += (rng() - 0.5) * 1.5;
      s.jy[i] += (rng() - 0.5) * 1.5;
      s.jx[i] = Math.max(-2, Math.min(2, s.jx[i]));
      s.jy[i] = Math.max(-2, Math.min(2, s.jy[i]));
    }

    // Loading: ~every 5s (83 frames at 60ms)
    if (s.frame % 83 === 0) {
      const empties: number[] = [];
      for (let i = 0; i < TOTAL; i++) {
        if (!s.occupied[i] && s.fade[i] === 0 && i !== s.moveTo) empties.push(i);
      }
      if (empties.length > 0) {
        const idx = empties[Math.floor(rng() * empties.length)];
        s.occupied[idx] = true;
        s.fade[idx] = 0.01;
      }
    }

    // Loss: ~every 8s (133 frames)
    if (s.frame % 133 === 20) {
      const filled: number[] = [];
      for (let i = 0; i < TOTAL; i++) {
        if (s.occupied[i] && s.fade[i] >= 1 && i !== s.moveFrom) filled.push(i);
      }
      if (filled.length > 2) {
        const idx = filled[Math.floor(rng() * filled.length)];
        s.fade[idx] = -0.01;
      }
    }

    // Fade: positive < 1 → fading in; negative → fading out (alpha = 1 + fade)
    for (let i = 0; i < TOTAL; i++) {
      if (s.fade[i] > 0 && s.fade[i] < 1) {
        s.fade[i] = Math.min(1, s.fade[i] + 0.125);
      } else if (s.fade[i] < 0) {
        s.fade[i] -= 0.125;
        if (s.fade[i] <= -1) {
          s.occupied[i] = false;
          s.fade[i] = 0;
          s.jx[i] = s.jy[i] = 0;
        }
      }
    }

    // Rearrangement: ~every 4s (67 frames)
    if (s.frame % 67 === 40 && s.moveFrom === -1) {
      for (let i = 0; i < TOTAL; i++) {
        if (s.occupied[i] || s.fade[i] !== 0) continue;
        const nb = siteNeighbors(i).filter((n) => s.occupied[n] && s.fade[n] >= 1);
        if (nb.length > 0) {
          s.moveFrom = nb[Math.floor(rng() * nb.length)];
          s.moveTo = i;
          s.moveT = 0;
          break;
        }
      }
    }

    if (s.moveFrom >= 0) {
      s.moveT += 1 / 20;
      if (s.moveT >= 1) {
        s.occupied[s.moveFrom] = false;
        s.fade[s.moveFrom] = 0;
        s.occupied[s.moveTo] = true;
        s.fade[s.moveTo] = 1;
        s.jx[s.moveFrom] = s.jy[s.moveFrom] = 0;
        s.jx[s.moveTo] = s.jy[s.moveTo] = 0;
        s.moveFrom = s.moveTo = -1;
        s.moveT = 0;
        s.rearrangements++;
      }
    }

    // Rydberg gate: ~every 3s (50 frames)
    if (s.frame % 50 === 25 && s.ryPhase === 0) {
      const pairs: [number, number][] = [];
      for (let i = 0; i < TOTAL; i++) {
        if (!s.occupied[i] || s.fade[i] < 1 || i === s.moveFrom) continue;
        const row = Math.floor(i / GRID),
          col = i % GRID;
        if (col < GRID - 1 && s.occupied[i + 1] && s.fade[i + 1] >= 1)
          pairs.push([i, i + 1]);
        if (row < GRID - 1 && s.occupied[i + GRID] && s.fade[i + GRID] >= 1)
          pairs.push([i, i + GRID]);
      }
      if (pairs.length > 0) {
        const [p1, p2] = pairs[Math.floor(rng() * pairs.length)];
        s.ryA = p1;
        s.ryB = p2;
        s.ryPhase = 1;
        s.ryTimer = 0;
        s.ryRadius = 0;
        s.ryAlpha = 0;
        s.laserTargets = [p1, p2];
        s.laserAlpha = 0.7;
        s.laserColor = LASER_COLORS[Math.floor(rng() * LASER_COLORS.length)];
      }
    }

    if (s.ryPhase === 1) {
      s.ryTimer++;
      s.ryRadius = Math.min(1, s.ryRadius + 0.1);
      s.ryAlpha = Math.min(0.35, s.ryAlpha + 0.035);
      if (s.ryTimer >= 10) {
        s.ryPhase = 2;
        s.ryTimer = 0;
      }
    } else if (s.ryPhase === 2) {
      s.ryTimer++;
      if (s.ryTimer >= 16) {
        s.ryPhase = 3;
        s.ryTimer = 0;
      }
    } else if (s.ryPhase === 3) {
      s.ryTimer++;
      s.ryAlpha = Math.max(0, s.ryAlpha - 0.035);
      s.laserAlpha = Math.max(0, s.laserAlpha - 0.07);
      if (s.ryTimer >= 10) {
        s.ryPhase = 0;
        s.ryA = s.ryB = -1;
        s.laserTargets = [];
        s.laserAlpha = 0;
      }
    }

    if (s.frame % 8 === 0) {
      let filled = 0;
      for (let i = 0; i < TOTAL; i++) if (s.occupied[i]) filled++;
      setStats({ filled, rearrangements: s.rearrangements });
    }
  }, []);

  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const s = a.current;
    const w = dimensions.width;
    const h = dimensions.height;

    const pad = 30;
    const cellSize = Math.min((w - 2 * pad) / GRID, (h - 2 * pad) / GRID);
    const ox = (w - cellSize * GRID) / 2;
    const oy = (h - cellSize * GRID) / 2;
    const atomR = Math.max(4, cellSize * 0.18);
    const blockadeR = cellSize * 0.7;

    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#1a1d24";
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= GRID; i++) {
      ctx.beginPath();
      ctx.moveTo(ox + i * cellSize, oy);
      ctx.lineTo(ox + i * cellSize, oy + GRID * cellSize);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ox, oy + i * cellSize);
      ctx.lineTo(ox + GRID * cellSize, oy + i * cellSize);
      ctx.stroke();
    }

    for (let i = 0; i < TOTAL; i++) {
      const { x, y } = sitePos(i, cellSize, ox, oy);
      const alpha = s.fade[i] < 0 ? Math.max(0, 1 + s.fade[i]) : s.fade[i];
      const isMoving = i === s.moveFrom;

      if (s.occupied[i] && alpha > 0 && !isMoving) {
        ctx.strokeStyle = `rgba(255, 60, 60, ${0.15 * alpha})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, oy - 10);
        ctx.lineTo(x, oy + GRID * cellSize + 10);
        ctx.stroke();
      }

      if (s.occupied[i] && alpha > 0 && !isMoving) {
        const ax = x + s.jx[i];
        const ay = y + s.jy[i];

        const grd = ctx.createRadialGradient(ax, ay, 0, ax, ay, atomR * 2.5);
        grd.addColorStop(0, `rgba(100, 255, 100, ${0.3 * alpha})`);
        grd.addColorStop(1, "rgba(100, 255, 100, 0)");
        ctx.fillStyle = grd;
        ctx.beginPath();
        ctx.arc(ax, ay, atomR * 2.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `rgba(76, 255, 76, ${alpha})`;
        ctx.beginPath();
        ctx.arc(ax, ay, atomR, 0, Math.PI * 2);
        ctx.fill();
      } else if (!s.occupied[i] && alpha === 0) {
        ctx.strokeStyle = "rgba(100, 100, 100, 0.25)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(x, y, atomR, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    if (s.moveFrom >= 0) {
      const from = sitePos(s.moveFrom, cellSize, ox, oy);
      const to = sitePos(s.moveTo, cellSize, ox, oy);
      const t = s.moveT;
      const ease = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      const mx = from.x + (to.x - from.x) * ease;
      const my = from.y + (to.y - from.y) * ease;

      ctx.strokeStyle = "rgba(76, 255, 76, 0.15)";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(mx, my);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.shadowColor = "#4cff4c";
      ctx.shadowBlur = 12;
      ctx.fillStyle = "#4cff4c";
      ctx.beginPath();
      ctx.arc(mx, my, atomR, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    if (s.ryPhase > 0 && s.ryA >= 0) {
      const c1 = sitePos(s.ryA, cellSize, ox, oy);
      const c2 = sitePos(s.ryB, cellSize, ox, oy);
      const midX = (c1.x + c2.x) / 2;
      const midY = (c1.y + c2.y) / 2;
      const r = s.ryRadius * blockadeR;

      ctx.fillStyle = `rgba(60, 100, 255, ${s.ryAlpha * 0.3})`;
      ctx.strokeStyle = `rgba(100, 150, 255, ${s.ryAlpha})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(midX, midY, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      for (const idx of [s.ryA, s.ryB]) {
        const p = sitePos(idx, cellSize, ox, oy);
        ctx.strokeStyle = `rgba(100, 150, 255, ${Math.min(1, s.ryAlpha * 2.5)})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(p.x + s.jx[idx], p.y + s.jy[idx], atomR + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    if (s.laserAlpha > 0 && s.laserTargets.length > 0) {
      ctx.globalAlpha = s.laserAlpha;
      ctx.strokeStyle = s.laserColor;
      ctx.lineWidth = 1.5;
      for (const idx of s.laserTargets) {
        const p = sitePos(idx, cellSize, ox, oy);
        ctx.beginPath();
        ctx.moveTo(p.x, 0);
        ctx.lineTo(p.x + s.jx[idx], p.y + s.jy[idx]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
  }, [dimensions, prepareCanvas]);

  useEffect(() => {
    draw();
  }, [draw]);
  useAnimationLoop(() => {
    tick();
    draw();
  }, 1000 / FRAME_MS);

  const pct = TOTAL > 0 ? ((stats.filled / TOTAL) * 100).toFixed(0) : "0";

  return (
    <Panel title="Neutral Atom Tweezer Array" synthetic actions={<LearnButton topic="neutral_atom" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            className="w-full rounded-lg border border-[var(--border)] h-[260px] sm:h-[320px] lg:h-[380px]"
          />
        </div>

        <div className="w-full lg:w-48 space-y-3 text-xs">
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-1">Array</div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Size</span>
              <span className="font-mono">6×6 tweezer array</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Occupancy</span>
              <span className="font-mono text-[var(--accent)]">
                {stats.filled}/{TOTAL} ({pct}%)
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Rearrangements</span>
              <span className="font-mono">{stats.rearrangements}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Atom species</span>
              <span className="font-mono">⁸⁷Rb</span>
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Legend</div>
            <div className="space-y-1.5">
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full bg-green-400 shrink-0" />
                <span className="text-[var(--muted)]">Trapped atom</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full border border-gray-500 shrink-0" />
                <span className="text-[var(--muted)]">Empty site</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-3 h-0.5 bg-red-500/40 shrink-0" />
                <span className="text-[var(--muted)]">Tweezer beam</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full border-2 border-blue-400/60 bg-blue-500/20 shrink-0" />
                <span className="text-[var(--muted)]">Rydberg blockade</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-3 h-0.5 bg-cyan-400 shrink-0" />
                <span className="text-[var(--muted)]">Laser addressing</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(TweezerArrayView);
