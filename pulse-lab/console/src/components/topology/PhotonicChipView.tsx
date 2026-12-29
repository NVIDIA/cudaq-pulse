import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

/* ─── circuit topology ─── */

const MODES = 6;
const SRC_XF = 0.04;
const DET_XF = 0.82;
const BS_HW = 0.03;
const DEFLECT = 0.48;

const BS_COLS: { xf: number; pairs: [number, number][] }[] = [
  { xf: 0.13, pairs: [[0, 1], [2, 3], [4, 5]] },
  { xf: 0.24, pairs: [[1, 2], [3, 4]] },
  { xf: 0.35, pairs: [[0, 1], [2, 3], [4, 5]] },
  { xf: 0.46, pairs: [[1, 2], [3, 4]] },
  { xf: 0.57, pairs: [[0, 1], [2, 3], [4, 5]] },
  { xf: 0.68, pairs: [[1, 2], [3, 4]] },
];

const BS_TOTAL = BS_COLS.reduce((s, c) => s + c.pairs.length, 0);

// One phase shifter per beam splitter, on the upper waveguide, placed between columns
const PHASE_SHIFTERS: { xf: number; wg: number }[] = [];
for (let i = 0; i < BS_COLS.length; i++) {
  const nx = i < BS_COLS.length - 1 ? BS_COLS[i + 1].xf : BS_COLS[i].xf + 0.10;
  const mid = (BS_COLS[i].xf + nx) / 2;
  for (const [upper] of BS_COLS[i].pairs) PHASE_SHIFTERS.push({ xf: mid, wg: upper });
}

/* ─── geometry helpers ─── */

function baseY(wg: number, h: number) {
  const margin = h * 0.12;
  return margin + wg * ((h - 2 * margin) / (MODES - 1));
}

function wgY(wg: number, xf: number, h: number) {
  const by = baseY(wg, h);
  for (const col of BS_COLS) {
    if (xf > col.xf - BS_HW && xf < col.xf + BS_HW) {
      const pair = col.pairs.find(([a, b]) => a === wg || b === wg);
      if (pair) {
        const partner = pair[0] === wg ? pair[1] : pair[0];
        const t = (xf - (col.xf - BS_HW)) / (2 * BS_HW);
        return by + (baseY(partner, h) - by) * Math.sin(t * Math.PI) * DEFLECT;
      }
    }
  }
  return by;
}

/* ─── simulation state ─── */

interface Photon {
  id: number;
  wg: number;
  x: number;
  psGlow: number;
}

interface Coinc {
  d1: number;
  d2: number;
  remaining: number;
}

interface Sim {
  photons: Photon[];
  clicks: number[];
  flash: number[];
  lastClick: number[];
  coincs: Coinc[];
  recentCoincs: { d1: number; d2: number }[];
  emitted: number;
  detected: number;
  nextId: number;
  emitAccum: number;
}

const DT = 40;
const SPEED = 0.006;
const EMIT_MS = 800;
const FLASH_MS = 200;
const COINC_WINDOW = 100;
const COINC_FADE = 500;
const WG_STEPS = 250;

function freshSim(): Sim {
  return {
    photons: [], clicks: Array(MODES).fill(0), flash: Array(MODES).fill(0),
    lastClick: Array(MODES).fill(0), coincs: [], recentCoincs: [],
    emitted: 0, detected: 0, nextId: 0, emitAccum: 0,
  };
}

/* ─── component ─── */

/**
 * Animated view of a 6-mode linear-optical photonic circuit
 * with beam splitters in a Reck decomposition mesh, phase shifters,
 * single-photon sources, and number-resolving detectors.
 */
const PhotonicChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const sim = useRef<Sim>(freshSim());
  const frame = useRef(0);

  const [stats, setStats] = useState({
    emitted: 0,
    detected: 0,
    clicks: Array(MODES).fill(0) as number[],
    recentCoincs: [] as { d1: number; d2: number }[],
  });

  /* ── simulation tick ── */

  const tick = useCallback(() => {
    const s = sim.current;
    const now = performance.now();

    // Emit a photon from a random source
    s.emitAccum += DT;
    if (s.emitAccum >= EMIT_MS) {
      s.emitAccum -= EMIT_MS;
      const wg = Math.floor(Math.random() * MODES);
      s.photons.push({ id: s.nextId++, wg, x: SRC_XF, psGlow: 0 });
      s.emitted++;
    }

    // Advance photons, apply BS routing and PS color shifts
    const arrivals: number[] = [];
    s.photons = s.photons.filter((p) => {
      const prev = p.x;
      p.x += SPEED;
      if (p.psGlow > 0) p.psGlow = Math.max(0, p.psGlow - DT);

      for (const col of BS_COLS) {
        if (prev < col.xf && p.x >= col.xf) {
          const pair = col.pairs.find(([a, b]) => a === p.wg || b === p.wg);
          if (pair && Math.random() < 0.5) {
            p.wg = pair[0] === p.wg ? pair[1] : pair[0];
          }
        }
      }

      for (const ps of PHASE_SHIFTERS) {
        if (prev < ps.xf && p.x >= ps.xf && p.wg === ps.wg) {
          p.psGlow = 120;
        }
      }

      if (p.x >= DET_XF) {
        arrivals.push(p.wg);
        return false;
      }
      return true;
    });

    // Register detector clicks and check coincidences
    for (const wg of arrivals) {
      s.clicks[wg]++;
      s.flash[wg] = FLASH_MS;
      s.detected++;

      for (let d = 0; d < MODES; d++) {
        if (d !== wg && now - s.lastClick[d] < COINC_WINDOW) {
          const [lo, hi] = wg < d ? [wg, d] : [d, wg];
          s.coincs.push({ d1: lo, d2: hi, remaining: COINC_FADE });
          s.recentCoincs = [{ d1: lo, d2: hi }, ...s.recentCoincs].slice(0, 8);
        }
      }
      s.lastClick[wg] = now;
    }

    // Decay detector flashes and coincidence lines
    for (let i = 0; i < MODES; i++) s.flash[i] = Math.max(0, s.flash[i] - DT);
    s.coincs = s.coincs.filter((c) => {
      c.remaining -= DT;
      return c.remaining > 0;
    });

    // Push stats to React state at ~5 Hz for the side panel
    frame.current++;
    if (frame.current % 5 === 0) {
      setStats({
        emitted: s.emitted,
        detected: s.detected,
        clicks: [...s.clicks],
        recentCoincs: [...s.recentCoincs],
      });
    }
  }, []);

  /* ── canvas rendering ── */

  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width: w, height: h } = dimensions;
    const s = sim.current;
    const now = performance.now();

    // Background
    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, w, h);

    // Chip outline
    const chipL = SRC_XF * w - 16;
    const chipR = DET_XF * w + 22;
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(chipL, 6, chipR - chipL, h - 12, 8);
    ctx.stroke();

    // Substrate grid dots
    ctx.fillStyle = "#111827";
    for (let gx = chipL + 20; gx < chipR - 10; gx += 24) {
      for (let gy = 20; gy < h - 10; gy += 24) {
        ctx.fillRect(gx, gy, 1, 1);
      }
    }

    // Waveguides (polyline through BS curves)
    ctx.strokeStyle = "#1e3a5f";
    ctx.lineWidth = 2;
    for (let wg = 0; wg < MODES; wg++) {
      ctx.beginPath();
      for (let i = 0; i <= WG_STEPS; i++) {
        const xf = SRC_XF + (DET_XF - SRC_XF) * (i / WG_STEPS);
        const px = xf * w;
        const py = wgY(wg, xf, h);
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Phase shifters (pulsing orange glow)
    const pulse = (Math.sin(now * 0.003) + 1) / 2;
    for (const ps of PHASE_SHIFTERS) {
      const px = ps.xf * w;
      const py = wgY(ps.wg, ps.xf, h);
      ctx.fillStyle = `rgba(249, 115, 22, ${0.35 + pulse * 0.45})`;
      ctx.shadowColor = "#f97316";
      ctx.shadowBlur = 4 + pulse * 8;
      ctx.fillRect(px - 7, py - 3, 14, 6);
      ctx.shadowBlur = 0;
    }

    // Beam splitter X markers
    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 1.5;
    for (const col of BS_COLS) {
      for (const [a, b] of col.pairs) {
        const cx = col.xf * w;
        const midY = (wgY(a, col.xf, h) + wgY(b, col.xf, h)) / 2;
        const sz = 4;
        ctx.beginPath();
        ctx.moveTo(cx - sz, midY - sz);
        ctx.lineTo(cx + sz, midY + sz);
        ctx.moveTo(cx - sz, midY + sz);
        ctx.lineTo(cx + sz, midY - sz);
        ctx.stroke();
      }
    }

    // Source ports (single-photon emitters)
    for (let i = 0; i < MODES; i++) {
      const x = SRC_XF * w;
      const y = baseY(i, h);
      ctx.fillStyle = "#22d3ee";
      ctx.shadowColor = "#22d3ee";
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px monospace";
      ctx.textAlign = "right";
      ctx.fillText(`S${i + 1}`, x - 9, y + 4);
    }

    // Detector ports (number-resolving detectors)
    for (let i = 0; i < MODES; i++) {
      const x = DET_XF * w;
      const y = baseY(i, h);
      const fl = s.flash[i] / FLASH_MS;
      ctx.fillStyle = `rgba(255,255,255,${fl > 0 ? 0.5 + fl * 0.5 : 0.25})`;
      if (fl > 0) {
        ctx.shadowColor = "#fff";
        ctx.shadowBlur = 14 * fl;
      }
      ctx.fillRect(x - 5, y - 5, 10, 10);
      ctx.shadowBlur = 0;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`D${i + 1}`, x + 10, y + 4);
    }

    // Photon packets (bright dots with glow)
    for (const p of s.photons) {
      const px = p.x * w;
      const py = wgY(p.wg, p.x, h);
      const yellow = p.psGlow > 0;
      ctx.fillStyle = yellow ? "#facc15" : "#fff";
      ctx.shadowColor = yellow ? "#facc15" : "#e0f2fe";
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    // Coincidence lines between detectors
    if (s.coincs.length > 0) {
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 2;
      for (const c of s.coincs) {
        ctx.strokeStyle = `rgba(168,85,247,${c.remaining / COINC_FADE})`;
        const x = DET_XF * w + 8;
        ctx.beginPath();
        ctx.moveTo(x, baseY(c.d1, h));
        ctx.lineTo(x, baseY(c.d2, h));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
  }, [dimensions, prepareCanvas]);

  /* ── animation loop ── */

  useEffect(() => {
    tick();
    draw();
  }, [tick, draw]);
  useAnimationLoop(() => {
    tick();
    draw();
  }, 1000 / DT);

  /* ── JSX ── */

  return (
    <Panel title="Integrated Photonic Circuit" synthetic actions={<LearnButton topic="photonic_qubit" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        {/* Canvas */}
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            className="w-full rounded-lg border border-[var(--border)] h-[260px] sm:h-[320px] lg:h-[380px]"
          />
        </div>

        {/* Side panel */}
        <div className="w-full lg:w-48 space-y-3 text-xs">
          {/* Circuit info */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-1">Circuit</div>
            <div className="text-[var(--text)]">6-mode linear optical</div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Beam splitters</span>
              <span className="font-mono">{BS_TOTAL}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Phase shifters</span>
              <span className="font-mono">{PHASE_SHIFTERS.length}</span>
            </div>
          </div>

          {/* Photon counters */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-1">Photons</div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Emitted</span>
              <span className="font-mono text-cyan-400">{stats.emitted}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Detected</span>
              <span className="font-mono text-[var(--accent)]">{stats.detected}</span>
            </div>
          </div>

          {/* Per-detector click counts */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Detector Clicks</div>
            <div className="space-y-1">
              {stats.clicks.map((c, i) => (
                <div key={i} className="flex justify-between">
                  <span className="text-[var(--muted)]">D{i + 1}</span>
                  <span className="font-mono">{c}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Recent coincidences */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Recent Coincidences
            </div>
            {stats.recentCoincs.length === 0 ? (
              <div className="text-[var(--muted)] italic">None yet</div>
            ) : (
              <div className="space-y-1">
                {stats.recentCoincs.map((c, i) => (
                  <div key={i} className="text-purple-400 font-mono">
                    D{c.d1 + 1} &mdash; D{c.d2 + 1}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(PhotonicChipView);
