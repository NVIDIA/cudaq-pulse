import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const COLS = 3;
const ROWS = 3;
const N_ELECTRONS = COLS * ROWS;

const MOCK_PARAMS = Array.from({ length: 9 }, (_, i) => ({
  index: i,
  t1: +(5 + i * 1.2).toFixed(1),
  t2: +(0.1 + i * 0.04).toFixed(2),
  rydbergFreq: +(120 + i * 0.8).toFixed(1),
  motionalFreq: +(4.5 + ((i * 0.3) % 2)).toFixed(2),
  readoutFidelity: +(97 + ((i * 1.5) % 3)).toFixed(1),
  gateError: +(0.4 + ((i * 0.12) % 0.6)).toFixed(2),
  coupledElectrons: 1 + (i % 3),
}));

const SUB_PAD = 28;
const CHIP_PAD = { l: 60, r: 80, t: 60, b: 60 } as const;
const ELEC_R = 6;

function traceRoundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

const ElectronHeliumChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedElectron, setSelectedElectron] = useState<number | null>(null);

  const jitterRef = useRef(
    Array.from({ length: N_ELECTRONS }, () => ({
      dx: 0,
      dy: 0,
      vx: (Math.random() - 0.5) * 0.4,
      vy: (Math.random() - 0.5) * 0.4,
    })),
  );

  const rydbergRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastRydbergRef = useRef(0);
  const shuttleRef = useRef<{
    from: number;
    to: number;
    t0: number;
  } | null>(null);
  const lastShuttleRef = useRef(0);
  const voltageBaseRef = useRef(
    Array.from({ length: N_ELECTRONS }, (_, i) => 0.3 + ((i * 7 + 3) % 5) / 10),
  );

  const electrodePos = useCallback(
    (i: number) => {
      const r = Math.floor(i / COLS);
      const c = i % COLS;
      const gridW = dimensions.width - CHIP_PAD.l - CHIP_PAD.r;
      const gridH = dimensions.height - CHIP_PAD.t - CHIP_PAD.b;
      const sx = gridW / Math.max(COLS - 1, 1);
      const sy = gridH / Math.max(ROWS - 1, 1);
      return {
        x: CHIP_PAD.l + c * sx,
        y: CHIP_PAD.t + r * sy,
      };
    },
    [dimensions],
  );

  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width: w, height: h } = dimensions;
    const now = performance.now();

    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, w, h);

    // substrate
    traceRoundRect(ctx, SUB_PAD, SUB_PAD, w - 2 * SUB_PAD, h - 2 * SUB_PAD, 6);
    ctx.fillStyle = getCssVar("--panel", "#0c1420");
    ctx.fill();
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // helium bath area
    const bathL = SUB_PAD + 14;
    const bathR = w - SUB_PAD - 14 - 50;
    const bathT = SUB_PAD + 14;
    const bathB = h - SUB_PAD - 14;
    const bathW = bathR - bathL;
    const bathH = bathB - bathT;
    const surfaceY = bathT + bathH * 0.32;

    // bath body (below surface)
    ctx.fillStyle = "rgba(30, 64, 175, 0.18)";
    ctx.fillRect(bathL, surfaceY, bathW, bathB - surfaceY);

    // depth gradient
    const depthGrad = ctx.createLinearGradient(0, surfaceY, 0, bathB);
    depthGrad.addColorStop(0, "rgba(59, 130, 246, 0.12)");
    depthGrad.addColorStop(1, "rgba(30, 64, 175, 0.06)");
    ctx.fillStyle = depthGrad;
    ctx.fillRect(bathL, surfaceY, bathW, bathB - surfaceY);

    // helium surface ripples
    ctx.strokeStyle = "rgba(59, 130, 246, 0.5)";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let x = 0; x <= bathW; x += 2) {
      const px = bathL + x;
      const wave =
        Math.sin((x / bathW) * 6 * Math.PI + now * 0.002) * 2.5 +
        Math.sin((x / bathW) * 10 * Math.PI - now * 0.0015) * 1.2;
      const py = surfaceY + wave;
      if (x === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // secondary surface shimmer
    ctx.strokeStyle = "rgba(96, 165, 250, 0.2)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    for (let x = 0; x <= bathW; x += 2) {
      const px = bathL + x;
      const wave =
        Math.sin((x / bathW) * 8 * Math.PI + now * 0.003) * 1.5 +
        Math.sin((x / bathW) * 4 * Math.PI - now * 0.001) * 2;
      const py = surfaceY + wave + 4;
      if (x === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // bath border
    ctx.strokeStyle = "rgba(59, 130, 246, 0.3)";
    ctx.lineWidth = 1;
    ctx.strokeRect(bathL, bathT, bathW, bathH);

    ctx.fillStyle = "rgba(148, 163, 184, 0.2)";
    ctx.font = "8px monospace";
    ctx.textAlign = "left";
    ctx.fillText("Superfluid ⁴He", bathL + 4, bathB - 4);

    // micro-electrode array (submerged below surface)
    const elecW = 28;
    const elecH = 18;
    for (let i = 0; i < N_ELECTRONS; i++) {
      const pos = electrodePos(i);
      const elecY = pos.y + 20;

      ctx.fillStyle = "rgba(107, 114, 128, 0.35)";
      ctx.fillRect(pos.x - elecW / 2, elecY - elecH / 2, elecW, elecH);
      ctx.strokeStyle = "rgba(156, 163, 175, 0.3)";
      ctx.lineWidth = 0.6;
      ctx.strokeRect(pos.x - elecW / 2, elecY - elecH / 2, elecW, elecH);

      // voltage indicator bars
      const vBase = voltageBaseRef.current[i];
      const vJitter = vBase + Math.sin(now / 300 + i * 1.7) * 0.08;
      const barH = 14 * vJitter;
      const barX = pos.x + elecW / 2 + 3;
      const barY = elecY - barH / 2;
      ctx.fillStyle = "rgba(59, 130, 246, 0.3)";
      ctx.fillRect(barX, barY, 2.5, barH);

      // electrode label
      ctx.fillStyle = "rgba(148, 163, 184, 0.4)";
      ctx.font = "7px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`E${i + 1}`, pos.x, elecY + elecH / 2 + 9);
    }

    // fan-out wiring from electrodes to bond pads
    ctx.strokeStyle = "rgba(100, 116, 139, 0.1)";
    ctx.lineWidth = 0.5;
    for (let i = 0; i < N_ELECTRONS; i++) {
      const pos = electrodePos(i);
      const elecY = pos.y + 20;
      const col = i % COLS;
      const spread = (col - 1) * 15;
      ctx.beginPath();
      ctx.moveTo(pos.x, elecY + elecH / 2 + 2);
      ctx.lineTo(pos.x + spread, h - SUB_PAD);
      ctx.stroke();
    }

    // bond pad ring
    const bp = 4;
    const bpStep = 22;
    ctx.fillStyle = "rgba(148, 163, 184, 0.15)";
    for (let px = SUB_PAD + 16; px < w - SUB_PAD; px += bpStep) {
      ctx.fillRect(px - bp / 2, SUB_PAD - bp - 3, bp, bp);
      ctx.fillRect(px - bp / 2, h - SUB_PAD + 3, bp, bp);
    }
    for (let py = SUB_PAD + 16; py < h - SUB_PAD; py += bpStep) {
      ctx.fillRect(SUB_PAD - bp - 3, py - bp / 2, bp, bp);
      ctx.fillRect(w - SUB_PAD + 3, py - bp / 2, bp, bp);
    }

    // microwave cavity resonator (right side)
    const cavX = w - SUB_PAD - 40;
    const cavW = 18;
    const cavTop = h * 0.25;
    const cavBot = h * 0.75;
    const cavH = cavBot - cavTop;

    ctx.fillStyle = "rgba(6, 182, 212, 0.12)";
    traceRoundRect(ctx, cavX, cavTop, cavW, cavH, 6);
    ctx.fill();
    ctx.strokeStyle = "rgba(6, 182, 212, 0.4)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // cavity standing-wave pattern
    const cavAlpha = 0.2 + 0.15 * Math.sin(now / 600);
    ctx.strokeStyle = `rgba(6, 182, 212, ${cavAlpha})`;
    ctx.lineWidth = 0.8;
    for (let y = 0; y < cavH - 8; y += 2) {
      const px = cavX + cavW / 2 + Math.sin((y / cavH) * 3 * Math.PI + now * 0.003) * 5;
      if (y === 0) {
        ctx.beginPath();
        ctx.moveTo(px, cavTop + 4 + y);
      } else {
        ctx.lineTo(px, cavTop + 4 + y);
      }
    }
    ctx.stroke();

    ctx.fillStyle = "rgba(6, 182, 212, 0.5)";
    ctx.font = "7px monospace";
    ctx.textAlign = "center";
    ctx.save();
    ctx.translate(cavX + cavW / 2, cavTop + cavH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("MW Cavity", 0, -1);
    ctx.restore();

    // coupling lines from cavity to nearest electrodes
    ctx.strokeStyle = "rgba(6, 182, 212, 0.15)";
    ctx.lineWidth = 0.5;
    ctx.setLineDash([3, 4]);
    for (let r = 0; r < ROWS; r++) {
      const pos = electrodePos(r * COLS + COLS - 1);
      ctx.beginPath();
      ctx.moveTo(pos.x + elecW / 2 + 6, pos.y + 20);
      ctx.lineTo(cavX, cavTop + (r + 0.5) * (cavH / ROWS));
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // update electron jitter
    const jitter = jitterRef.current;
    for (let i = 0; i < N_ELECTRONS; i++) {
      const j = jitter[i];
      j.vx += (Math.random() - 0.5) * 0.15;
      j.vy += (Math.random() - 0.5) * 0.15;
      j.vx *= 0.92;
      j.vy *= 0.92;
      j.dx += j.vx;
      j.dy += j.vy;
      j.dx *= 0.9;
      j.dy *= 0.9;
      const maxD = 3.5;
      j.dx = Math.max(-maxD, Math.min(maxD, j.dx));
      j.dy = Math.max(-maxD, Math.min(maxD, j.dy));
    }

    // electrons floating above helium surface
    const elecGlow = Math.sin(now / 700) * 0.3 + 0.7;
    for (let i = 0; i < N_ELECTRONS; i++) {
      const pos = electrodePos(i);
      const j = jitter[i];
      const ex = pos.x + j.dx;
      const ey = pos.y + j.dy;
      const isSel = selectedElectron === i;

      let rydPulse = 0;
      if (rydbergRef.current?.idx === i) {
        const dt = now - rydbergRef.current.t0;
        if (dt < 1500) rydPulse = Math.sin((dt / 1500) * Math.PI);
      }

      // outer glow
      const glowR = ELEC_R + 6 + rydPulse * 8;
      const grad = ctx.createRadialGradient(ex, ey, ELEC_R * 0.3, ex, ey, glowR);
      grad.addColorStop(0, `rgba(251, 191, 36, ${0.6 * elecGlow})`);
      grad.addColorStop(0.5, `rgba(245, 158, 11, ${0.2 * elecGlow})`);
      grad.addColorStop(1, "rgba(245, 158, 11, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(ex, ey, glowR, 0, Math.PI * 2);
      ctx.fill();

      // Rydberg orbit ring
      if (rydPulse > 0.05) {
        const orbitR = ELEC_R + 4 + rydPulse * 12;
        ctx.strokeStyle = `rgba(251, 191, 36, ${rydPulse * 0.6})`;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(ex, ey, orbitR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // electron body
      ctx.shadowColor = "#fbbf24";
      ctx.shadowBlur = 8 * elecGlow;
      ctx.fillStyle = "#fde68a";
      ctx.beginPath();
      ctx.arc(ex, ey, ELEC_R, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      // bright core
      ctx.fillStyle = "#fffbeb";
      ctx.beginPath();
      ctx.arc(ex, ey, ELEC_R * 0.4, 0, Math.PI * 2);
      ctx.fill();

      // charge symbol
      ctx.fillStyle = "#92400e";
      ctx.font = "bold 7px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("e⁻", ex, ey + 0.5);
      ctx.textBaseline = "alphabetic";

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(ex, ey, ELEC_R + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // electron shuttling animation
    if (shuttleRef.current) {
      const dt = now - shuttleRef.current.t0;
      if (dt < 900) {
        const t = dt / 900;
        const from = electrodePos(shuttleRef.current.from);
        const to = electrodePos(shuttleRef.current.to);
        const sx = from.x + (to.x - from.x) * t;
        const sy = from.y + (to.y - from.y) * t;

        const trailGrad = ctx.createRadialGradient(sx, sy, 1, sx, sy, 10);
        trailGrad.addColorStop(0, "rgba(251, 191, 36, 0.8)");
        trailGrad.addColorStop(1, "rgba(251, 191, 36, 0)");
        ctx.fillStyle = trailGrad;
        ctx.beginPath();
        ctx.arc(sx, sy, 10, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#fde68a";
        ctx.shadowColor = "#fbbf24";
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
      } else {
        shuttleRef.current = null;
      }
    }

    // schedule Rydberg transition (~3s)
    if (now - lastRydbergRef.current > 3000) {
      rydbergRef.current = {
        idx: Math.floor(Math.random() * N_ELECTRONS),
        t0: now,
      };
      lastRydbergRef.current = now;
    }
    if (rydbergRef.current && now - rydbergRef.current.t0 > 1500) {
      rydbergRef.current = null;
    }

    // schedule shuttling
    if (!shuttleRef.current && now - lastShuttleRef.current > 3500) {
      const from = Math.floor(Math.random() * N_ELECTRONS);
      const fRow = Math.floor(from / COLS);
      const fCol = from % COLS;
      const adj: number[] = [];
      if (fCol > 0) adj.push(from - 1);
      if (fCol < COLS - 1) adj.push(from + 1);
      if (fRow > 0) adj.push(from - COLS);
      if (fRow < ROWS - 1) adj.push(from + COLS);
      shuttleRef.current = {
        from,
        to: adj[Math.floor(Math.random() * adj.length)],
        t0: now,
      };
      lastShuttleRef.current = now;
    }
  }, [dimensions, prepareCanvas, selectedElectron, electrodePos]);

  useEffect(() => {
    draw();
  }, [draw]);
  useAnimationLoop(draw, 20);

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const el = canvasRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (let i = 0; i < N_ELECTRONS; i++) {
        const pos = electrodePos(i);
        if (Math.hypot(mx - pos.x, my - pos.y) < ELEC_R + 10) {
          setSelectedElectron(i);
          return;
        }
      }
      setSelectedElectron(null);
    },
    [electrodePos],
  );

  const sel = selectedElectron !== null ? MOCK_PARAMS[selectedElectron] : null;

  return (
    <Panel title="Electrons on Helium" synthetic actions={<LearnButton topic="spin_qubit" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Electron-on-helium chip layout"
            className="w-full rounded border border-[var(--border)] cursor-crosshair"
            style={{ height: "380px" }}
          />
        </div>

        <div className="w-full lg:w-48 space-y-3 text-xs">
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-1">
              Device
            </div>
            <div className="font-semibold text-[var(--text)]">
              Electrode Chip
            </div>
            <div className="text-[var(--muted)]">
              Micro-electrode array on superfluid He
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="Electrons" value={`${N_ELECTRONS}`} />
            <Row label="Trap sites" value={`${N_ELECTRONS}`} />
            <Row label="Bath temp" value="1.5 K" />
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Legend
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#fbbf24", "Trapped electron"],
                  ["#6b7280", "Micro-electrode"],
                  ["#06b6d4", "MW Cavity"],
                  ["#3b82f6", "⁴He bath surface"],
                ] as const
              ).map(([color, label]) => (
                <div key={label} className="flex items-center gap-2">
                  <span
                    className="w-3 h-3 rounded-full"
                    style={{ backgroundColor: color }}
                  />
                  <span className="text-[var(--muted)]">{label}</span>
                </div>
              ))}
            </div>
          </div>

          {sel && (
            <div className="rounded-md border border-yellow-500/60 p-2 bg-yellow-500/10">
              <div className="font-semibold text-yellow-400 mb-2">
                Electron {sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="T₁" value={`${sel.t1} ms`} />
                <Row label="T₂" value={`${sel.t2} ms`} />
                <Row label="Rydberg freq" value={`${sel.rydbergFreq} GHz`} />
                <Row label="Motional freq" value={`${sel.motionalFreq} GHz`} />
                <Row label="Readout" value={`${sel.readoutFidelity}%`} />
                <Row label="Gate error" value={`${sel.gateError}%`} />
                <Row label="Coupled e⁻" value={`${sel.coupledElectrons}`} />
              </div>
            </div>
          )}
        </div>
      </div>
    </Panel>
  );
};

const Row = ({ label, value }: { label: string; value: string }) => (
  <div className="flex justify-between">
    <span className="text-[var(--muted)]">{label}</span>
    <span className="font-mono">{value}</span>
  </div>
);

export default memo(ElectronHeliumChipView);
