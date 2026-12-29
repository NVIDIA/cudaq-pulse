import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const COLS = 4;
const ROWS = 2;
const N_NV = COLS * ROWS;

const MOCK_PARAMS = Array.from({ length: 8 }, (_, i) => ({
  index: i,
  t2DD: +(1.5 + i * 0.3).toFixed(1),
  mwFreq: +(2.85 + i * 0.015).toFixed(3),
  opticalContrast: +(25 + ((i * 7) % 18)).toFixed(1),
  gateError: +(0.3 + ((i * 0.15) % 0.8)).toFixed(2),
  coupledNVs: 1 + (i % 3),
}));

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

const SUB_PAD = 28;
const CHIP_PAD = { l: 70, r: 70 } as const;
const ROW_GAP = 60;
const NV_R = 11;

const DiamondProcessorChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedNV, setSelectedNV] = useState<number | null>(null);

  const couplingRef = useRef<{
    from: number;
    to: number;
    t0: number;
  } | null>(null);
  const lastCouplingRef = useRef(0);
  const detectorFlashRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastDetectorRef = useRef(0);

  const nvPos = useCallback(
    (i: number) => {
      const r = Math.floor(i / COLS);
      const c = i % COLS;
      const sx =
        (dimensions.width - CHIP_PAD.l - CHIP_PAD.r) / Math.max(COLS - 1, 1);
      return {
        x: CHIP_PAD.l + c * sx,
        y: dimensions.height / 2 + (r - 0.5) * ROW_GAP,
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

    const chipX = SUB_PAD;
    const chipY = SUB_PAD;
    const chipW = w - 2 * SUB_PAD;
    const chipH = h - 2 * SUB_PAD;

    /* diamond chip body */
    traceRoundRect(ctx, chipX, chipY, chipW, chipH, 6);
    ctx.fillStyle = "#111827";
    ctx.fill();
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    /* crystal lattice overlay */
    ctx.save();
    ctx.beginPath();
    ctx.rect(chipX + 1, chipY + 1, chipW - 2, chipH - 2);
    ctx.clip();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.05)";
    ctx.lineWidth = 0.5;
    const step = 18;
    for (let lx = chipX - chipH; lx < chipX + chipW + chipH; lx += step) {
      ctx.beginPath();
      ctx.moveTo(lx, chipY);
      ctx.lineTo(lx + chipH, chipY + chipH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(lx + chipH, chipY);
      ctx.lineTo(lx, chipY + chipH);
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = "rgba(148, 163, 184, 0.22)";
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText("Diamond", w - SUB_PAD - 8, h - SUB_PAD - 6);

    /* green laser illumination (ambient glow oscillation) */
    const laserAlpha = 0.03 + 0.02 * Math.sin(now / 1200);
    ctx.fillStyle = `rgba(118, 185, 0, ${laserAlpha})`;
    traceRoundRect(ctx, chipX + 8, chipY + 8, chipW - 16, chipH - 16, 3);
    ctx.fill();

    /* optical collection paths (faint lines from NVs toward edges) */
    ctx.strokeStyle = "rgba(118, 185, 0, 0.08)";
    ctx.lineWidth = 0.5;
    for (let i = 0; i < N_NV; i++) {
      const pos = nvPos(i);
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y);
      ctx.lineTo(chipX + 6, pos.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y);
      ctx.lineTo(chipX + chipW - 6, pos.y);
      ctx.stroke();
    }

    /* lens symbols at chip edges */
    ctx.strokeStyle = "rgba(59, 130, 246, 0.35)";
    ctx.lineWidth = 1;
    for (let r = 0; r < ROWS; r++) {
      const yy = nvPos(r * COLS).y;
      const lr = 7;
      /* left lens pair */
      ctx.beginPath();
      ctx.arc(chipX + 10, yy, lr, -Math.PI / 3, Math.PI / 3);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(chipX + 16, yy, lr, Math.PI * 2 / 3, Math.PI * 4 / 3);
      ctx.stroke();
      /* right lens pair */
      ctx.beginPath();
      ctx.arc(chipX + chipW - 16, yy, lr, -Math.PI / 3, Math.PI / 3);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(chipX + chipW - 10, yy, lr, Math.PI * 2 / 3, Math.PI * 4 / 3);
      ctx.stroke();
    }

    /* photon detectors at edges */
    const detW = 10;
    const detH = 18;
    const detectors: { x: number; y: number }[] = [];
    for (let r = 0; r < ROWS; r++) {
      const yy = nvPos(r * COLS).y;
      detectors.push(
        { x: chipX - detW - 4, y: yy - detH / 2 },
        { x: chipX + chipW + 4, y: yy - detH / 2 },
      );
    }

    /* schedule detector flash */
    if (detectorFlashRef.current) {
      const dt = now - detectorFlashRef.current.t0;
      if (dt > 400) detectorFlashRef.current = null;
    }
    if (!detectorFlashRef.current && now - lastDetectorRef.current > 1500) {
      detectorFlashRef.current = {
        idx: Math.floor(Math.random() * detectors.length),
        t0: now,
      };
      lastDetectorRef.current = now;
    }

    for (let di = 0; di < detectors.length; di++) {
      const d = detectors[di];
      let flash = 0;
      if (detectorFlashRef.current?.idx === di) {
        const dt = now - detectorFlashRef.current.t0;
        if (dt < 400) flash = Math.sin((dt / 400) * Math.PI);
      }
      ctx.fillStyle = `rgba(59, 130, 246, ${0.4 + flash * 0.6})`;
      if (flash > 0) {
        ctx.shadowColor = "#3b82f6";
        ctx.shadowBlur = 10 * flash;
      }
      ctx.fillRect(d.x, d.y, detW, detH);
      ctx.shadowBlur = 0;

      ctx.fillStyle = "rgba(59, 130, 246, 0.45)";
      ctx.font = "6px monospace";
      ctx.textAlign = "center";
      ctx.fillText("PD", d.x + detW / 2, d.y - 2);
    }

    /* microwave stripline (horizontal dashed line) */
    const stripY = h / 2;
    const stripX1 = chipX + 14;
    const stripX2 = chipX + chipW - 14;

    ctx.strokeStyle = "rgba(249, 115, 22, 0.3)";
    ctx.lineWidth = 3;
    ctx.setLineDash([8, 5]);
    ctx.beginPath();
    ctx.moveTo(stripX1, stripY);
    ctx.lineTo(stripX2, stripY);
    ctx.stroke();
    ctx.setLineDash([]);

    /* MW traveling pulse glow */
    const mwProgress = (now % 2000) / 2000;
    const pulseX = stripX1 + mwProgress * (stripX2 - stripX1);
    const pulseHalf = 35;
    const grad = ctx.createLinearGradient(
      pulseX - pulseHalf, stripY, pulseX + pulseHalf, stripY,
    );
    grad.addColorStop(0, "rgba(249, 115, 22, 0)");
    grad.addColorStop(0.5, "rgba(249, 115, 22, 0.75)");
    grad.addColorStop(1, "rgba(249, 115, 22, 0)");
    ctx.strokeStyle = grad;
    ctx.lineWidth = 5;
    ctx.shadowColor = "#f97316";
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.moveTo(Math.max(stripX1, pulseX - pulseHalf), stripY);
    ctx.lineTo(Math.min(stripX2, pulseX + pulseHalf), stripY);
    ctx.stroke();
    ctx.shadowBlur = 0;

    ctx.fillStyle = "rgba(249, 115, 22, 0.45)";
    ctx.font = "7px monospace";
    ctx.textAlign = "left";
    ctx.fillText("MW stripline", stripX1, stripY - 8);

    /* cross-resonance coupling animation */
    if (couplingRef.current) {
      const dt = now - couplingRef.current.t0;
      if (dt < 600) {
        const t = Math.sin((dt / 600) * Math.PI);
        const from = nvPos(couplingRef.current.from);
        const to = nvPos(couplingRef.current.to);
        ctx.strokeStyle = `rgba(118, 185, 0, ${0.8 * t})`;
        ctx.lineWidth = 2;
        ctx.shadowColor = "#76b900";
        ctx.shadowBlur = 8 * t;
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
        ctx.stroke();
        ctx.shadowBlur = 0;
      } else {
        couplingRef.current = null;
      }
    }

    if (!couplingRef.current && now - lastCouplingRef.current > 2500) {
      const from = Math.floor(Math.random() * N_NV);
      const fRow = Math.floor(from / COLS);
      const fCol = from % COLS;
      const adj: number[] = [];
      if (fCol > 0) adj.push(from - 1);
      if (fCol < COLS - 1) adj.push(from + 1);
      if (fRow === 0) adj.push(from + COLS);
      else adj.push(from - COLS);
      couplingRef.current = {
        from,
        to: adj[Math.floor(Math.random() * adj.length)],
        t0: now,
      };
      lastCouplingRef.current = now;
    }

    /* NV centers */
    const nvGlow = Math.sin(now / 800) * 0.3 + 0.7;
    for (let i = 0; i < N_NV; i++) {
      const pos = nvPos(i);
      const isSel = selectedNV === i;

      ctx.shadowColor = "#76b900";
      ctx.shadowBlur = 6 * nvGlow;
      ctx.fillStyle = "#76b900";
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, NV_R, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, NV_R + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.fillStyle = "#000000";
      ctx.font = "bold 8px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("NV", pos.x, pos.y);
      ctx.textBaseline = "alphabetic";

      const row = Math.floor(i / COLS);
      ctx.fillStyle = "#9ca3af";
      ctx.font = "8px monospace";
      ctx.fillText(
        `NV${i + 1}`,
        pos.x,
        row === 0 ? pos.y + NV_R + 10 : pos.y - NV_R - 4,
      );
    }
  }, [dimensions, prepareCanvas, selectedNV, nvPos]);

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
      for (let i = 0; i < N_NV; i++) {
        const pos = nvPos(i);
        if (Math.hypot(mx - pos.x, my - pos.y) < NV_R + 8) {
          setSelectedNV(i);
          return;
        }
      }
      setSelectedNV(null);
    },
    [nvPos],
  );

  const sel = selectedNV !== null ? MOCK_PARAMS[selectedNV] : null;

  return (
    <Panel title="Diamond NV-Center Processor" synthetic actions={<LearnButton topic="nv_center" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Diamond processor chip layout"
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
              Diamond Module
            </div>
            <div className="text-[var(--muted)]">4×2 engineered NV array</div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="NV count" value="8" />
            <Row label="Encoding" value="Room-temp spin" />
            <Row label="MW addressing" value="Freq. multiplexed" />
          </div>

          {sel && (
            <div className="rounded-md border border-green-500/60 p-2 bg-green-500/10">
              <div className="font-semibold text-green-400 mb-2">
                NV {sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="T₂ (DD)" value={`${sel.t2DD} ms`} />
                <Row label="MW freq" value={`${sel.mwFreq} GHz`} />
                <Row label="Contrast" value={`${sel.opticalContrast}%`} />
                <Row label="Gate err" value={`${sel.gateError}%`} />
                <Row label="Coupled" value={`${sel.coupledNVs} NVs`} />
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

export default memo(DiamondProcessorChipView);
