import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const NV_COUNT = 6;
const NV_R = 10;
const SUB_PAD = 24;
const CHIP_PAD = { l: 60, r: 60 } as const;

const MOCK_PARAMS = Array.from({ length: NV_COUNT }, (_, i) => ({
  index: i,
  t1: +(1.2 + i * 0.45).toFixed(2),
  t2Hahn: +(0.3 + i * 0.12).toFixed(2),
  zplFreq: +(470.4 + i * 0.02).toFixed(2),
  readoutContrast: +(28 + ((i * 5) % 15)).toFixed(1),
  gateFidelity: +(99.0 + ((i * 3) % 8) / 10).toFixed(2),
  coupledNuclei: 2 + (i % 3),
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

const NVCenterChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedNV, setSelectedNV] = useState<number | null>(null);

  const laserRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastLaserRef = useRef(0);
  const echoRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastEchoRef = useRef(0);

  const nvPos = useCallback(
    (i: number) => {
      const cols = 3;
      const rows = 2;
      const col = i % cols;
      const row = Math.floor(i / cols);
      const w = dimensions.width;
      const h = dimensions.height;
      const sx = (w - CHIP_PAD.l - CHIP_PAD.r) / Math.max(cols - 1, 1);
      const rowGap = 90;
      return {
        x: CHIP_PAD.l + col * sx,
        y: h / 2 + (row - 0.5) * rowGap,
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

    /* diamond substrate */
    traceRoundRect(ctx, SUB_PAD, SUB_PAD, w - 2 * SUB_PAD, h - 2 * SUB_PAD, 6);
    ctx.fillStyle = "rgba(180, 210, 230, 0.04)";
    ctx.fill();
    ctx.strokeStyle = "rgba(148, 200, 230, 0.18)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    /* crystal lattice grid */
    ctx.strokeStyle = "rgba(148, 200, 230, 0.06)";
    ctx.lineWidth = 0.5;
    const gridStep = 22;
    for (let gx = SUB_PAD + gridStep; gx < w - SUB_PAD; gx += gridStep) {
      ctx.beginPath();
      ctx.moveTo(gx, SUB_PAD);
      ctx.lineTo(gx, h - SUB_PAD);
      ctx.stroke();
    }
    for (let gy = SUB_PAD + gridStep; gy < h - SUB_PAD; gy += gridStep) {
      ctx.beginPath();
      ctx.moveTo(SUB_PAD, gy);
      ctx.lineTo(w - SUB_PAD, gy);
      ctx.stroke();
    }

    /* diamond lattice diagonal bonds */
    ctx.strokeStyle = "rgba(148, 200, 230, 0.035)";
    for (let gx = SUB_PAD; gx < w - SUB_PAD; gx += gridStep) {
      for (let gy = SUB_PAD; gy < h - SUB_PAD; gy += gridStep) {
        ctx.beginPath();
        ctx.moveTo(gx, gy);
        ctx.lineTo(gx + gridStep / 2, gy + gridStep / 2);
        ctx.stroke();
      }
    }

    ctx.fillStyle = "rgba(148, 200, 230, 0.18)";
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText("Diamond", w - SUB_PAD - 8, h - SUB_PAD - 6);

    /* confocal scan overlay */
    const scanX = SUB_PAD + ((now / 40) % (w - 2 * SUB_PAD));
    ctx.strokeStyle = "rgba(34, 197, 94, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(scanX, SUB_PAD);
    ctx.lineTo(scanX, h - SUB_PAD);
    ctx.stroke();

    /* ODMR spectral indicators near each NV */
    for (let i = 0; i < NV_COUNT; i++) {
      const pos = nvPos(i);
      const odmrX = pos.x + 20;
      const odmrY = pos.y - 22;
      ctx.strokeStyle = "rgba(239, 68, 68, 0.25)";
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (let s = 0; s < 20; s++) {
        const t = s / 19;
        const freq = t * 2;
        const dip = Math.exp(-0.5 * ((freq - 1.0) / 0.15) ** 2) * 8;
        const sx = odmrX + s * 1.5;
        const sy = odmrY + dip;
        if (s === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    /* laser beam animation */
    const isLasing = laserRef.current !== null;
    if (isLasing) {
      const li = laserRef.current!.idx;
      const dt = now - laserRef.current!.t0;
      if (dt < 600) {
        const pos = nvPos(li);
        const t = Math.sin((dt / 600) * Math.PI);
        const beamAlpha = 0.15 + 0.6 * t;
        const beamGlow = 8 * t;

        ctx.save();
        ctx.strokeStyle = `rgba(34, 197, 94, ${beamAlpha.toFixed(2)})`;
        ctx.lineWidth = 2;
        ctx.shadowColor = "#22c55e";
        ctx.shadowBlur = beamGlow;
        ctx.beginPath();
        ctx.moveTo(pos.x - 18, SUB_PAD + 4);
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();

        /* beam spot glow */
        const grad = ctx.createRadialGradient(pos.x, pos.y, 0, pos.x, pos.y, 18 * t);
        grad.addColorStop(0, `rgba(34, 197, 94, ${(0.4 * t).toFixed(2)})`);
        grad.addColorStop(1, "rgba(34, 197, 94, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(pos.x - 20, pos.y - 20, 40, 40);
        ctx.restore();
      }
    }

    /* PL emission cones */
    const plPulse = Math.sin(now / 600) * 0.3 + 0.7;
    for (let i = 0; i < NV_COUNT; i++) {
      const pos = nvPos(i);
      const coneH = 28;
      const coneW = 14;
      ctx.fillStyle = `rgba(239, 68, 68, ${(0.06 * plPulse).toFixed(3)})`;
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y);
      ctx.lineTo(pos.x - coneW, pos.y + coneH);
      ctx.lineTo(pos.x + coneW, pos.y + coneH);
      ctx.closePath();
      ctx.fill();
    }

    /* spin echo rings */
    if (echoRef.current) {
      const ei = echoRef.current.idx;
      const dt = now - echoRef.current.t0;
      if (dt < 1200) {
        const pos = nvPos(ei);
        const progress = dt / 1200;
        for (let ring = 0; ring < 3; ring++) {
          const rp = progress - ring * 0.15;
          if (rp < 0 || rp > 1) continue;
          const rr = NV_R + rp * 30;
          const alpha = (1 - rp) * 0.3;
          ctx.strokeStyle = `rgba(118, 185, 0, ${alpha.toFixed(2)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, rr, 0, Math.PI * 2);
          ctx.stroke();
        }
      } else {
        echoRef.current = null;
      }
    }

    /* nuclear spin registers (13C) */
    for (let i = 0; i < NV_COUNT; i++) {
      const pos = nvPos(i);
      const nCount = MOCK_PARAMS[i].coupledNuclei;
      const satR = 3;
      const orbitR = 22;
      for (let n = 0; n < nCount; n++) {
        const angle = (n / nCount) * Math.PI * 2 + now / 4000 + i;
        const nx = pos.x + Math.cos(angle) * orbitR;
        const ny = pos.y + Math.sin(angle) * orbitR;
        ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
        ctx.beginPath();
        ctx.arc(nx, ny, satR, 0, Math.PI * 2);
        ctx.fill();
      }

      /* faint orbit ring */
      ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
      ctx.lineWidth = 0.5;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, orbitR, 0, Math.PI * 2);
      ctx.stroke();
    }

    /* NV center dots */
    const nvGlow = Math.sin(now / 800) * 0.3 + 0.7;
    for (let i = 0; i < NV_COUNT; i++) {
      const pos = nvPos(i);
      const isSel = selectedNV === i;

      ctx.shadowColor = "#76b900";
      ctx.shadowBlur = 6 * nvGlow;
      ctx.fillStyle = "#76b900";
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, NV_R, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      /* inner bright core */
      ctx.fillStyle = `rgba(34, 197, 94, ${(0.5 + 0.3 * nvGlow).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 4, 0, Math.PI * 2);
      ctx.fill();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, NV_R + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.fillStyle = "#9ca3af";
      ctx.font = "8px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`NV${i + 1}`, pos.x, pos.y + NV_R + 34);
    }

    /* footer label */
    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    ctx.font = "8px monospace";
    ctx.textAlign = "right";
    ctx.fillText("NV Center · 6 defects", w - 20, h - 14);

    /* animation scheduling — laser addressing */
    if (now - lastLaserRef.current > 2500) {
      laserRef.current = {
        idx: Math.floor(Math.random() * NV_COUNT),
        t0: now,
      };
      lastLaserRef.current = now;
    }
    if (laserRef.current && now - laserRef.current.t0 > 600) {
      laserRef.current = null;
    }

    /* spin echo scheduling */
    if (!echoRef.current && now - lastEchoRef.current > 3500) {
      echoRef.current = {
        idx: Math.floor(Math.random() * NV_COUNT),
        t0: now,
      };
      lastEchoRef.current = now;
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
      for (let i = 0; i < NV_COUNT; i++) {
        const pos = nvPos(i);
        if (Math.hypot(mx - pos.x, my - pos.y) < NV_R + 12) {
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
    <Panel title="Diamond NV Center Array" synthetic actions={<LearnButton topic="nv_center" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="NV center chip layout"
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
              Diamond NV Sample
            </div>
            <div className="text-[var(--muted)]">
              6 NV centers with coupled ¹³C nuclei
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="NV centers" value="6" />
            <Row label="Nuclei/NV" value="2–4" />
            <Row label="ODMR contrast" value="~30%" />
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Legend
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#76b900", "NV center"],
                  ["#22c55e", "532 nm laser"],
                  ["#ef4444", "PL emission"],
                  ["#94a3b8", "¹³C nucleus"],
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
            <div className="rounded-md border border-green-500/60 p-2 bg-green-500/10">
              <div className="font-semibold text-green-400 mb-2">
                NV {sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="T₁" value={`${sel.t1} ms`} />
                <Row label="T₂ (Hahn)" value={`${sel.t2Hahn} ms`} />
                <Row label="ZPL" value={`${sel.zplFreq} THz`} />
                <Row label="Contrast" value={`${sel.readoutContrast}%`} />
                <Row label="Fidelity" value={`${sel.gateFidelity}%`} />
                <Row label="¹³C nuclei" value={`${sel.coupledNuclei}`} />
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

export default memo(NVCenterChipView);
