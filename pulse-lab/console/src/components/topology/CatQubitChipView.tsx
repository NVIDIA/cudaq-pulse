import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const CAVITY_COLS = 4;
const CAVITY_ROWS = 2;
const N_CAVITIES = CAVITY_COLS * CAVITY_ROWS;
const ROW_GAP = 110;
const CAV_W = 26;
const CAV_H = 62;
const ANCILLA_OFFSET = 34;
const ANCILLA_ARM = 7;
const PAD = { l: 60, r: 50 } as const;

const MOCK_PARAMS = Array.from({ length: N_CAVITIES }, (_, i) => ({
  index: i,
  frequency: +(6.02 + i * 0.147).toFixed(3),
  nbar: 4 + (i % 5),
  kappa: +(4.8 + ((i * 3.1) % 8)).toFixed(1),
  chi: +(1.05 + ((i * 0.37) % 1.5)).toFixed(2),
  tPhaseFlip: +(0.8 + i * 0.35).toFixed(1),
  tBitFlip: +(0.12 + i * 0.11).toFixed(2),
  ancillaT1: +(55 + ((i * 13) % 65)).toFixed(0),
  quality: (i === 3 || i === 6 ? "degraded" : "high") as "high" | "degraded",
}));

function cavityStroke(quality: "high" | "degraded"): string {
  return quality === "high" ? "#00d4aa" : "#f59e0b";
}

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

const CatQubitChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedCavity, setSelectedCavity] = useState<number | null>(null);

  const pumpRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastPumpRef = useRef(0);
  const flashRef = useRef(new Map<number, number>());
  const cooldownRef = useRef(
    Array.from({ length: N_CAVITIES }, () => 1500 + Math.random() * 3000),
  );

  const cavPos = useCallback(
    (i: number) => {
      const col = i % CAVITY_COLS;
      const row = Math.floor(i / CAVITY_COLS);
      const sx =
        (dimensions.width - PAD.l - PAD.r) / Math.max(CAVITY_COLS - 1, 1);
      return {
        x: PAD.l + col * sx,
        y: dimensions.height / 2 + (row - 0.5) * ROW_GAP,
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

    traceRoundRect(ctx, 12, 8, w - 24, h - 16, 6);
    ctx.fillStyle = getCssVar("--panel", "#0f1318");
    ctx.fill();
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.strokeStyle = "rgba(30, 41, 59, 0.15)";
    ctx.lineWidth = 0.5;
    for (let gx = 30; gx < w; gx += 44) {
      ctx.beginPath();
      ctx.moveTo(gx, 8);
      ctx.lineTo(gx, h - 8);
      ctx.stroke();
    }
    for (let gy = 20; gy < h; gy += 44) {
      ctx.beginPath();
      ctx.moveTo(12, gy);
      ctx.lineTo(w - 12, gy);
      ctx.stroke();
    }

    const feedY = h - 38;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(PAD.l - 20, feedY);
    ctx.lineTo(w - PAD.r + 15, feedY);
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.3)";
    ctx.font = "7px monospace";
    ctx.textAlign = "center";
    ctx.fillText("FEEDLINE", w / 2, feedY + 11);

    for (let i = 0; i < N_CAVITIES; i++) {
      const pos = cavPos(i);
      const p = MOCK_PARAMS[i];
      const col = cavityStroke(p.quality);
      const ancX = pos.x + ANCILLA_OFFSET;
      const ancY = pos.y;

      const roSegs = 10;
      const roAmp = 4;
      const roStart = ancY + ANCILLA_ARM + 4;
      const roLen = feedY - roStart;

      const ft = flashRef.current.get(i);
      let rCol = "rgba(100, 116, 139, 0.22)";
      if (ft !== undefined) {
        const dt = now - ft;
        if (dt < 400) {
          rCol = `rgba(168, 85, 247, ${(0.75 * (1 - dt / 400)).toFixed(2)})`;
        } else {
          flashRef.current.delete(i);
        }
      }

      ctx.strokeStyle = rCol;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ancX, roStart);
      for (let s = 1; s <= roSegs; s++) {
        const frac = s / roSegs;
        ctx.lineTo(
          ancX + Math.sin(frac * Math.PI * 5) * roAmp,
          roStart + frac * roLen,
        );
      }
      ctx.stroke();

      const isPump = pumpRef.current?.idx === i;
      let pAlpha = 0.3;
      let pGlow = 0;
      if (isPump) {
        const dt = now - pumpRef.current!.t0;
        if (dt < 600) {
          const t = Math.sin((dt / 600) * Math.PI);
          pAlpha = 0.3 + 0.7 * t;
          pGlow = 10 * t;
        }
      }

      ctx.save();
      ctx.strokeStyle = `rgba(239, 68, 68, ${pAlpha.toFixed(2)})`;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.lineDashOffset = -(now / 28) % 18;
      if (pGlow > 0) {
        ctx.shadowColor = "#ef4444";
        ctx.shadowBlur = pGlow;
      }
      ctx.beginPath();
      ctx.moveTo(pos.x - CAV_W / 2 - 28, pos.y);
      ctx.lineTo(pos.x - CAV_W / 2 - 1, pos.y);
      ctx.stroke();
      ctx.restore();

      const cSegs = 6;
      const cAmp = 3;
      const cStart = pos.x + CAV_W / 2 + 2;
      const cEnd = ancX - ANCILLA_ARM - 2;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cStart, pos.y);
      for (let s = 1; s <= cSegs; s++) {
        const frac = s / cSegs;
        ctx.lineTo(
          cStart + frac * (cEnd - cStart),
          pos.y + Math.sin(frac * Math.PI * 3) * cAmp,
        );
      }
      ctx.stroke();

      const nGlow = Math.sin(now / 500 + i * 1.3) * 0.4 + 0.6;
      const intensity = (p.nbar / 8) * nGlow;

      ctx.shadowColor = col;
      ctx.shadowBlur = 3 + 10 * intensity;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      traceRoundRect(
        ctx,
        pos.x - CAV_W / 2,
        pos.y - CAV_H / 2,
        CAV_W,
        CAV_H,
        6,
      );
      ctx.fillStyle = "rgba(10, 12, 15, 0.85)";
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;

      const innerW = CAV_W - 6;
      ctx.strokeStyle = `${col}33`;
      ctx.lineWidth = 0.8;
      for (let m = 0; m < 3; m++) {
        const my = pos.y - CAV_H * 0.28 + m * CAV_H * 0.28;
        const dir = m % 2 === 0 ? 1 : -1;
        ctx.beginPath();
        for (let px = 0; px <= 14; px++) {
          const t = px / 14;
          const x = pos.x - innerW / 2 + t * innerW;
          const y = my + Math.sin(t * Math.PI) * 5 * dir;
          if (px === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      const wAngle = ((now / 3000) * Math.PI * 2 + i * 0.8) % (Math.PI * 2);
      const wR = 7;
      for (let b = 0; b < 2; b++) {
        const a = wAngle + b * Math.PI;
        const bx = pos.x + Math.cos(a) * wR;
        const by = pos.y + Math.sin(a) * wR;
        const bAlpha = 0.45 + 0.25 * Math.sin(now / 700 + i + b);
        ctx.fillStyle =
          b === 0
            ? `rgba(0, 212, 170, ${bAlpha.toFixed(2)})`
            : `rgba(0, 160, 220, ${bAlpha.toFixed(2)})`;
        ctx.shadowColor = b === 0 ? "#00d4aa" : "#00a0dc";
        ctx.shadowBlur = 4;
        ctx.beginPath();
        ctx.arc(bx, by, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
      }

      const aFlash = flashRef.current.get(i);
      let aAlpha = 0.75;
      let aGlow = 3;
      if (aFlash !== undefined) {
        const dt = now - aFlash;
        if (dt < 400) {
          aAlpha = 1;
          aGlow = 3 + 14 * (1 - dt / 400);
        }
      }
      ctx.fillStyle = `rgba(168, 85, 247, ${aAlpha.toFixed(2)})`;
      ctx.shadowColor = "#a855f7";
      ctx.shadowBlur = aGlow;
      const th = 3.5;
      ctx.fillRect(ancX - th / 2, ancY - ANCILLA_ARM, th, ANCILLA_ARM * 2);
      ctx.fillRect(ancX - ANCILLA_ARM, ancY - th / 2, ANCILLA_ARM * 2, th);
      ctx.shadowBlur = 0;

      const bfX = pos.x - CAV_W / 2 - 6;
      ctx.fillStyle = "rgba(245, 158, 11, 0.65)";
      ctx.fillRect(bfX, pos.y - 6, 3, 12);
      ctx.fillStyle = "rgba(34, 197, 94, 0.65)";
      ctx.fillRect(bfX, pos.y + 8, 3, 3);

      ctx.fillStyle = "#9ca3af";
      ctx.font = "8px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`C${i + 1}`, pos.x, pos.y - CAV_H / 2 - 5);
      ctx.fillText(`A${i + 1}`, ancX, ancY - ANCILLA_ARM - 5);

      if (selectedCavity === i) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.ellipse(
          pos.x,
          pos.y,
          CAV_W / 2 + 6,
          CAV_H / 2 + 6,
          0,
          0,
          Math.PI * 2,
        );
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    ctx.font = "8px monospace";
    ctx.textAlign = "right";
    ctx.fillText("Cat Qubit Processor \u00b7 8 cavities", w - 20, h - 14);

    if (now - lastPumpRef.current > 2500) {
      pumpRef.current = {
        idx: Math.floor(Math.random() * N_CAVITIES),
        t0: now,
      };
      lastPumpRef.current = now;
    }
    if (pumpRef.current && now - pumpRef.current.t0 > 600) {
      pumpRef.current = null;
    }

    for (let i = 0; i < N_CAVITIES; i++) {
      cooldownRef.current[i] -= 50;
      if (cooldownRef.current[i] <= 0) {
        flashRef.current.set(i, now);
        cooldownRef.current[i] = 2500 + Math.random() * 1500;
      }
    }
  }, [dimensions, prepareCanvas, selectedCavity, cavPos]);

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
      for (let i = 0; i < N_CAVITIES; i++) {
        const pos = cavPos(i);
        if (
          Math.abs(mx - pos.x) < CAV_W / 2 + 12 &&
          Math.abs(my - pos.y) < CAV_H / 2 + 12
        ) {
          setSelectedCavity(i);
          return;
        }
      }
      setSelectedCavity(null);
    },
    [cavPos],
  );

  const sel = selectedCavity !== null ? MOCK_PARAMS[selectedCavity] : null;

  return (
    <Panel title="3D Cavity Array" synthetic actions={<LearnButton topic="cat_qubit" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Cat qubit processor layout"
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
              Cat Qubit Processor
            </div>
            <div className="text-[var(--muted)]">4×2 cavity array</div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="Cavities" value={`${N_CAVITIES}`} />
            <Row label="Ancillas" value={`${N_CAVITIES}`} />
            <Row label="Encoding" value="2-photon" />
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Cavity Quality
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#00d4aa", "High-Q"],
                  ["#f59e0b", "Degraded"],
                ] as const
              ).map(([color, label]) => (
                <div key={label} className="flex items-center gap-2">
                  <span
                    className="w-3 h-3 rounded"
                    style={{ backgroundColor: color }}
                  />
                  <span className="text-[var(--muted)]">{label}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Error Asymmetry
            </div>
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <span
                  className="w-3 h-1.5 rounded-sm"
                  style={{ backgroundColor: "#f59e0b" }}
                />
                <span className="text-[var(--muted)]">Phase-flip</span>
              </div>
              <div className="flex items-center gap-2">
                <span
                  className="w-1.5 h-1.5 rounded-sm"
                  style={{ backgroundColor: "#22c55e" }}
                />
                <span className="text-[var(--muted)]">
                  Bit-flip (suppressed)
                </span>
              </div>
            </div>
          </div>

          {sel && (
            <div className="rounded-md border border-teal-500/60 p-2 bg-teal-500/10">
              <div className="font-semibold text-teal-400 mb-2">
                Cavity {sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="Freq" value={`${sel.frequency} GHz`} />
                <Row label="n̄" value={`${sel.nbar}`} />
                <Row label="κ" value={`${sel.kappa} kHz`} />
                <Row label="χ/2π" value={`${sel.chi} MHz`} />
                <Row label="T_phase" value={`${sel.tPhaseFlip} ms`} />
                <Row label="T_bit" value={`${sel.tBitFlip} s`} />
                <Row label="Anc. T₁" value={`${sel.ancillaT1} μs`} />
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

export default memo(CatQubitChipView);
