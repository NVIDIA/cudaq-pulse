import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const COLS = 6;
const ROWS = 2;
const N_DOTS = COLS * ROWS;

const CHARGE_OCC = [1, 1, 0, 2, 1, 0, 0, 1, 1, 2, 0, 1];

const MOCK_PARAMS = Array.from({ length: N_DOTS }, (_, i) => ({
  index: i,
  chemPotential: (5 + ((i * 7 + 3) % 11)).toFixed(1),
  tunnelCoupling: (15 + ((i * 13 + 5) % 25)).toFixed(1),
  t2Star: (8 + ((i * 11 + 7) % 18)).toFixed(1),
  rabiFreq: (20 + ((i * 17 + 2) % 40)).toFixed(1),
  gateFidelity: (99.1 + ((i * 3) % 9) / 10).toFixed(2),
}));

function dotFill(occ: number): string {
  if (occ === 0) return "#374151";
  if (occ === 1) return "#76b900";
  return "#eab308";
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

const SUB_PAD = 28;
const CHIP_PAD = { l: 70, r: 70 } as const;
const ROW_GAP = 60;
const DOT_R = 11;

const SpinQubitChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedDot, setSelectedDot] = useState<number | null>(null);

  const activeGateRef = useRef<{ idx: number; t0: number } | null>(null);
  const lastGateRef = useRef(0);
  const shuttleRef = useRef<{
    from: number;
    to: number;
    t0: number;
  } | null>(null);
  const lastShuttleRef = useRef(0);
  const voltageBaseRef = useRef(
    Array.from({ length: N_DOTS }, (_, i) => 0.3 + ((i * 7 + 3) % 5) / 10),
  );

  const dotPos = useCallback(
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
    const colSpacing =
      (w - CHIP_PAD.l - CHIP_PAD.r) / Math.max(COLS - 1, 1);

    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, w, h);

    traceRoundRect(ctx, SUB_PAD, SUB_PAD, w - 2 * SUB_PAD, h - 2 * SUB_PAD, 6);
    ctx.fillStyle = "#111827";
    ctx.fill();
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.22)";
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText("Si/SiGe", w - SUB_PAD - 8, h - SUB_PAD - 6);

    /* bond pad ring */
    const bp = 5;
    const bpStep = 25;
    ctx.fillStyle = "rgba(148, 163, 184, 0.18)";
    for (let px = SUB_PAD + 16; px < w - SUB_PAD; px += bpStep) {
      ctx.fillRect(px - bp / 2, SUB_PAD - bp - 4, bp, bp);
      ctx.fillRect(px - bp / 2, h - SUB_PAD + 4, bp, bp);
    }
    for (let py = SUB_PAD + 16; py < h - SUB_PAD; py += bpStep) {
      ctx.fillRect(SUB_PAD - bp - 4, py - bp / 2, bp, bp);
      ctx.fillRect(w - SUB_PAD + 4, py - bp / 2, bp, bp);
    }

    /* fan-out wiring */
    ctx.strokeStyle = "rgba(100, 116, 139, 0.12)";
    ctx.lineWidth = 0.5;
    for (let i = 0; i < N_DOTS; i++) {
      const pos = dotPos(i);
      const row = Math.floor(i / COLS);
      const spread = (i - N_DOTS / 2) * 2;
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y - 35);
      ctx.lineTo(pos.x + spread, SUB_PAD);
      ctx.stroke();
      if (row === 1) {
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y + 35);
        ctx.lineTo(pos.x + spread, h - SUB_PAD);
        ctx.stroke();
      }
    }

    /* micromagnets (striped bars above top row, below bottom row) */
    for (let c = 0; c < COLS; c++) {
      const mgW = colSpacing * 0.65;
      const mgH = 8;

      const topDot = dotPos(c);
      const mgY1 = topDot.y - 48;
      ctx.fillStyle = "rgba(107, 114, 128, 0.3)";
      ctx.fillRect(topDot.x - mgW / 2, mgY1, mgW, mgH);
      ctx.strokeStyle = "rgba(156, 163, 175, 0.35)";
      ctx.lineWidth = 0.8;
      for (let s = 1; s < 5; s++) {
        const lx = topDot.x - mgW / 2 + (s * mgW) / 5;
        ctx.beginPath();
        ctx.moveTo(lx, mgY1);
        ctx.lineTo(lx, mgY1 + mgH);
        ctx.stroke();
      }

      const botDot = dotPos(COLS + c);
      const mgY2 = botDot.y + 40;
      ctx.fillStyle = "rgba(107, 114, 128, 0.3)";
      ctx.fillRect(botDot.x - mgW / 2, mgY2, mgW, mgH);
      ctx.strokeStyle = "rgba(156, 163, 175, 0.35)";
      for (let s = 1; s < 5; s++) {
        const lx = botDot.x - mgW / 2 + (s * mgW) / 5;
        ctx.beginPath();
        ctx.moveTo(lx, mgY2);
        ctx.lineTo(lx, mgY2 + mgH);
        ctx.stroke();
      }
    }

    /* plunger gates (blue) + voltage bars */
    const plW = colSpacing * 0.32;
    const plH = 7;
    for (let i = 0; i < N_DOTS; i++) {
      const pos = dotPos(i);
      const row = Math.floor(i / COLS);
      const gY = row === 0 ? pos.y - 28 : pos.y + 21;

      let pulse = 0;
      if (activeGateRef.current?.idx === i) {
        const dt = now - activeGateRef.current.t0;
        if (dt < 500) pulse = Math.sin((dt / 500) * Math.PI);
      }

      ctx.fillStyle = `rgba(59, 130, 246, ${0.55 + pulse * 0.45})`;
      if (pulse > 0) {
        ctx.shadowColor = "#3b82f6";
        ctx.shadowBlur = 10 * pulse;
      }
      ctx.fillRect(pos.x - plW / 2, gY, plW, plH);
      ctx.shadowBlur = 0;

      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
      ctx.font = "7px monospace";
      ctx.textAlign = "center";
      ctx.fillText(
        `P${i + 1}`,
        pos.x,
        row === 0 ? gY - 2 : gY + plH + 8,
      );

      const vBase = voltageBaseRef.current[i];
      const vJitter = vBase + Math.sin(now / 300 + i * 1.7) * 0.06;
      const barH = 12 * vJitter;
      const barX = pos.x + plW / 2 + 2;
      ctx.fillStyle = "rgba(59, 130, 246, 0.25)";
      ctx.fillRect(barX, gY + (plH - barH) / 2, 2, barH);
    }

    /* in-row barrier gates (orange) */
    const brW = colSpacing * 0.12;
    const brH = 10;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS - 1; c++) {
        const p1 = dotPos(r * COLS + c);
        const p2 = dotPos(r * COLS + c + 1);
        const bx = (p1.x + p2.x) / 2;
        ctx.fillStyle = "rgba(249, 115, 22, 0.5)";
        ctx.fillRect(bx - brW / 2, p1.y - brH / 2, brW, brH);
      }
    }

    /* between-row barrier gates (orange, rotated) */
    for (let c = 0; c < COLS; c++) {
      const p1 = dotPos(c);
      const p2 = dotPos(COLS + c);
      const by = (p1.y + p2.y) / 2;
      ctx.fillStyle = "rgba(249, 115, 22, 0.4)";
      ctx.fillRect(p1.x - brH / 2, by - brW / 2, brH, brW);
    }

    /* screening gates (gray, at row ends) */
    ctx.fillStyle = "rgba(107, 114, 128, 0.4)";
    for (let r = 0; r < ROWS; r++) {
      const left = dotPos(r * COLS);
      const right = dotPos(r * COLS + COLS - 1);
      ctx.fillRect(left.x - 24, left.y - 5, 7, 10);
      ctx.fillRect(right.x + 17, right.y - 5, 7, 10);
    }

    /* charge sensors (diamonds with oscillating brightness) */
    const sensorAlpha = 0.35 + 0.3 * Math.sin(now / 400);
    const sensorGlow = 4 + 4 * Math.sin(now / 400);
    for (let r = 0; r < ROWS; r++) {
      const left = dotPos(r * COLS);
      const right = dotPos(r * COLS + COLS - 1);
      const sensors: [number, number][] = [
        [left.x - 38, left.y],
        [right.x + 38, right.y],
      ];
      for (const [cx, cy] of sensors) {
        const ds = 7;
        ctx.fillStyle = `rgba(168, 85, 247, ${sensorAlpha})`;
        ctx.shadowColor = "#a855f7";
        ctx.shadowBlur = sensorGlow;
        ctx.beginPath();
        ctx.moveTo(cx, cy - ds);
        ctx.lineTo(cx + ds, cy);
        ctx.lineTo(cx, cy + ds);
        ctx.lineTo(cx - ds, cy);
        ctx.closePath();
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    }

    /* quantum dots */
    const dotGlow = Math.sin(now / 800) * 0.3 + 0.7;
    for (let i = 0; i < N_DOTS; i++) {
      const pos = dotPos(i);
      const occ = CHARGE_OCC[i];
      const fill = dotFill(occ);
      const isSel = selectedDot === i;

      ctx.shadowColor = fill;
      ctx.shadowBlur = occ > 0 ? 6 * dotGlow : 2;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, DOT_R, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, DOT_R + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.fillStyle = occ === 0 ? "#6b7280" : "#000000";
      ctx.font = "bold 9px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${occ}e`, pos.x, pos.y);
      ctx.textBaseline = "alphabetic";

      const row = Math.floor(i / COLS);
      ctx.fillStyle = "#9ca3af";
      ctx.font = "8px monospace";
      ctx.fillText(
        `D${i + 1}`,
        pos.x,
        row === 0 ? pos.y + DOT_R + 10 : pos.y - DOT_R - 4,
      );
    }

    /* electron shuttling animation */
    if (shuttleRef.current) {
      const dt = now - shuttleRef.current.t0;
      if (dt < 800) {
        const t = dt / 800;
        const from = dotPos(shuttleRef.current.from);
        const to = dotPos(shuttleRef.current.to);
        ctx.fillStyle = "#60a5fa";
        ctx.shadowColor = "#3b82f6";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.arc(
          from.x + (to.x - from.x) * t,
          from.y + (to.y - from.y) * t,
          4,
          0,
          Math.PI * 2,
        );
        ctx.fill();
        ctx.shadowBlur = 0;
      } else {
        shuttleRef.current = null;
      }
    }

    /* animation scheduling */
    if (now - lastGateRef.current > 2000) {
      activeGateRef.current = {
        idx: Math.floor(Math.random() * N_DOTS),
        t0: now,
      };
      lastGateRef.current = now;
    }
    if (activeGateRef.current && now - activeGateRef.current.t0 > 500) {
      activeGateRef.current = null;
    }

    if (!shuttleRef.current && now - lastShuttleRef.current > 3000) {
      const from = Math.floor(Math.random() * N_DOTS);
      const fRow = Math.floor(from / COLS);
      const fCol = from % COLS;
      const adj: number[] = [];
      if (fCol > 0) adj.push(from - 1);
      if (fCol < COLS - 1) adj.push(from + 1);
      if (fRow === 0) adj.push(from + COLS);
      else adj.push(from - COLS);
      shuttleRef.current = {
        from,
        to: adj[Math.floor(Math.random() * adj.length)],
        t0: now,
      };
      lastShuttleRef.current = now;
    }
  }, [dimensions, prepareCanvas, selectedDot, dotPos]);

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
      for (let i = 0; i < N_DOTS; i++) {
        const pos = dotPos(i);
        if (Math.hypot(mx - pos.x, my - pos.y) < DOT_R + 8) {
          setSelectedDot(i);
          return;
        }
      }
      setSelectedDot(null);
    },
    [dotPos],
  );

  const sel = selectedDot !== null ? MOCK_PARAMS[selectedDot] : null;

  return (
    <Panel title="Si/SiGe Quantum Dot Array" synthetic actions={<LearnButton topic="spin_qubit" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Spin qubit chip layout"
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
              Si/SiGe QD Array
            </div>
            <div className="text-[var(--muted)]">2×6 linear array</div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="Dots" value={`${N_DOTS}`} />
            <Row label="Plunger gates" value={`${N_DOTS}`} />
            <Row label="Barrier gates" value="16" />
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Charge State
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#374151", "0e (empty)"],
                  ["#76b900", "1e (single)"],
                  ["#eab308", "2e (double)"],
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
                Dot {sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="μ" value={`${sel.chemPotential} meV`} />
                <Row label="t_c" value={`${sel.tunnelCoupling} μeV`} />
                <Row label="T₂*" value={`${sel.t2Star} μs`} />
                <Row label="f_Rabi" value={`${sel.rabiFreq} MHz`} />
                <Row label="Fidelity" value={`${sel.gateFidelity}%`} />
                <Row label="Charge" value={`${CHARGE_OCC[sel.index]}e`} />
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

export default memo(SpinQubitChipView);
