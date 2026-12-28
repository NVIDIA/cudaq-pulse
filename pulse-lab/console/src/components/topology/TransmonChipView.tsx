import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import {
  SYNTHETIC_BACKEND_NAME,
  SYNTHETIC_QUBIT_PARAMS,
  SYNTHETIC_COUPLING_MAP,
  SYNTHETIC_GATE_ERRORS,
} from "../../data/realDataSnapshots";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const COLS = 5;
const ROWS = 4;
const N_QUBITS = 20;

const EDGES = SYNTHETIC_COUPLING_MAP.filter(
  ([a, b]) => a < N_QUBITS && b < N_QUBITS,
);

const PAD = { l: 55, r: 25, t: 32, b: 48 } as const;

const qubitColor = (readoutErr: number): string => {
  if (readoutErr < 0.02) return "#22c55e";
  if (readoutErr < 0.04) return "#eab308";
  return "#ef4444";
};

const fmtTime = (us: number): string => {
  if (us >= 1e6) return `${(us / 1e6).toFixed(1)} s`;
  if (us >= 1e3) return `${(us / 1e3).toFixed(1)} ms`;
  return `${us.toFixed(1)} μs`;
};

/**
 * Animated bird's-eye view of a 20-qubit transmon QPU chip
 * using synthetic calibration values.
 */
const TransmonChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedQubit, setSelectedQubit] = useState<number | null>(null);

  const activeBusRef = useRef<{
    edge: [number, number];
    t0: number;
  } | null>(null);
  const lastBusRef = useRef(0);
  const roFlashRef = useRef(new Map<number, number>());
  const roCooldownRef = useRef(
    Array.from({ length: N_QUBITS }, () => Math.random() * 3000),
  );

  const qPos = useCallback(
    (i: number) => {
      const sx = (dimensions.width - PAD.l - PAD.r) / (COLS - 1);
      const sy = (dimensions.height - PAD.t - PAD.b) / (ROWS - 1);
      return {
        x: PAD.l + (i % COLS) * sx,
        y: PAD.t + Math.floor(i / COLS) * sy,
      };
    },
    [dimensions],
  );

  /* ---------------------------------------------------------------- */
  /*  Draw                                                             */
  /* ---------------------------------------------------------------- */

  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width: w, height: h } = dimensions;
    const now = performance.now();

    /* background --------------------------------------------------- */
    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 2;
    ctx.strokeRect(10, 6, w - 20, h - 12);

    ctx.strokeStyle = "rgba(30, 41, 59, 0.25)";
    ctx.lineWidth = 0.5;
    for (let gx = 30; gx < w; gx += 40) {
      ctx.beginPath();
      ctx.moveTo(gx, 6);
      ctx.lineTo(gx, h - 6);
      ctx.stroke();
    }
    for (let gy = 20; gy < h; gy += 40) {
      ctx.beginPath();
      ctx.moveTo(10, gy);
      ctx.lineTo(w - 10, gy);
      ctx.stroke();
    }

    /* drive lines (animated dashes from left) ---------------------- */
    const dashOff = (now / 35) % 20;
    ctx.save();
    ctx.setLineDash([8, 6]);
    ctx.lineDashOffset = -dashOff;
    ctx.strokeStyle = "rgba(100, 149, 237, 0.35)";
    ctx.lineWidth = 1;
    for (let r = 0; r < ROWS; r++) {
      const { x, y } = qPos(r * COLS);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(x - 18, y);
      ctx.stroke();
    }
    ctx.restore();

    /* coupling lines ---------------------------------------------- */
    for (const [a, b] of EDGES) {
      const pa = qPos(a);
      const pb = qPos(b);
      const bus = activeBusRef.current;
      let lit = false;

      if (
        bus &&
        ((bus.edge[0] === a && bus.edge[1] === b) ||
          (bus.edge[0] === b && bus.edge[1] === a))
      ) {
        const dt = now - bus.t0;
        if (dt < 500) {
          lit = true;
          const alpha = 1 - dt / 500;
          ctx.strokeStyle = `rgba(34, 197, 94, ${alpha})`;
          ctx.lineWidth = 3;
          ctx.shadowColor = "#22c55e";
          ctx.shadowBlur = 12 * alpha;
        }
      }

      if (!lit) {
        ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
        ctx.lineWidth = 1.5;
        ctx.shadowBlur = 0;
      }

      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    /* readout resonators (meandering squiggles below qubits) ------ */
    for (let i = 0; i < N_QUBITS; i++) {
      const { x: cx, y: cy } = qPos(i);
      const nSeg = 8;
      const amp = 3;
      const len = 22;

      const ft = roFlashRef.current.get(i);
      let col = "rgba(100, 116, 139, 0.22)";
      if (ft !== undefined) {
        const dt = now - ft;
        if (dt < 400) {
          col = `rgba(245, 158, 11, ${0.8 * (1 - dt / 400)})`;
        } else {
          roFlashRef.current.delete(i);
        }
      }

      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, cy + 14);
      for (let s = 1; s <= nSeg; s++) {
        const frac = s / nSeg;
        ctx.lineTo(
          cx + Math.sin(frac * Math.PI * 4) * amp,
          cy + 14 + frac * len,
        );
      }
      ctx.stroke();
    }

    /* qubit crosses ----------------------------------------------- */
    const glow = Math.sin(now / 600) * 0.5 + 0.5;
    for (let i = 0; i < N_QUBITS; i++) {
      const { x: cx, y: cy } = qPos(i);
      const p = SYNTHETIC_QUBIT_PARAMS[i];
      const c = qubitColor(p.readout_error);
      const arm = 10;
      const thick = 5;
      const isSel = selectedQubit === i;

      ctx.shadowColor = c;
      ctx.shadowBlur = 5 + glow * 6 + (isSel ? 8 : 0);
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.rect(cx - thick / 2, cy - arm, thick, arm * 2);
      ctx.rect(cx - arm, cy - thick / 2, arm * 2, thick);
      ctx.fill();
      ctx.shadowBlur = 0;

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(cx, cy, 17, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.fillStyle = "#9ca3af";
      ctx.font = "9px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`Q${i}`, cx, cy - 16);
    }

    /* bond pads along bottom edge --------------------------------- */
    ctx.fillStyle = "rgba(100, 116, 139, 0.2)";
    const padCount = 12;
    const padW = 6;
    const padH = 4;
    const padSpacing = (w - 60) / (padCount - 1);
    for (let p = 0; p < padCount; p++) {
      ctx.fillRect(30 + p * padSpacing - padW / 2, h - 10, padW, padH);
    }

    /* chip label -------------------------------------------------- */
    ctx.fillStyle = "rgba(148, 163, 184, 0.3)";
    ctx.font = "8px monospace";
    ctx.textAlign = "right";
    ctx.fillText("nvq_transmon · 20q", w - 18, h - 14);

    /* schedule next animation events ------------------------------ */
    if (now - lastBusRef.current > 2000) {
      activeBusRef.current = {
        edge: EDGES[Math.floor(Math.random() * EDGES.length)],
        t0: now,
      };
      lastBusRef.current = now;
    }

    for (let i = 0; i < N_QUBITS; i++) {
      roCooldownRef.current[i] -= 50;
      if (roCooldownRef.current[i] <= 0) {
        roFlashRef.current.set(i, now);
        roCooldownRef.current[i] = 2500 + Math.random() * 1000;
      }
    }
  }, [dimensions, prepareCanvas, selectedQubit, qPos]);

  useEffect(() => {
    draw();
  }, [draw]);
  useAnimationLoop(draw, 20);

  /* ---------------------------------------------------------------- */
  /*  Click detection                                                  */
  /* ---------------------------------------------------------------- */

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const el = canvasRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      for (let i = 0; i < N_QUBITS; i++) {
        const { x, y } = qPos(i);
        if (Math.hypot(mx - x, my - y) < 20) {
          setSelectedQubit(i);
          return;
        }
      }
      setSelectedQubit(null);
    },
    [qPos],
  );

  /* ---------------------------------------------------------------- */
  /*  Derived panel data                                               */
  /* ---------------------------------------------------------------- */

  const sel =
    selectedQubit !== null ? SYNTHETIC_QUBIT_PARAMS[selectedQubit] : null;
  const selGate =
    selectedQubit !== null
      ? SYNTHETIC_GATE_ERRORS.find(
          (g) =>
            g.gate === "sx" &&
            g.qubits.length === 1 &&
            g.qubits[0] === selectedQubit,
        )
      : null;

  /* ---------------------------------------------------------------- */
  /*  JSX                                                              */
  /* ---------------------------------------------------------------- */

  return (
    <Panel title="Transmon QPU Chip" synthetic actions={<LearnButton topic="transmon" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Transmon QPU chip layout"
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
              {SYNTHETIC_BACKEND_NAME}
            </div>
            <div className="text-[var(--muted)]">20-qubit grid</div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Qubits</span>
              <span className="font-mono text-[var(--text)]">{N_QUBITS}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Couplings</span>
              <span className="font-mono text-[var(--text)]">
                {EDGES.length}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Basis Gates</span>
              <span className="font-mono text-[var(--text)]">
                ECR, RZ, SX
              </span>
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Readout Error
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#22c55e", "< 2%"],
                  ["#eab308", "2 – 4%"],
                  ["#ef4444", "> 4%"],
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

          {sel && (
            <div className="rounded-md border border-cyan-500/60 p-2 bg-cyan-500/10">
              <div className="font-semibold text-cyan-400 mb-2">
                Qubit {sel.index}
              </div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">T₁</span>
                  <span className="font-mono">{fmtTime(sel.T1_us)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">T₂</span>
                  <span className="font-mono">{fmtTime(sel.T2_us)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Freq</span>
                  <span className="font-mono">{`${sel.frequency_ghz.toFixed(3)} GHz`}</span>
                </div>
                <Row
                  label="Read Err"
                  value={`${(sel.readout_error * 100).toFixed(2)}%`}
                />
                {selGate && (
                  <Row
                    label="SX Err"
                    value={`${(selGate.error * 100).toFixed(4)}%`}
                  />
                )}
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

export default memo(TransmonChipView);
