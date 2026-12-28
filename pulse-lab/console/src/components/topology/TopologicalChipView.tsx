import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const N_TJUNCTIONS = 3;
const N_MODES = 6;
const BRAID_CYCLE = 3000;
const SUB_PAD = 28;
const MODE_R = 9;

const MOCK_PARAMS = Array.from({ length: 6 }, (_, i) => ({
  index: i,
  topoGap: +(40 + ((i * 15) % 50)).toFixed(0),
  coherenceTime: +(0.8 + i * 0.25).toFixed(2),
  chemPotential: +(0.5 + ((i * 0.12) % 0.6)).toFixed(2),
  parityFidelity: +(96 + ((i * 2) % 4)).toFixed(1),
  gateError: +(0.1 + ((i * 0.08) % 0.5)).toFixed(2),
  coupledModes: i % 2 === 0 ? 2 : 1,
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

const TopologicalChipView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [selectedMode, setSelectedMode] = useState<number | null>(null);

  const lastGateRef = useRef(0);
  const activeGateRef = useRef<{ idx: number; t0: number } | null>(null);

  const tjPos = useCallback(
    (tIdx: number) => {
      const w = dimensions.width;
      const h = dimensions.height;
      const spacing = (w - 2 * SUB_PAD) / (N_TJUNCTIONS + 1);
      const cx = SUB_PAD + spacing * (tIdx + 1);
      const cy = h * 0.38;
      const armLen = Math.min(spacing * 0.38, 70);
      const branchLen = Math.min(h * 0.3, 90);
      return { cx, cy, armLen, branchLen };
    },
    [dimensions],
  );

  const modePos = useCallback(
    (mIdx: number) => {
      const tIdx = Math.floor(mIdx / 2);
      const local = mIdx % 2;
      const { cx, cy, armLen, branchLen } = tjPos(tIdx);
      if (local === 0) return { x: cx - armLen, y: cy };
      return { x: cx, y: cy + branchLen };
    },
    [tjPos],
  );

  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width: w, height: h } = dimensions;
    const now = performance.now();

    ctx.fillStyle = getCssVar("--bg", "#0a0e1a");
    ctx.fillRect(0, 0, w, h);

    traceRoundRect(
      ctx,
      SUB_PAD,
      SUB_PAD,
      w - 2 * SUB_PAD,
      h - 2 * SUB_PAD,
      6,
    );
    ctx.fillStyle = getCssVar("--panel", "#0f1629");
    ctx.fill();
    ctx.strokeStyle = "#1e3a5f";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.22)";
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText("InAs/Al", w - SUB_PAD - 8, h - SUB_PAD - 6);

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

    /* T-junctions */
    for (let t = 0; t < N_TJUNCTIONS; t++) {
      const { cx, cy, armLen, branchLen } = tjPos(t);

      const gapPhase = Math.sin(now / 2500 + t * 1.8);
      const gapGood = gapPhase > -0.3;

      /* fan-out wiring */
      ctx.strokeStyle = "rgba(100, 116, 139, 0.12)";
      ctx.lineWidth = 0.5;
      const spread = (t - 1) * 30;
      ctx.beginPath();
      ctx.moveTo(cx - armLen, cy);
      ctx.lineTo(cx - armLen + spread - 20, SUB_PAD);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx + armLen, cy);
      ctx.lineTo(cx + armLen + spread + 20, SUB_PAD);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx, cy + branchLen);
      ctx.lineTo(cx + spread, h - SUB_PAD);
      ctx.stroke();

      /* nanowire segments */
      const wireBase = gapGood
        ? `rgba(30, ${80 + Math.floor((gapPhase + 0.3) * 55)}, ${95 + Math.floor((gapPhase + 0.3) * 25)}, 0.75)`
        : "rgba(180, 160, 50, 0.55)";

      ctx.strokeStyle = wireBase;
      ctx.lineWidth = 6;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx - armLen, cy);
      ctx.lineTo(cx + armLen, cy);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy + branchLen);
      ctx.stroke();

      /* gap glow overlay */
      const glowColor = gapGood
        ? `rgba(0, ${140 + Math.floor((gapPhase + 0.3) * 80)}, ${80 + Math.floor((gapPhase + 0.3) * 40)}, 0.2)`
        : "rgba(200, 180, 50, 0.15)";
      ctx.strokeStyle = glowColor;
      ctx.lineWidth = 12;
      ctx.beginPath();
      ctx.moveTo(cx - armLen, cy);
      ctx.lineTo(cx + armLen, cy);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy + branchLen);
      ctx.stroke();

      /* superconducting islands */
      ctx.strokeStyle = "rgba(100, 180, 255, 0.3)";
      ctx.lineWidth = 10;
      ctx.lineCap = "butt";
      const isLen = armLen * 0.25;
      ctx.beginPath();
      ctx.moveTo(cx - armLen * 0.55, cy);
      ctx.lineTo(cx - armLen * 0.55 + isLen, cy);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx + armLen * 0.55 - isLen, cy);
      ctx.lineTo(cx + armLen * 0.55, cy);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx, cy + branchLen * 0.4);
      ctx.lineTo(cx, cy + branchLen * 0.4 + isLen);
      ctx.stroke();
      ctx.lineCap = "round";

      /* electrostatic gates (orange) */
      const gateW = 8;
      const gateH = 14;
      for (let g = 0; g < 3; g++) {
        const gx = cx - armLen + (g + 0.5) * ((2 * armLen) / 3);
        const vPhase = Math.sin(now / 500 + g * 2.1 + t * 3) * 0.12;

        let pulse = 0;
        if (activeGateRef.current?.idx === t * 3 + g) {
          const dt = now - activeGateRef.current.t0;
          if (dt < 500) pulse = Math.sin((dt / 500) * Math.PI);
        }

        ctx.fillStyle = `rgba(249, 115, 22, ${0.5 + vPhase + pulse * 0.4})`;
        if (pulse > 0) {
          ctx.shadowColor = "#f97316";
          ctx.shadowBlur = 8 * pulse;
        }
        ctx.fillRect(gx - gateW / 2, cy - gateH - 4, gateW, gateH);
        ctx.shadowBlur = 0;

        const barH = 10 * (0.5 + vPhase + 0.12);
        ctx.fillStyle = "rgba(249, 115, 22, 0.25)";
        ctx.fillRect(
          gx + gateW / 2 + 1,
          cy - gateH - 4 + (gateH - barH) / 2,
          2,
          barH,
        );
      }

      /* gate on vertical branch */
      const vgy = cy + branchLen * 0.5;
      const vgPhase = Math.sin(now / 500 + t * 4) * 0.12;
      ctx.fillStyle = `rgba(249, 115, 22, ${0.5 + vgPhase})`;
      ctx.fillRect(cx + 6, vgy - gateW / 2, gateH, gateW);

      /* tunnel probes (purple) */
      const probeW = 10;
      const probeH = 6;
      ctx.fillStyle = "rgba(168, 85, 247, 0.55)";
      ctx.fillRect(cx + armLen + 5, cy - probeH / 2, probeW, probeH);

      const specOsc = Math.sin(now / 350 + t * 1.5);
      ctx.fillStyle = `rgba(168, 85, 247, ${0.25 + Math.abs(specOsc) * 0.3})`;
      ctx.shadowColor = "#a855f7";
      ctx.shadowBlur = 3 + Math.abs(specOsc) * 4;
      ctx.beginPath();
      ctx.arc(
        cx + armLen + 5 + probeW + 6,
        cy,
        2.5 + specOsc,
        0,
        Math.PI * 2,
      );
      ctx.fill();
      ctx.shadowBlur = 0;

      /* T-junction label */
      ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
      ctx.font = "9px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`T${t + 1}`, cx, cy - gateH - 14);
    }

    /* gate pulse scheduling */
    if (now - lastGateRef.current > 1800) {
      activeGateRef.current = {
        idx: Math.floor(Math.random() * N_TJUNCTIONS * 3),
        t0: now,
      };
      lastGateRef.current = now;
    }
    if (activeGateRef.current && now - activeGateRef.current.t0 > 500) {
      activeGateRef.current = null;
    }

    /* braiding animation */
    const braidProgress = (now % BRAID_CYCLE) / BRAID_CYCLE;
    const braidTJ = Math.floor(now / BRAID_CYCLE) % N_TJUNCTIONS;
    const bt = tjPos(braidTJ);
    let bx: number, by: number;

    if (braidProgress < 0.25) {
      const p = braidProgress / 0.25;
      bx = bt.cx - bt.armLen + p * bt.armLen;
      by = bt.cy;
    } else if (braidProgress < 0.5) {
      const p = (braidProgress - 0.25) / 0.25;
      bx = bt.cx;
      by = bt.cy + p * bt.branchLen;
    } else if (braidProgress < 0.75) {
      const p = (braidProgress - 0.5) / 0.25;
      bx = bt.cx;
      by = bt.cy + bt.branchLen * (1 - p);
    } else {
      const p = (braidProgress - 0.75) / 0.25;
      bx = bt.cx - p * bt.armLen;
      by = bt.cy;
    }

    ctx.fillStyle = "rgba(0, 212, 170, 0.5)";
    ctx.shadowColor = "#00d4aa";
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(bx, by, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(0, 212, 170, 0.12)";
    ctx.beginPath();
    ctx.arc(bx, by, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    /* Majorana zero modes */
    const modeGlow = Math.sin(now / 600) * 0.3 + 0.7;
    for (let m = 0; m < N_MODES; m++) {
      const pos = modePos(m);
      const isSel = selectedMode === m;

      ctx.shadowColor = "#06b6d4";
      ctx.shadowBlur = 10 * modeGlow;
      ctx.fillStyle = "#00d4aa";
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, MODE_R, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.fillStyle = "rgba(200, 255, 240, 0.6)";
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, MODE_R * 0.4, 0, Math.PI * 2);
      ctx.fill();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, MODE_R + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.fillStyle = "rgba(200, 255, 240, 0.7)";
      ctx.font = "8px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`\u03B3${m + 1}`, pos.x, pos.y + MODE_R + 12);
    }

    /* gap indicator legend */
    const legY = h - SUB_PAD - 20;
    ctx.fillStyle = "rgba(0, 180, 120, 0.6)";
    ctx.fillRect(SUB_PAD + 10, legY, 8, 8);
    ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
    ctx.font = "8px monospace";
    ctx.textAlign = "left";
    ctx.fillText("gap open", SUB_PAD + 22, legY + 7);
    ctx.fillStyle = "rgba(200, 180, 50, 0.6)";
    ctx.fillRect(SUB_PAD + 90, legY, 8, 8);
    ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
    ctx.fillText("gap closing", SUB_PAD + 102, legY + 7);
  }, [dimensions, prepareCanvas, selectedMode, tjPos, modePos]);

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
      for (let m = 0; m < N_MODES; m++) {
        const pos = modePos(m);
        if (Math.hypot(mx - pos.x, my - pos.y) < MODE_R + 8) {
          setSelectedMode(m);
          return;
        }
      }
      setSelectedMode(null);
    },
    [modePos],
  );

  const sel = selectedMode !== null ? MOCK_PARAMS[selectedMode] : null;

  return (
    <Panel title="Nanowire T-Junction Array" synthetic actions={<LearnButton topic="majorana_fermion" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleClick}
            aria-label="Topological qubit chip layout"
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
              Nanowire T-Junction Array
            </div>
            <div className="text-[var(--muted)]">
              InAs/Al nanowire Majorana device
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <Row label="Majorana modes" value="6" />
            <Row label="T-junctions" value="3" />
            <Row label="Base temp" value="20 mK" />
          </div>

          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">
              Legend
            </div>
            <div className="space-y-1">
              {(
                [
                  ["#00d4aa", "Majorana mode"],
                  ["#1e3a5f", "Nanowire"],
                  ["#f97316", "Gate electrode"],
                  ["#a855f7", "Tunnel probe"],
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
            <div className="rounded-md border border-cyan-500/60 p-2 bg-cyan-500/10">
              <div className="font-semibold text-cyan-400 mb-2">
                Mode \u03B3{sel.index + 1}
              </div>
              <div className="space-y-1">
                <Row label="Topo gap" value={`${sel.topoGap} \u03BCeV`} />
                <Row label="T_coh" value={`${sel.coherenceTime} ms`} />
                <Row
                  label="\u03BC_chem"
                  value={`${sel.chemPotential} meV`}
                />
                <Row label="Parity F" value={`${sel.parityFidelity}%`} />
                <Row label="Gate err" value={`${sel.gateError}%`} />
                <Row label="Coupled" value={`${sel.coupledModes}`} />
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

export default memo(TopologicalChipView);
