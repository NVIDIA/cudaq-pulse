import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const TRACE_LEN = 400;
const FOCK_STATES = 6;

const HeliumReadoutView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const traceRef = useRef<number[]>([]);
  const sampleIdxRef = useRef(0);
  const fockPopRef = useRef<number[]>([]);

  const [isStreaming, setIsStreaming] = useState(true);

  const initMockData = useCallback(() => {
    const buf: number[] = [];
    for (let i = 0; i < TRACE_LEN; i++) {
      const t = i / TRACE_LEN;
      const carrier = Math.sin(t * 60 * Math.PI) * 0.35;
      const envelope =
        0.3 + 0.7 * Math.exp(-((t - 0.3) ** 2) / 0.02) +
        0.4 * Math.exp(-((t - 0.7) ** 2) / 0.03);
      buf.push(carrier * envelope + (Math.random() - 0.5) * 0.06);
    }
    traceRef.current = buf;
    sampleIdxRef.current = TRACE_LEN;

    const pop: number[] = [];
    for (let n = 0; n < FOCK_STATES; n++) {
      pop.push(Math.exp(-n * 0.8) + (Math.random() - 0.5) * 0.05);
    }
    const total = pop.reduce((a, b) => a + b, 0);
    fockPopRef.current = pop.map((v) => v / total);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (
        canvasSizeRef.current.width !== rect.width ||
        canvasSizeRef.current.height !== rect.height
      ) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        canvasSizeRef.current = { width: rect.width, height: rect.height };
      }
    };

    resize();
    initMockData();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, [initMockData]);

  useEffect(() => {
    if (!isStreaming) {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const { width: W, height: H } = canvasSizeRef.current;
      if (W === 0 || H === 0) {
        animationRef.current = requestAnimationFrame(render);
        return;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = getCssVar("--bg", "#080810");
      ctx.fillRect(0, 0, W, H);

      const traceH = H * 0.58;
      const botY = H * 0.63;
      const botH = H * 0.35;
      const specW = W * 0.42;
      const histX = W * 0.45;
      const histW = W * 0.55;

      // ========== Image-Charge Detection Signal ==========
      {
        const ml = 48, mr = 8, mt = 18, mb = 24;
        const ox = ml, oy = mt, ow = W - ml - mr, oh = traceH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        ctx.strokeStyle = "rgba(60, 60, 30, 0.5)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 5; i++) {
          const gy = oy + (oh * i) / 5;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }
        for (let i = 0; i <= 10; i++) {
          const gx = ox + (ow * i) / 10;
          ctx.beginPath();
          ctx.moveTo(gx, oy);
          ctx.lineTo(gx, oy + oh);
          ctx.stroke();
        }

        // generate new sample
        const si = sampleIdxRef.current;
        const t = (si % TRACE_LEN) / TRACE_LEN;
        const carrier = Math.sin(t * 60 * Math.PI + si * 0.05) * 0.35;
        const envelope =
          0.3 +
          0.7 * Math.exp(-((t - 0.3) ** 2) / 0.02) +
          0.4 * Math.exp(-((t - 0.7) ** 2) / 0.03);
        const sample = carrier * envelope + (Math.random() - 0.5) * 0.05;
        const buf = traceRef.current;
        buf.push(sample);
        if (buf.length > TRACE_LEN) buf.shift();
        sampleIdxRef.current = si + 1;

        // draw trace
        ctx.strokeStyle = "#a3e635";
        ctx.lineWidth = 1.4;
        ctx.shadowColor = "rgba(163, 230, 53, 0.5)";
        ctx.shadowBlur = 4;
        ctx.beginPath();
        for (let i = 0; i < buf.length; i++) {
          const sx = ox + (i / (TRACE_LEN - 1)) * ow;
          const sy = oy + oh / 2 - buf[i] * oh * 0.8;
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        // axis labels
        ctx.fillStyle = "rgba(180, 200, 140, 0.7)";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          const val = 1 - i * 0.5;
          ctx.fillText(
            val.toFixed(1),
            ox - 4,
            oy + (oh * i) / 4 + 3,
          );
        }
        ctx.textAlign = "center";
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(`${i * 20}`, ox + (ow * i) / 5, oy + oh + 14);
        }

        ctx.fillStyle = "rgba(180, 200, 140, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Image-Charge Detection Signal", 4, 13);

        ctx.fillStyle = "rgba(160, 180, 120, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Time (\u00b5s)", ox + ow / 2, oy + oh + 22);

        ctx.save();
        ctx.translate(12, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Voltage (mV)", 0, 0);
        ctx.restore();
      }

      // ========== Cavity Transmission Spectrum ==========
      {
        const ml = 38, mr = 6, mt = 14, mb = 20;
        const ox = ml, oy = botY + mt, ow = specW - ml - mr, oh = botH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        // grid
        ctx.strokeStyle = "rgba(30, 60, 60, 0.5)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
          const gy = oy + (oh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }
        for (let i = 0; i <= 5; i++) {
          const gx = ox + (ow * i) / 5;
          ctx.beginPath();
          ctx.moveTo(gx, oy);
          ctx.lineTo(gx, oy + oh);
          ctx.stroke();
        }

        // Lorentzian dip with electron-induced shift
        const now = performance.now();
        const shift = Math.sin(now * 0.001) * 0.03;
        ctx.strokeStyle = "#06b6d4";
        ctx.lineWidth = 1.6;
        ctx.shadowColor = "rgba(6, 182, 212, 0.5)";
        ctx.shadowBlur = 3;
        ctx.beginPath();
        for (let px = 0; px <= ow; px++) {
          const f = px / ow;
          const f0 = 0.5 + shift;
          const gamma = 0.04;
          const lorentz = 1 - 0.85 / (1 + ((f - f0) / gamma) ** 2);
          const noise = (Math.random() - 0.5) * 0.015;
          const val = Math.max(0, Math.min(1, lorentz + noise));
          const sy = oy + oh - val * oh;
          if (px === 0) ctx.moveTo(ox + px, sy);
          else ctx.lineTo(ox + px, sy);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        // shifted dip indicator (ghost line)
        ctx.strokeStyle = "rgba(6, 182, 212, 0.2)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        for (let px = 0; px <= ow; px++) {
          const f = px / ow;
          const f0bare = 0.5;
          const gamma = 0.04;
          const lorentz = 1 - 0.85 / (1 + ((f - f0bare) / gamma) ** 2);
          const sy = oy + oh - lorentz * oh;
          if (px === 0) ctx.moveTo(ox + px, sy);
          else ctx.lineTo(ox + px, sy);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // axis labels
        ctx.fillStyle = "rgba(120, 190, 190, 0.7)";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(
            (1 - i / 4).toFixed(1),
            ox - 3,
            oy + (oh * i) / 4 + 3,
          );
        }
        ctx.textAlign = "center";
        const fMin = 6.0, fMax = 7.0;
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(
            (fMin + ((fMax - fMin) * i) / 5).toFixed(1),
            ox + (ow * i) / 5,
            oy + oh + 11,
          );
        }

        ctx.fillStyle = "rgba(120, 190, 190, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Cavity Transmission", 4, botY + 11);

        ctx.fillStyle = "rgba(100, 170, 170, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Frequency (GHz)", ox + ow / 2, oy + oh + 18);

        ctx.save();
        ctx.translate(12, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Transmission", 0, 0);
        ctx.restore();
      }

      // ========== Motional State Histogram ==========
      {
        const ml = 14, mr = 8, mt = 14, mb = 20;
        const ox = histX + ml, oy = botY + mt, ow = histW - ml - mr, oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.7)";
        ctx.fillRect(ox, oy, ow, oh);

        // update fock populations with slight drift
        const pop = fockPopRef.current;
        if (pop.length > 0) {
          for (let n = 0; n < FOCK_STATES; n++) {
            pop[n] = Math.max(0.01, pop[n] + (Math.random() - 0.5) * 0.005);
          }
          const total = pop.reduce((a, b) => a + b, 0);
          for (let n = 0; n < FOCK_STATES; n++) pop[n] /= total;
        }

        const maxPop = Math.max(...pop, 0.01);
        const barGap = 6;
        const barW = (ow - barGap * (FOCK_STATES + 1)) / FOCK_STATES;

        for (let n = 0; n < FOCK_STATES; n++) {
          const bx = ox + barGap + n * (barW + barGap);
          const bh = (pop[n] / maxPop) * oh * 0.85;
          const by = oy + oh - bh;

          // gradient blue → red
          const t = n / (FOCK_STATES - 1);
          const r = Math.round(40 + t * 215);
          const g = Math.round(100 - t * 70);
          const b = Math.round(220 - t * 180);
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.7)`;
          ctx.fillRect(bx, by, barW, bh);

          // highlight top edge
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.9)`;
          ctx.fillRect(bx, by, barW, 2);

          // label
          ctx.fillStyle = "rgba(180, 190, 200, 0.8)";
          ctx.font = "8px monospace";
          ctx.textAlign = "center";
          ctx.fillText(`n=${n}`, bx + barW / 2, oy + oh + 11);

          // value above bar
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.9)`;
          ctx.font = "7px monospace";
          ctx.fillText(
            (pop[n] * 100).toFixed(0) + "%",
            bx + barW / 2,
            by - 3,
          );
        }

        ctx.fillStyle = "rgba(180, 170, 200, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Motional State", histX + 4, botY + 11);

        ctx.fillStyle = "rgba(160, 150, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Fock state", ox + ow / 2, oy + oh + 18);
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming]);

  return (
    <Panel title="Electron-on-Helium Readout" synthetic actions={<LearnButton topic="spin_qubit" />}>
      <div>
        <canvas
          ref={canvasRef}
          className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] h-[320px] sm:h-[360px] lg:h-[400px]"
        />
        <div className="flex items-center gap-4 mt-2 text-xs flex-wrap">
          <button
            onClick={() => setIsStreaming(!isStreaming)}
            className={`px-3 py-1.5 rounded font-semibold ${
              isStreaming
                ? "bg-red-500/20 text-red-400 border border-red-500/50"
                : "bg-[var(--accent)] text-black"
            }`}
          >
            {isStreaming ? "\u23F9 Stop" : "\u25B6 Start"}
          </button>

          <div className="flex items-center gap-1.5 text-[var(--muted)]">
            <span className="text-[10px] uppercase">Cavity:</span>
            <span className="font-mono text-[var(--text)]">6.5 GHz</span>
          </div>

          <div className="flex items-center gap-1.5 text-[var(--muted)]">
            <span className="text-[10px] uppercase">Bath T:</span>
            <span className="font-mono text-[var(--text)]">1.5 K</span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto text-[var(--muted)]">
            <span className="text-[10px] uppercase">Motional:</span>
            <span className="font-mono text-[var(--accent)]">4.5 GHz</span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(HeliumReadoutView);
