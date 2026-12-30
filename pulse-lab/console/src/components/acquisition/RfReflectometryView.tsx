import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const TRACE_LEN = 300;
const STAB_SIZE = 128;
const HIST_BINS = 60;

function stabColor(v: number): [number, number, number] {
  if (v < 0.25) {
    const t = v / 0.25;
    return [0, (t * 100) | 0, (50 + t * 150) | 0];
  }
  if (v < 0.5) {
    const t = (v - 0.25) / 0.25;
    return [0, (100 + t * 155) | 0, (200 + t * 55) | 0];
  }
  if (v < 0.75) {
    const t = (v - 0.5) / 0.25;
    return [(t * 255) | 0, (255 - t * 55) | 0, (255 - t * 200) | 0];
  }
  const t = (v - 0.75) / 0.25;
  return [255, (200 - t * 150) | 0, (55 - t * 55) | 0];
}

const RfReflectometryView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const traceRef = useRef<number[]>([]);
  const stabCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const crosshairRef = useRef({ x: 0, y: 0 });
  const fidelityRef = useRef(98.2);
  const sampleIdxRef = useRef(0);

  const [isStreaming, setIsStreaming] = useState(true);
  const [integrationTime, setIntegrationTime] = useState(20);
  const [displayFidelity, setDisplayFidelity] = useState(98.2);

  const initMockData = useCallback(() => {
    const buf: number[] = [];
    for (let i = 0; i < TRACE_LEN; i++) {
      const base = 0.5 + 0.05 * Math.sin(i * 0.02);
      const phase = i % 80;
      const dip =
        phase < 6 ? 0.3 * Math.exp(-0.5 * ((phase - 3) / 1.2) ** 2) : 0;
      buf.push(
        Math.max(
          0,
          Math.min(1, base - dip + (Math.random() - 0.5) * 0.06)
        )
      );
    }
    traceRef.current = buf;
    sampleIdxRef.current = TRACE_LEN;

    const offscreen = document.createElement("canvas");
    offscreen.width = STAB_SIZE;
    offscreen.height = STAB_SIZE;
    const octx = offscreen.getContext("2d")!;
    const img = octx.createImageData(STAB_SIZE, STAB_SIZE);

    for (let py = 0; py < STAB_SIZE; py++) {
      for (let px = 0; px < STAB_SIZE; px++) {
        const vp1 = (px / STAB_SIZE) * 4 * Math.PI;
        const vp2 = (py / STAB_SIZE) * 4 * Math.PI;
        const v = Math.exp(
          -Math.abs(
            Math.cos(vp1) + Math.cos(vp2) + Math.cos(vp1 + vp2)
          ) * 2
        );
        const [r, g, b] = stabColor(v);
        const idx = (py * STAB_SIZE + px) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    stabCanvasRef.current = offscreen;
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

    const noiseAmp = 0.1 / Math.sqrt(integrationTime / 10);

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
      const stabW = W * 0.42;
      const histX = W * 0.45;
      const histW = W * 0.55;

      // ========== RF Signal Trace ==========
      {
        const ml = 44,
          mr = 8,
          mt = 18,
          mb = 24;
        const ox = ml,
          oy = mt,
          ow = W - ml - mr,
          oh = traceH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        ctx.strokeStyle = "rgba(40, 60, 40, 0.5)";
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

        const si = sampleIdxRef.current;
        const base = 0.5 + 0.05 * Math.sin(si * 0.02);
        const phase = si % 80;
        const dip =
          phase < 6
            ? 0.3 * Math.exp(-0.5 * ((phase - 3) / 1.2) ** 2)
            : 0;
        const sample = Math.max(
          0,
          Math.min(1, base - dip + (Math.random() - 0.5) * noiseAmp)
        );
        const buf = traceRef.current;
        buf.push(sample);
        if (buf.length > TRACE_LEN) buf.shift();
        sampleIdxRef.current = si + 1;

        ctx.strokeStyle = "#00e676";
        ctx.lineWidth = 1.5;
        ctx.shadowColor = "rgba(0, 230, 118, 0.5)";
        ctx.shadowBlur = 4;
        ctx.beginPath();
        for (let i = 0; i < buf.length; i++) {
          const sx = ox + (i / (TRACE_LEN - 1)) * ow;
          const sy = oy + oh - buf[i] * oh;
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        ctx.fillStyle = "rgba(160, 190, 160, 0.7)";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(
            (1 - i / 5).toFixed(1),
            ox - 4,
            oy + (oh * i) / 5 + 3
          );
        }
        ctx.textAlign = "center";
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(`${i * 100}`, ox + (ow * i) / 5, oy + oh + 14);
        }

        ctx.fillStyle = "rgba(160, 190, 160, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("RF Signal Trace", 4, 13);

        ctx.fillStyle = "rgba(140, 170, 140, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Time (\u00b5s)", ox + ow / 2, oy + oh + 22);

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Amplitude", 0, 0);
        ctx.restore();
      }

      // ========== Charge Stability Diagram ==========
      {
        const ml = 34,
          mr = 4,
          mt = 14,
          mb = 20;
        const ox = ml,
          oy = botY + mt,
          ow = stabW - ml - mr,
          oh = botH - mt - mb;

        if (stabCanvasRef.current) {
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(stabCanvasRef.current, ox, oy, ow, oh);
          ctx.imageSmoothingEnabled = true;
        }

        const ch = crosshairRef.current;
        ch.x = (ch.x + 0.003) % 1;
        ch.y = (ch.y + 0.002) % 1;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.6)";
        ctx.lineWidth = 0.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ox + ch.x * ow, oy);
        ctx.lineTo(ox + ch.x * ow, oy + oh);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ox, oy + ch.y * oh);
        ctx.lineTo(ox + ow, oy + ch.y * oh);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Charge Stability", 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("VP1 (mV)", ox + ow / 2, oy + oh + 16);

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("VP2 (mV)", 0, 0);
        ctx.restore();

        ctx.font = "7px monospace";
        ctx.fillStyle = "rgba(140, 160, 180, 0.5)";
        ctx.textAlign = "center";
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(
            `${i * 50}`,
            ox + (ow * i) / 4,
            oy + oh + 9
          );
        }
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(
            `${i * 50}`,
            ox - 3,
            oy + oh - (oh * i) / 4 + 3
          );
        }
      }

      // ========== Readout Histogram ==========
      {
        const ml = 10,
          mr = 8,
          mt = 14,
          mb = 20;
        const ox = histX + ml,
          oy = botY + mt,
          ow = histW - ml - mr,
          oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.7)";
        ctx.fillRect(ox, oy, ow, oh);

        let peak = 0;
        const sArr = new Float32Array(HIST_BINS);
        const tArr = new Float32Array(HIST_BINS);
        for (let i = 0; i < HIST_BINS; i++) {
          const xv = i / HIST_BINS;
          const j = 1 + (Math.random() - 0.5) * 0.08;
          sArr[i] =
            Math.exp(-0.5 * ((xv - 0.3) / 0.08) ** 2) * j;
          tArr[i] =
            Math.exp(-0.5 * ((xv - 0.7) / 0.09) ** 2) * j;
          peak = Math.max(peak, sArr[i], tArr[i]);
        }

        const bw = ow / HIST_BINS;
        ctx.fillStyle = "rgba(66, 133, 244, 0.55)";
        for (let i = 0; i < HIST_BINS; i++) {
          const bh = (sArr[i] / peak) * oh * 0.88;
          ctx.fillRect(ox + i * bw, oy + oh - bh, bw - 1, bh);
        }
        ctx.fillStyle = "rgba(251, 140, 0, 0.55)";
        for (let i = 0; i < HIST_BINS; i++) {
          const bh = (tArr[i] / peak) * oh * 0.88;
          ctx.fillRect(ox + i * bw, oy + oh - bh, bw - 1, bh);
        }

        ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ox + 0.5 * ow, oy);
        ctx.lineTo(ox + 0.5 * ow, oy + oh);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "8px monospace";
        ctx.textAlign = "left";
        ctx.fillStyle = "rgba(66, 133, 244, 0.9)";
        ctx.fillRect(ox + ow - 78, oy + 5, 7, 7);
        ctx.fillText("Singlet", ox + ow - 67, oy + 12);
        ctx.fillStyle = "rgba(251, 140, 0, 0.9)";
        ctx.fillRect(ox + ow - 78, oy + 16, 7, 7);
        ctx.fillText("Triplet", ox + ow - 67, oy + 23);

        ctx.fillStyle = "#00e676";
        ctx.font = "bold 9px monospace";
        ctx.fillText(
          `F = ${fidelityRef.current.toFixed(1)}%`,
          ox + 4,
          oy + 12
        );

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("PSB Readout", histX + 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Signal (a.u.)", ox + ow / 2, oy + oh + 16);
      }

      if (sampleIdxRef.current % 20 === 0) {
        fidelityRef.current = 97.8 + Math.random() * 0.8;
        setDisplayFidelity(fidelityRef.current);
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming, integrationTime]);

  return (
    <Panel title="RF Reflectometry" synthetic actions={<LearnButton topic="spin_qubit" />}>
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
            <span className="text-[10px] uppercase">RF Freq:</span>
            <span className="font-mono text-[var(--text)]">612 MHz</span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] uppercase text-[var(--muted)]">
              T_int:
            </span>
            <input
              type="range"
              min={1}
              max={100}
              value={integrationTime}
              onChange={(e) => setIntegrationTime(Number(e.target.value))}
              className="w-20 accent-[var(--accent)]"
            />
            <span className="font-mono w-10">{integrationTime} \u00b5s</span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <span className="text-[10px] uppercase text-[var(--muted)]">
              Fidelity:
            </span>
            <span className="font-mono text-[var(--accent)]">
              {displayFidelity.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(RfReflectometryView);
