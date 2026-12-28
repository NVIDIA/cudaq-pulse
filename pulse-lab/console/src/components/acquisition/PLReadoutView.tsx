import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const TRACE_LEN = 300;
const HIST_BINS = 60;

const PLReadoutView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const traceRef = useRef<number[]>([]);
  const sampleIdxRef = useRef(0);
  const contrastRef = useRef(31.4);

  const [isStreaming, setIsStreaming] = useState(true);
  const [integrationTime, setIntegrationTime] = useState(10);
  const [displayContrast, setDisplayContrast] = useState(31.4);

  const initMockData = useCallback(() => {
    const buf: number[] = [];
    for (let i = 0; i < TRACE_LEN; i++) {
      const bright = i % 120 < 60;
      const base = bright ? 0.78 : 0.45;
      buf.push(
        Math.max(0, Math.min(1, base + (Math.random() - 0.5) * 0.08)),
      );
    }
    traceRef.current = buf;
    sampleIdxRef.current = TRACE_LEN;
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

    const noiseAmp = 0.12 / Math.sqrt(integrationTime / 10);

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
      const odmrW = W * 0.42;
      const histX = W * 0.45;
      const histW = W * 0.55;

      /* ========== PL Time Trace ========== */
      {
        const ml = 44, mr = 8, mt = 18, mb = 24;
        const ox = ml, oy = mt, ow = W - ml - mr, oh = traceH - mt - mb;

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

        /* streaming data */
        const si = sampleIdxRef.current;
        const bright = si % 120 < 60;
        const base = bright ? 0.78 : 0.45;
        const sample = Math.max(
          0,
          Math.min(1, base + (Math.random() - 0.5) * noiseAmp),
        );
        const buf = traceRef.current;
        buf.push(sample);
        if (buf.length > TRACE_LEN) buf.shift();
        sampleIdxRef.current = si + 1;

        /* state labels */
        const labelY = oy + oh * (1 - 0.78) - 4;
        const labelY2 = oy + oh * (1 - 0.45) - 4;
        ctx.fillStyle = "rgba(34, 197, 94, 0.35)";
        ctx.font = "7px monospace";
        ctx.textAlign = "left";
        ctx.fillText("|0⟩ bright", ox + 3, Math.max(labelY, oy + 8));
        ctx.fillStyle = "rgba(239, 68, 68, 0.35)";
        ctx.fillText("|1⟩ dim", ox + 3, Math.min(labelY2, oy + oh - 2));

        /* trace line with glow */
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 1.5;
        ctx.shadowColor = "rgba(34, 197, 94, 0.5)";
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

        /* axis labels */
        ctx.fillStyle = "rgba(160, 190, 160, 0.7)";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(
            (1 - i / 5).toFixed(1),
            ox - 4,
            oy + (oh * i) / 5 + 3,
          );
        }
        ctx.textAlign = "center";
        for (let i = 0; i <= 5; i++) {
          ctx.fillText(`${i * 20}`, ox + (ow * i) / 5, oy + oh + 14);
        }

        ctx.fillStyle = "rgba(160, 190, 160, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("PL Time Trace", 4, 13);

        ctx.fillStyle = "rgba(140, 170, 140, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Time (μs)", ox + ow / 2, oy + oh + 22);

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("PL Counts", 0, 0);
        ctx.restore();
      }

      /* ========== ODMR Spectrum ========== */
      {
        const ml = 34, mr = 4, mt = 14, mb = 20;
        const ox = ml, oy = botY + mt, ow = odmrW - ml - mr, oh = botH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        /* grid */
        ctx.strokeStyle = "rgba(60, 40, 40, 0.4)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
          const gy = oy + (oh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }

        /* ODMR dip spectrum */
        const now = performance.now();
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 1.5;
        ctx.shadowColor = "rgba(239, 68, 68, 0.4)";
        ctx.shadowBlur = 3;
        ctx.beginPath();
        for (let px = 0; px <= ow; px++) {
          const freqNorm = px / ow;
          const freq = 2.82 + freqNorm * 0.10;
          const dipCenter = 2.87;
          const dipWidth = 0.008;
          const dip = 0.35 * Math.exp(-0.5 * ((freq - dipCenter) / dipWidth) ** 2);
          const jitter = (Math.random() - 0.5) * 0.015;
          const val = 1.0 - dip + jitter;
          const sy = oy + oh * (1 - val * 0.9 - 0.05);
          if (px === 0) ctx.moveTo(ox, sy);
          else ctx.lineTo(ox + px, sy);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        /* resonance marker */
        const resX = ox + ((2.87 - 2.82) / 0.10) * ow;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.3)";
        ctx.lineWidth = 0.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(resX, oy);
        ctx.lineTo(resX, oy + oh);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "rgba(255, 255, 255, 0.4)";
        ctx.font = "7px monospace";
        ctx.textAlign = "center";
        ctx.fillText("2.87 GHz", resX, oy + oh + 10);

        /* panel title */
        ctx.fillStyle = "rgba(200, 170, 170, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("ODMR Spectrum", 4, botY + 11);

        ctx.fillStyle = "rgba(160, 140, 140, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("MW Freq (GHz)", ox + ow / 2, oy + oh + 18);

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("PL (a.u.)", 0, 0);
        ctx.restore();

        /* axis tick labels */
        ctx.fillStyle = "rgba(160, 140, 140, 0.5)";
        ctx.font = "7px monospace";
        ctx.textAlign = "center";
        for (let i = 0; i <= 4; i++) {
          const f = 2.82 + (i / 4) * 0.10;
          ctx.fillText(f.toFixed(2), ox + (ow * i) / 4, oy + oh + 10);
        }
        /* avoid overlap: clear the 2.87 label area that was already drawn */
      }

      /* ========== Photon Counting Histogram ========== */
      {
        const ml = 10, mr = 8, mt = 14, mb = 20;
        const ox = histX + ml, oy = botY + mt, ow = histW - ml - mr, oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.7)";
        ctx.fillRect(ox, oy, ow, oh);

        let peak = 0;
        const brightArr = new Float32Array(HIST_BINS);
        const darkArr = new Float32Array(HIST_BINS);
        for (let i = 0; i < HIST_BINS; i++) {
          const xv = i / HIST_BINS;
          const j = 1 + (Math.random() - 0.5) * 0.08;
          brightArr[i] = Math.exp(-0.5 * ((xv - 0.72) / 0.09) ** 2) * j;
          darkArr[i] = Math.exp(-0.5 * ((xv - 0.38) / 0.10) ** 2) * j;
          peak = Math.max(peak, brightArr[i], darkArr[i]);
        }

        const bw = ow / HIST_BINS;
        ctx.fillStyle = "rgba(34, 197, 94, 0.55)";
        for (let i = 0; i < HIST_BINS; i++) {
          const bh = (brightArr[i] / peak) * oh * 0.88;
          ctx.fillRect(ox + i * bw, oy + oh - bh, bw - 1, bh);
        }
        ctx.fillStyle = "rgba(239, 68, 68, 0.5)";
        for (let i = 0; i < HIST_BINS; i++) {
          const bh = (darkArr[i] / peak) * oh * 0.88;
          ctx.fillRect(ox + i * bw, oy + oh - bh, bw - 1, bh);
        }

        /* threshold line */
        const threshX = ox + 0.55 * ow;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(threshX, oy);
        ctx.lineTo(threshX, oy + oh);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "rgba(255, 255, 255, 0.4)";
        ctx.font = "7px monospace";
        ctx.textAlign = "center";
        ctx.fillText("threshold", threshX, oy - 2);

        /* legend */
        ctx.font = "8px monospace";
        ctx.textAlign = "left";
        ctx.fillStyle = "rgba(34, 197, 94, 0.9)";
        ctx.fillRect(ox + ow - 82, oy + 5, 7, 7);
        ctx.fillText("|0⟩ bright", ox + ow - 71, oy + 12);
        ctx.fillStyle = "rgba(239, 68, 68, 0.9)";
        ctx.fillRect(ox + ow - 82, oy + 16, 7, 7);
        ctx.fillText("|1⟩ dark", ox + ow - 71, oy + 23);

        /* contrast metric */
        ctx.fillStyle = "#22c55e";
        ctx.font = "bold 9px monospace";
        ctx.textAlign = "left";
        ctx.fillText(
          `C = ${contrastRef.current.toFixed(1)}%`,
          ox + 4,
          oy + 12,
        );

        /* panel title */
        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Photon Histogram", histX + 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("PL Counts (a.u.)", ox + ow / 2, oy + oh + 16);
      }

      /* periodic contrast update */
      if (sampleIdxRef.current % 20 === 0) {
        contrastRef.current = 30.0 + Math.random() * 3.0;
        setDisplayContrast(contrastRef.current);
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming, integrationTime]);

  return (
    <Panel title="Photoluminescence Readout" synthetic actions={<LearnButton topic="nv_center" />}>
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
            <span className="text-[10px] uppercase">Laser:</span>
            <span className="font-mono text-[var(--text)]">532 nm</span>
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
            <span className="font-mono w-10">{integrationTime} μs</span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <span className="text-[10px] uppercase text-[var(--muted)]">
              Contrast:
            </span>
            <span className="font-mono text-[var(--accent)]">
              {displayContrast.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(PLReadoutView);
