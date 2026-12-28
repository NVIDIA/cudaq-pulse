import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const N_NV = 8;
const COLS = 4;
const ROWS = 2;

const DiamondReadoutView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const plIntensityRef = useRef(
    Array.from({ length: N_NV }, () => 0.3 + Math.random() * 0.7),
  );
  const countRatesRef = useRef(
    Array.from({ length: N_NV }, () => 50 + Math.random() * 150),
  );
  const fidelityMatrixRef = useRef(
    Array.from({ length: N_NV }, (_, i) =>
      Array.from({ length: N_NV }, (_, j) =>
        i === j ? 0.95 + Math.random() * 0.04 : Math.random() * 0.08,
      ),
    ),
  );
  const sampleIdxRef = useRef(0);

  const [isStreaming, setIsStreaming] = useState(true);

  const initMockData = useCallback(() => {
    for (let i = 0; i < N_NV; i++) {
      plIntensityRef.current[i] = 0.3 + Math.random() * 0.7;
      countRatesRef.current[i] = 50 + Math.random() * 150;
    }
    sampleIdxRef.current = 0;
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

      const topH = H * 0.58;
      const botY = H * 0.63;
      const botH = H * 0.35;
      const barW = W * 0.42;
      const fidX = W * 0.45;
      const fidW = W * 0.55;

      const si = sampleIdxRef.current;
      for (let i = 0; i < N_NV; i++) {
        plIntensityRef.current[i] = Math.max(
          0.05,
          Math.min(1, plIntensityRef.current[i] + (Math.random() - 0.5) * 0.04),
        );
        countRatesRef.current[i] = Math.max(
          10,
          Math.min(250, countRatesRef.current[i] + (Math.random() - 0.5) * 6),
        );
      }

      if (si % 30 === 0) {
        for (let i = 0; i < N_NV; i++) {
          for (let j = 0; j < N_NV; j++) {
            fidelityMatrixRef.current[i][j] =
              i === j
                ? 0.95 + Math.random() * 0.04
                : Math.random() * 0.08;
          }
        }
      }
      sampleIdxRef.current = si + 1;

      // ========== Panel 1: Multi-NV Fluorescence Map ==========
      {
        const ml = 44,
          mr = 8,
          mt = 18,
          mb = 24;
        const ox = ml,
          oy = mt,
          ow = W - ml - mr,
          oh = topH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        const cellW = ow / COLS;
        const cellH = oh / ROWS;

        for (let r = 0; r < ROWS; r++) {
          for (let c = 0; c < COLS; c++) {
            const idx = r * COLS + c;
            const intensity = plIntensityRef.current[idx];
            const green = Math.floor(60 + intensity * 195);
            const cx = ox + c * cellW;
            const cy = oy + r * cellH;

            ctx.fillStyle = `rgb(${Math.floor(intensity * 25)}, ${green}, ${Math.floor(intensity * 8)})`;
            ctx.fillRect(cx + 1, cy + 1, cellW - 2, cellH - 2);

            ctx.fillStyle =
              intensity > 0.5 ? "rgba(0,0,0,0.8)" : "rgba(255,255,255,0.7)";
            ctx.font = "bold 10px monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(
              `NV${idx + 1}`,
              cx + cellW / 2,
              cy + cellH / 2 - 8,
            );

            ctx.font = "9px monospace";
            ctx.fillText(
              `${(intensity * 100).toFixed(0)}%`,
              cx + cellW / 2,
              cy + cellH / 2 + 8,
            );
            ctx.textBaseline = "alphabetic";
          }
        }

        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 0.5;
        for (let c = 0; c <= COLS; c++) {
          ctx.beginPath();
          ctx.moveTo(ox + c * cellW, oy);
          ctx.lineTo(ox + c * cellW, oy + oh);
          ctx.stroke();
        }
        for (let r = 0; r <= ROWS; r++) {
          ctx.beginPath();
          ctx.moveTo(ox, oy + r * cellH);
          ctx.lineTo(ox + ow, oy + r * cellH);
          ctx.stroke();
        }

        ctx.fillStyle = "rgba(160, 190, 160, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Multi-NV Fluorescence Map", 4, 13);

        const scaleX = ox + ow - 80;
        const scaleY = oy + oh + 4;
        const scaleW = 70;
        const scaleH = 8;
        const scaleGrad = ctx.createLinearGradient(
          scaleX,
          scaleY,
          scaleX + scaleW,
          scaleY,
        );
        scaleGrad.addColorStop(0, "rgb(5, 60, 2)");
        scaleGrad.addColorStop(1, "rgb(25, 255, 8)");
        ctx.fillStyle = scaleGrad;
        ctx.fillRect(scaleX, scaleY, scaleW, scaleH);

        ctx.fillStyle = "rgba(160, 190, 160, 0.55)";
        ctx.font = "7px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Low", scaleX, scaleY + scaleH + 9);
        ctx.textAlign = "right";
        ctx.fillText("High", scaleX + scaleW, scaleY + scaleH + 9);
      }

      // ========== Panel 2: Per-NV Photon Count Rates ==========
      {
        const ml = 34,
          mr = 4,
          mt = 14,
          mb = 20;
        const ox = ml,
          oy = botY + mt,
          ow = barW - ml - mr,
          oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.7)";
        ctx.fillRect(ox, oy, ow, oh);

        ctx.strokeStyle = "rgba(40, 60, 40, 0.4)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
          const gy = oy + (oh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }

        const maxCount = 250;
        const barWidth = ow / N_NV;
        for (let i = 0; i < N_NV; i++) {
          const rate = countRatesRef.current[i];
          const barH = (rate / maxCount) * oh * 0.9;
          const bx = ox + i * barWidth + barWidth * 0.15;
          const bw = barWidth * 0.7;

          const isBright = rate > 120;
          ctx.fillStyle = isBright
            ? "rgba(118, 185, 0, 0.7)"
            : "rgba(118, 185, 0, 0.25)";
          ctx.shadowColor = isBright ? "rgba(118, 185, 0, 0.3)" : "transparent";
          ctx.shadowBlur = isBright ? 4 : 0;
          ctx.fillRect(bx, oy + oh - barH, bw, barH);
          ctx.shadowBlur = 0;

          ctx.fillStyle = "rgba(160, 190, 160, 0.55)";
          ctx.font = "7px monospace";
          ctx.textAlign = "center";
          ctx.fillText(`${i + 1}`, bx + bw / 2, oy + oh + 10);
        }

        ctx.fillStyle = "rgba(160, 190, 160, 0.5)";
        ctx.font = "7px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          const val = Math.round((maxCount * i) / 4);
          ctx.fillText(`${val}`, ox - 3, oy + oh - (oh * i) / 4 + 3);
        }

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Photon Count Rates", 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("NV Index", ox + ow / 2, oy + oh + 18);
      }

      // ========== Panel 3: Fidelity Matrix ==========
      {
        const ml = 14,
          mr = 8,
          mt = 14,
          mb = 20;
        const ox = fidX + ml,
          oy = botY + mt,
          ow = fidW - ml - mr,
          oh = botH - mt - mb;

        const cellSize = Math.min(ow / N_NV, oh / N_NV);
        const gridW = cellSize * N_NV;
        const gridH = cellSize * N_NV;
        const gridX = ox + (ow - gridW) / 2;
        const gridY = oy + (oh - gridH) / 2;

        for (let i = 0; i < N_NV; i++) {
          for (let j = 0; j < N_NV; j++) {
            const val = fidelityMatrixRef.current[i][j];
            const b = Math.floor(val * 255);
            const cx = gridX + j * cellSize;
            const cy = gridY + i * cellSize;

            ctx.fillStyle =
              i === j
                ? `rgb(${b >> 2}, ${b}, ${b >> 3})`
                : `rgb(${b >> 1}, ${Math.floor(b * 0.55)}, ${b})`;
            ctx.fillRect(cx, cy, cellSize - 1, cellSize - 1);
          }
        }

        ctx.fillStyle = "rgba(160, 190, 160, 0.45)";
        ctx.font = "7px monospace";
        for (let i = 0; i < N_NV; i++) {
          ctx.textAlign = "center";
          ctx.fillText(
            `${i + 1}`,
            gridX + i * cellSize + cellSize / 2,
            gridY + gridH + 10,
          );
          ctx.textAlign = "right";
          ctx.fillText(
            `${i + 1}`,
            gridX - 3,
            gridY + i * cellSize + cellSize / 2 + 3,
          );
        }

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Fidelity Matrix", fidX + 4, botY + 11);
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming]);

  return (
    <Panel title="Diamond Multi-NV Readout" synthetic actions={<LearnButton topic="nv_center" />}>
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
            <span className="font-mono text-green-400">532 nm</span>
          </div>

          <div className="flex items-center gap-1.5 text-[var(--muted)]">
            <span className="text-[10px] uppercase">NV count:</span>
            <span className="font-mono text-[var(--text)]">8</span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto text-[var(--muted)]">
            <span className="text-[10px] uppercase">Mode:</span>
            <span className="font-mono text-[var(--text)]">Multi-NV PL</span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(DiamondReadoutView);
