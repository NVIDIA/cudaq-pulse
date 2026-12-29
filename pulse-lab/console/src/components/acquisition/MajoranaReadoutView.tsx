import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const PARITY_LEN = 200;
const FUSION_LABELS = ["|00\u27E9", "|01\u27E9", "|10\u27E9", "|11\u27E9"];

const MajoranaReadoutView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>(0);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const parityBufRef = useRef<number[]>([]);
  const fusionCountsRef = useRef([120, 15, 18, 110]);
  const frameIdxRef = useRef(0);

  const [isStreaming, setIsStreaming] = useState(true);
  const [displayParity, setDisplayParity] = useState("even");

  const initMockData = useCallback(() => {
    const buf: number[] = [];
    let current = 1;
    for (let i = 0; i < PARITY_LEN; i++) {
      if (Math.random() < 0.05) current = -current;
      buf.push(current);
    }
    parityBufRef.current = buf;
    fusionCountsRef.current = [120, 15, 18, 110];
    frameIdxRef.current = 0;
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

      const now = performance.now();
      const fi = frameIdxRef.current;

      const topH = H * 0.58;
      const botY = H * 0.62;
      const botH = H * 0.36;
      const parityW = W * 0.42;
      const fusionX = W * 0.44;
      const fusionW = W * 0.56;

      // ========== Panel 1: Tunnel Conductance Spectrum ==========
      {
        const ml = 48,
          mr = 8,
          mt = 18,
          mb = 24;
        const ox = ml,
          oy = mt,
          ow = W - ml - mr,
          oh = topH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        ctx.strokeStyle = "rgba(0, 80, 80, 0.3)";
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

        /* 2e²/h quantization reference */
        const quantY = oy + oh - (2.0 / 2.2) * oh;
        ctx.strokeStyle = "rgba(0, 212, 170, 0.25)";
        ctx.lineWidth = 0.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ox, quantY);
        ctx.lineTo(ox + ow, quantY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(0, 212, 170, 0.45)";
        ctx.font = "7px monospace";
        ctx.textAlign = "right";
        ctx.fillText("2e\u00B2/h", ox + ow - 2, quantY - 3);

        /* zero-bias conductance peak (Lorentzian) */
        const gamma = 0.05 + 0.005 * Math.sin(now / 2000);
        const noiseAmp = 0.03 + 0.008 * Math.sin(now / 1200);

        ctx.strokeStyle = "#00d4aa";
        ctx.lineWidth = 1.8;
        ctx.shadowColor = "rgba(0, 212, 170, 0.5)";
        ctx.shadowBlur = 5;
        ctx.beginPath();
        const nPts = Math.max(Math.floor(ow), 100);
        for (let i = 0; i < nPts; i++) {
          const xNorm = (i / (nPts - 1)) * 2 - 1;
          const peak = 1.85 / (1 + (xNorm / gamma) ** 2);
          const bg = 0.15 + 0.02 * Math.cos(xNorm * 4);
          const noise = (Math.random() - 0.5) * noiseAmp;
          const g = Math.min(2.1, peak + bg + noise);
          const sx = ox + (i / (nPts - 1)) * ow;
          const sy = oy + oh - (g / 2.2) * oh;
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        /* axes */
        ctx.fillStyle = "rgba(0, 200, 170, 0.7)";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        for (let i = 0; i <= 5; i++) {
          const val = ((5 - i) / 5) * 2.2;
          ctx.fillText(val.toFixed(1), ox - 4, oy + (oh * i) / 5 + 3);
        }
        ctx.textAlign = "center";
        for (let i = 0; i <= 4; i++) {
          const val = -1 + (i / 4) * 2;
          ctx.fillText(val.toFixed(1), ox + (ow * i) / 4, oy + oh + 14);
        }

        ctx.fillStyle = "rgba(0, 212, 170, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Tunnel Conductance Spectrum", 4, 13);

        ctx.fillStyle = "rgba(0, 180, 150, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Bias Voltage (mV)", ox + ow / 2, oy + oh + 22);

        ctx.save();
        ctx.translate(12, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Conductance (e\u00B2/h)", 0, 0);
        ctx.restore();
      }

      // ========== Panel 2: Parity Readout Signal ==========
      {
        const ml = 38,
          mr = 4,
          mt = 14,
          mb = 20;
        const ox = ml,
          oy = botY + mt,
          ow = parityW - ml - mr,
          oh = botH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        /* push new parity sample */
        const buf = parityBufRef.current;
        if (buf.length > 0) {
          const last = buf[buf.length - 1];
          const next = Math.random() < 0.04 ? -last : last;
          buf.push(next);
          if (buf.length > PARITY_LEN) buf.shift();
        }

        /* centerline */
        const midY = oy + oh / 2;
        const halfH = oh * 0.35;
        ctx.strokeStyle = "rgba(100, 116, 139, 0.25)";
        ctx.lineWidth = 0.5;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(ox, midY);
        ctx.lineTo(ox + ow, midY);
        ctx.stroke();
        ctx.setLineDash([]);

        /* draw telegraph signal */
        for (let i = 1; i < buf.length; i++) {
          const x1 = ox + ((i - 1) / (PARITY_LEN - 1)) * ow;
          const x2 = ox + (i / (PARITY_LEN - 1)) * ow;
          const y1 = midY - buf[i - 1] * halfH;
          const y2 = midY - buf[i] * halfH;

          ctx.strokeStyle =
            buf[i - 1] > 0
              ? "rgba(34, 197, 94, 0.8)"
              : "rgba(239, 68, 68, 0.8)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }

        /* parity labels */
        ctx.fillStyle = "rgba(34, 197, 94, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "right";
        ctx.fillText("+1 even", ox - 3, midY - halfH + 3);
        ctx.fillStyle = "rgba(239, 68, 68, 0.6)";
        ctx.fillText("\u20131 odd", ox - 3, midY + halfH + 3);

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Parity Readout", 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Time (ms)", ox + ow / 2, oy + oh + 16);
      }

      // ========== Panel 3: Fusion Outcome Histogram ==========
      {
        const ml = 14,
          mr = 8,
          mt = 14,
          mb = 20;
        const ox = fusionX + ml,
          oy = botY + mt,
          ow = fusionW - ml - mr,
          oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.7)";
        ctx.fillRect(ox, oy, ow, oh);

        /* accumulate fusion events */
        const counts = fusionCountsRef.current;
        if (fi % 3 === 0) {
          const roll = Math.random();
          if (roll < 0.4) counts[0]++;
          else if (roll < 0.45) counts[1]++;
          else if (roll < 0.55) counts[2]++;
          else counts[3]++;
        }

        const total = counts.reduce((a, b) => a + b, 0);
        const maxCount = Math.max(...counts, 1);
        const expected = [0.45, 0.05, 0.05, 0.45];
        const barSlot = ow / 4;
        const halfBar = barSlot * 0.18;

        for (let i = 0; i < 4; i++) {
          const cx = ox + (i + 0.5) * barSlot;

          /* measured bar */
          const measH = (counts[i] / maxCount) * oh * 0.82;
          ctx.fillStyle = "rgba(0, 212, 170, 0.6)";
          ctx.fillRect(cx - halfBar * 2, oy + oh - measH, halfBar * 1.8, measH);

          /* expected bar */
          const expH = (expected[i] / 0.5) * oh * 0.82;
          ctx.fillStyle = "rgba(168, 85, 247, 0.4)";
          ctx.fillRect(cx + halfBar * 0.2, oy + oh - expH, halfBar * 1.8, expH);

          /* label */
          ctx.fillStyle = "rgba(200, 220, 240, 0.7)";
          ctx.font = "9px monospace";
          ctx.textAlign = "center";
          ctx.fillText(FUSION_LABELS[i], cx, oy + oh + 12);

          /* measured percentage */
          const pct = total > 0 ? ((counts[i] / total) * 100).toFixed(0) : "0";
          ctx.fillStyle = "rgba(0, 212, 170, 0.7)";
          ctx.font = "7px monospace";
          ctx.fillText(`${pct}%`, cx - halfBar, oy + oh - measH - 4);
        }

        /* legend */
        ctx.font = "8px monospace";
        ctx.textAlign = "left";
        ctx.fillStyle = "rgba(0, 212, 170, 0.8)";
        ctx.fillRect(ox + ow - 78, oy + 5, 7, 7);
        ctx.fillText("Meas.", ox + ow - 67, oy + 12);
        ctx.fillStyle = "rgba(168, 85, 247, 0.8)";
        ctx.fillRect(ox + ow - 78, oy + 16, 7, 7);
        ctx.fillText("Exp.", ox + ow - 67, oy + 23);

        ctx.fillStyle = "rgba(170, 190, 210, 0.9)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Fusion Outcomes", fusionX + 4, botY + 11);

        ctx.fillStyle = "rgba(140, 160, 180, 0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Parity Config", ox + ow / 2, oy + oh + 16);
      }

      frameIdxRef.current = fi + 1;
      if (fi % 25 === 0) {
        const last = parityBufRef.current;
        setDisplayParity(
          last.length > 0 && last[last.length - 1] > 0 ? "even" : "odd",
        );
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming]);

  return (
    <Panel title="Majorana Parity Readout" synthetic actions={<LearnButton topic="majorana_fermion" />}>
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
            <span className="text-[10px] uppercase">Parity:</span>
            <span
              className={`font-mono ${displayParity === "even" ? "text-green-400" : "text-red-400"}`}
            >
              {displayParity}
            </span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <span className="text-[10px] uppercase text-[var(--muted)]">
              ZBP Height:
            </span>
            <span className="font-mono text-cyan-400">
              2.0 e&sup2;/h
            </span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(MajoranaReadoutView);
