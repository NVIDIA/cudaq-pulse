import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const W_RES = 128;
const MAX_IQ = 600;
const NBAR = 4.2;
const CAVITY_Q = 2.4e6;

function poissonP(n: number, nbar: number): number {
  let lp = n * Math.log(nbar) - nbar;
  for (let k = 2; k <= n; k++) lp -= Math.log(k);
  return Math.exp(lp);
}

function wignerRGB(v: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, v));
  if (t <= 0) {
    const s = t + 1;
    return [(s * 255) | 0, (s * 255) | 0, (140 + s * 115) | 0];
  }
  return [255, ((1 - t) * 255) | 0, ((1 - t) * 255) | 0];
}

const SUP = ["\u2070", "\u00B9", "\u00B2", "\u00B3", "\u2074", "\u2075", "\u2076"];

const CavityReadoutView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animRef = useRef(0);
  const sizeRef = useRef({ width: 0, height: 0 });
  const iqRef = useRef<{ x: number; y: number; cat: number }[]>([]);
  const wigRef = useRef<{
    canvas: HTMLCanvasElement;
    ctx: CanvasRenderingContext2D;
    img: ImageData;
    vals: Float32Array;
  } | null>(null);
  const frameRef = useRef(0);

  const [isStreaming, setIsStreaming] = useState(true);
  const [fidelity, setFidelity] = useState(99.1);

  const init = useCallback(() => {
    const c = document.createElement("canvas");
    c.width = W_RES;
    c.height = W_RES;
    const ctx2 = c.getContext("2d")!;
    wigRef.current = {
      canvas: c,
      ctx: ctx2,
      img: new ImageData(W_RES, W_RES),
      vals: new Float32Array(W_RES * W_RES),
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (
        sizeRef.current.width !== rect.width ||
        sizeRef.current.height !== rect.height
      ) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        sizeRef.current = { width: rect.width, height: rect.height };
      }
    };
    resize();
    init();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, [init]);

  useEffect(() => {
    if (!isStreaming) {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const { width: W, height: H } = sizeRef.current;
      if (W === 0 || H === 0) {
        animRef.current = requestAnimationFrame(render);
        return;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = getCssVar("--bg", "#080810");
      ctx.fillRect(0, 0, W, H);

      const time = Date.now() * 0.001;
      frameRef.current += 1;

      const topH = H * 0.52;
      const botY = H * 0.56;
      const botH = H - botY - 2;
      const leftW = W * 0.44;
      const gapX = W * 0.47;
      const rightW = W - gapX;

      // ========== Photon Number Distribution ==========
      {
        const ml = 38, mr = 6, mt = 20, mb = 26;
        const ox = ml, oy = mt, ow = leftW - ml - mr, oh = topH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        ctx.strokeStyle = "rgba(0, 212, 170, 0.1)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
          const gy = oy + (oh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }

        const N = 16;
        const bw = ow / N;
        const probs: number[] = [];
        let maxP = 0;
        for (let n = 0; n < N; n++) {
          const p = poissonP(n, NBAR);
          probs.push(p);
          if (p > maxP) maxP = p;
        }
        const scaleTop = Math.ceil(maxP * 20) / 20;

        for (let n = 0; n < N; n++) {
          const jitter = 1 + (Math.random() - 0.5) * 0.04;
          const h = ((probs[n] * jitter) / scaleTop) * oh;
          const bx = ox + n * bw + 2;
          ctx.fillStyle = "#00d4aa";
          ctx.globalAlpha = 0.75;
          ctx.fillRect(bx, oy + oh - h, bw - 4, h);
          ctx.globalAlpha = 1;

          const grad = ctx.createLinearGradient(
            bx, oy + oh - h,
            bx, oy + oh - h + Math.min(8, h),
          );
          grad.addColorStop(0, "rgba(0, 230, 190, 0.5)");
          grad.addColorStop(1, "transparent");
          ctx.fillStyle = grad;
          ctx.fillRect(bx, oy + oh - h, bw - 4, Math.min(8, h));
        }

        ctx.fillStyle = "rgba(0, 212, 170, 0.85)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Photon Distribution", 4, 13);

        ctx.fillStyle = "#00d4aa";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "right";
        ctx.fillText(`n\u0304 = ${NBAR}`, leftW - 8, 13);

        ctx.fillStyle = "rgba(0, 212, 170, 0.45)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Photon number n", ox + ow / 2, oy + oh + 22);

        ctx.font = "7px monospace";
        for (let n = 0; n < N; n += 2) {
          ctx.fillText(`${n}`, ox + n * bw + bw / 2, oy + oh + 11);
        }

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("P(n)", 0, 0);
        ctx.restore();

        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          const val = (scaleTop * (4 - i)) / 4;
          ctx.fillText(val.toFixed(2), ox - 3, oy + (oh * i) / 4 + 3);
        }
      }

      // ========== Wigner Function ==========
      {
        const ml = 32, mr = 4, mt = 20, mb = 26;
        const ox = gapX + ml, oy = mt, ow = rightW - ml - mr, oh = topH - mt - mb;

        const range = 4;
        const wg = wigRef.current;
        if (wg) {
          const d = wg.img.data;
          const vals = wg.vals;
          const breathe = 0.7 + 0.3 * Math.sin(time * 0.8);
          let maxAbs = 0;

          for (let py = 0; py < W_RES; py++) {
            for (let px = 0; px < W_RES; px++) {
              const x = ((px / (W_RES - 1)) * 2 - 1) * range;
              const y = ((py / (W_RES - 1)) * 2 - 1) * range;
              const w =
                Math.exp(-((x - 2) ** 2) - y ** 2) +
                Math.exp(-((x + 2) ** 2) - y ** 2) +
                breathe *
                  0.5 *
                  Math.cos(4 * y) *
                  Math.exp(-(x ** 2) - y ** 2 * 0.3);
              vals[py * W_RES + px] = w;
              const a = Math.abs(w);
              if (a > maxAbs) maxAbs = a;
            }
          }

          const inv = maxAbs > 0 ? 1 / maxAbs : 1;
          for (let i = 0; i < W_RES * W_RES; i++) {
            const [r, g, b] = wignerRGB(vals[i] * inv);
            const j = i * 4;
            d[j] = r;
            d[j + 1] = g;
            d[j + 2] = b;
            d[j + 3] = 255;
          }

          wg.ctx.putImageData(wg.img, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(wg.canvas, ox, oy, ow, oh);
        }

        ctx.strokeStyle = "rgba(200, 160, 220, 0.3)";
        ctx.lineWidth = 1;
        ctx.strokeRect(ox, oy, ow, oh);

        ctx.fillStyle = "rgba(200, 160, 220, 0.85)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Wigner Function W(\u03B1)", gapX + 4, 13);

        ctx.fillStyle = "rgba(200, 160, 220, 0.45)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("Re(\u03B1)", ox + ow / 2, oy + oh + 22);

        ctx.save();
        ctx.translate(gapX + 10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Im(\u03B1)", 0, 0);
        ctx.restore();

        ctx.font = "7px monospace";
        ctx.fillStyle = "rgba(200, 160, 220, 0.4)";
        ctx.textAlign = "center";
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(
            `${-range + i * 2}`,
            ox + (ow * i) / 4,
            oy + oh + 11,
          );
        }
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          ctx.fillText(
            `${range - i * 2}`,
            ox - 3,
            oy + (oh * i) / 4 + 3,
          );
        }
      }

      // ========== Ancilla IQ Scatter ==========
      {
        const ml = 38, mr = 6, mt = 14, mb = 22;
        const ox = ml, oy = botY + mt, ow = leftW - ml - mr, oh = botH - mt - mb;

        ctx.fillStyle = getCssVar("--panel", "#060610");
        ctx.fillRect(ox, oy, ow, oh);

        if (frameRef.current % 2 === 0) {
          const pts = iqRef.current;
          for (let i = 0; i < 2; i++) {
            const cat = Math.random() > 0.5 ? 1 : 0;
            const cx = cat === 1 ? 0.3 : -0.3;
            const cy = cat === 1 ? 0.2 : -0.2;
            pts.push({
              x: cx + (Math.random() - 0.5) * 0.22,
              y: cy + (Math.random() - 0.5) * 0.22,
              cat,
            });
          }
          if (pts.length > MAX_IQ) pts.splice(0, pts.length - MAX_IQ);
        }

        ctx.strokeStyle = "rgba(100, 100, 120, 0.15)";
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 4; i++) {
          const gy = oy + (oh * i) / 4;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
          const gx = ox + (ow * i) / 4;
          ctx.beginPath();
          ctx.moveTo(gx, oy);
          ctx.lineTo(gx, oy + oh);
          ctx.stroke();
        }

        const iqR = 0.6;
        const toIqX = (v: number) => ox + ((v + iqR) / (2 * iqR)) * ow;
        const toIqY = (v: number) => oy + oh - ((v + iqR) / (2 * iqR)) * oh;

        ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(toIqX(0.4), toIqY(-0.6));
        ctx.lineTo(toIqX(-0.4), toIqY(0.6));
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, ow, oh);
        ctx.clip();
        for (const p of iqRef.current) {
          const px = toIqX(p.x);
          const py = toIqY(p.y);
          ctx.fillStyle =
            p.cat === 1
              ? "rgba(0, 200, 100, 0.5)"
              : "rgba(220, 60, 60, 0.5)";
          ctx.beginPath();
          ctx.arc(px, py, 2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();

        ctx.fillStyle = "rgba(180, 200, 220, 0.85)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Ancilla IQ Scatter", 4, botY + 11);

        ctx.fillStyle = "rgba(160, 180, 200, 0.45)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText("I (a.u.)", ox + ow / 2, oy + oh + 18);

        ctx.save();
        ctx.translate(10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Q (a.u.)", 0, 0);
        ctx.restore();

        ctx.font = "7px monospace";
        ctx.textAlign = "left";
        ctx.fillStyle = "rgba(0, 200, 100, 0.9)";
        ctx.fillRect(ox + ow - 68, oy + 5, 7, 7);
        ctx.fillText("|+cat\u27E9", ox + ow - 58, oy + 12);
        ctx.fillStyle = "rgba(220, 60, 60, 0.9)";
        ctx.fillRect(ox + ow - 68, oy + 16, 7, 7);
        ctx.fillText("|\u2212cat\u27E9", ox + ow - 58, oy + 23);
      }

      // ========== Error Asymmetry ==========
      {
        const ml = 42, mr = 10, mt = 14, mb = 22;
        const ox = gapX + ml,
          oy = botY + mt,
          ow = rightW - ml - mr,
          oh = botH - mt - mb;

        ctx.fillStyle = "rgba(6, 6, 16, 0.8)";
        ctx.fillRect(ox, oy, ow, oh);

        const logMin = -6,
          logMax = -1,
          decades = logMax - logMin;
        const nbMin = 1,
          nbMax = 10;
        const toErrX = (nb: number) =>
          ox + ((nb - nbMin) / (nbMax - nbMin)) * ow;
        const toErrY = (rate: number) => {
          const lr = Math.log10(Math.max(1e-7, rate));
          return oy + oh - ((lr - logMin) / decades) * oh;
        };

        ctx.strokeStyle = "rgba(100, 100, 120, 0.12)";
        ctx.lineWidth = 0.5;
        for (let d = logMin; d <= logMax; d++) {
          const gy = oy + oh - ((d - logMin) / decades) * oh;
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + ow, gy);
          ctx.stroke();
        }
        for (let i = nbMin; i <= nbMax; i++) {
          const gx = toErrX(i);
          ctx.beginPath();
          ctx.moveTo(gx, oy);
          ctx.lineTo(gx, oy + oh);
          ctx.stroke();
        }

        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, ow, oh);
        ctx.clip();

        ctx.strokeStyle = "#ffb300";
        ctx.lineWidth = 2;
        ctx.shadowColor = "rgba(255, 179, 0, 0.3)";
        ctx.shadowBlur = 3;
        ctx.beginPath();
        for (let i = 0; i <= 120; i++) {
          const nb = nbMin + ((nbMax - nbMin) * i) / 120;
          const rate = 0.008 * nb + 0.005;
          const x = toErrX(nb),
            y = toErrY(rate);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        ctx.strokeStyle = "#00e676";
        ctx.lineWidth = 2;
        ctx.shadowColor = "rgba(0, 230, 118, 0.3)";
        ctx.shadowBlur = 3;
        ctx.beginPath();
        for (let i = 0; i <= 120; i++) {
          const nb = nbMin + ((nbMax - nbMin) * i) / 120;
          const rate = 0.5 * Math.exp(-1.5 * nb);
          const x = toErrX(nb),
            y = toErrY(rate);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        const opX = toErrX(NBAR);

        ctx.beginPath();
        ctx.arc(opX, toErrY(0.008 * NBAR + 0.005), 5, 0, Math.PI * 2);
        ctx.strokeStyle = "#ffb300";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = "rgba(255, 179, 0, 0.25)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(opX, toErrY(0.5 * Math.exp(-1.5 * NBAR)), 5, 0, Math.PI * 2);
        ctx.strokeStyle = "#00e676";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = "rgba(0, 230, 118, 0.25)";
        ctx.fill();

        ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(opX, oy);
        ctx.lineTo(opX, oy + oh);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.restore();

        ctx.fillStyle = "rgba(220, 200, 160, 0.85)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left";
        ctx.fillText("Error Asymmetry", gapX + 4, botY + 11);

        ctx.fillStyle = "rgba(200, 180, 140, 0.45)";
        ctx.font = "8px monospace";
        ctx.textAlign = "center";
        ctx.fillText(
          "n\u0304 (mean photon number)",
          ox + ow / 2,
          oy + oh + 18,
        );

        ctx.save();
        ctx.translate(gapX + 10, oy + oh / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText("Error rate", 0, 0);
        ctx.restore();

        ctx.font = "7px monospace";
        ctx.fillStyle = "rgba(200, 180, 140, 0.4)";
        ctx.textAlign = "right";
        for (let d = logMin; d <= logMax; d++) {
          const fy = oy + oh - ((d - logMin) / decades) * oh;
          ctx.fillText(
            `10\u207B${SUP[Math.abs(d)]}`,
            ox - 3,
            fy + 3,
          );
        }

        ctx.textAlign = "center";
        for (let nb = nbMin; nb <= nbMax; nb++) {
          ctx.fillText(`${nb}`, toErrX(nb), oy + oh + 9);
        }

        ctx.font = "8px monospace";
        ctx.textAlign = "left";
        ctx.strokeStyle = "#ffb300";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(ox + ow - 84, oy + 9);
        ctx.lineTo(ox + ow - 72, oy + 9);
        ctx.stroke();
        ctx.fillStyle = "#ffb300";
        ctx.fillText("Bit-flip", ox + ow - 68, oy + 12);

        ctx.strokeStyle = "#00e676";
        ctx.beginPath();
        ctx.moveTo(ox + ow - 84, oy + 20);
        ctx.lineTo(ox + ow - 72, oy + 20);
        ctx.stroke();
        ctx.fillStyle = "#00e676";
        ctx.fillText("Phase-flip", ox + ow - 68, oy + 23);
      }

      if (frameRef.current % 30 === 0) {
        setFidelity(98.8 + Math.random() * 0.6);
      }

      animRef.current = requestAnimationFrame(render);
    };

    animRef.current = requestAnimationFrame(render);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [isStreaming]);

  return (
    <Panel title="Cavity State Readout" synthetic actions={<LearnButton topic="cat_qubit" />}>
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
            <span className="text-[10px] uppercase">
              n&#x0304;:
            </span>
            <span className="font-mono text-[var(--accent)]">{NBAR}</span>
          </div>

          <div className="flex items-center gap-1.5 text-[var(--muted)]">
            <span className="text-[10px] uppercase">Cavity Q:</span>
            <span className="font-mono text-[var(--text)]">
              {(CAVITY_Q / 1e6).toFixed(1)}M
            </span>
          </div>

          <div className="flex items-center gap-1.5 ml-auto">
            <span className="text-[10px] uppercase text-[var(--muted)]">
              Disc. Fidelity:
            </span>
            <span className="font-mono text-[var(--accent)]">
              {fidelity.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(CavityReadoutView);
