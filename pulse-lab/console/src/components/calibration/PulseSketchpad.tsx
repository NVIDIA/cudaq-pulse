import { useState, useMemo, useCallback, useRef, useEffect } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { generateEnvelope, applyWindow, calculateMetrics, simulateFidelity, type PulseShape, type WindowFunction, type PulseParams, type CharacterizationMetrics, type FidelityResult } from "../../utils/pulseShapes";
import { getCssVar } from "../../utils/themeColors";

/**
 * Interactive pulse shape sketching tool with metrics.
 *
 * @returns Pulse sketchpad panel.
 */
const PulseSketchpad = () => {
  const qpuModel = useExperimentStore((state) => state.qpuModel);
  const numQubits = qpuModel?.num_qubits ?? 4;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const spectrumCanvasRef = useRef<HTMLCanvasElement>(null);
  const [resizeKey, setResizeKey] = useState(0);

  const [params, setParams] = useState<PulseParams>({
    shape: "gaussian",
    duration: 100,
    amplitude: 0.8,
    sigma: 20,
    beta: 0.4,
    frequency: 0,
    phase: 0,
    riseTime: 20,
    window: "none",
    flatFraction: 0.5,
  });

  const [selectedQubits, setSelectedQubits] = useState<Set<number>>(new Set([0]));
  const [showQ, setShowQ] = useState(true);
  const [showSpectrum, setShowSpectrum] = useState(false);
  const [showCarrier, setShowCarrier] = useState(false);

  const sampleRateGHz = qpuModel?.sample_rate_ghz ?? 2.0;

  const { envelopeI, envelopeQ, metrics, spectrumData } = useMemo(() => {
    const raw = generateEnvelope(params);
    const windowedI = applyWindow(raw.i, params.window);
    const windowedQ = applyWindow(raw.q, params.window);
    const met = calculateMetrics(windowedI, windowedQ, sampleRateGHz);

    // FFT for spectrum
    const N = windowedI.length;
    const specData: { freq: number; power: number }[] = [];
    for (let k = 0; k < N / 2; k++) {
      let realSum = 0, imagSum = 0;
      for (let n = 0; n < N; n++) {
        const angle = (-2 * Math.PI * k * n) / N;
        realSum += windowedI[n] * Math.cos(angle);
        imagSum += windowedI[n] * Math.sin(angle);
      }
      const power = Math.sqrt(realSum * realSum + imagSum * imagSum) / N;
      const freq = (k * sampleRateGHz * 1000) / N;
      specData.push({ freq, power });
    }

    return { envelopeI: windowedI, envelopeQ: windowedQ, metrics: met, spectrumData: specData };
  }, [params, sampleRateGHz]);

  // Draw main envelope
  const drawEnvelope = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 15, bottom: 25, left: 45, right: 15 };
    const plotWidth = width - padding.left - padding.right;
    const plotHeight = height - padding.top - padding.bottom;

    // Background
    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 10; i++) {
      const x = padding.left + (i / 10) * plotWidth;
      ctx.beginPath();
      ctx.moveTo(x, padding.top);
      ctx.lineTo(x, height - padding.bottom);
      ctx.stroke();
    }
    for (let i = 0; i <= 4; i++) {
      const y = padding.top + (i / 4) * plotHeight;
      ctx.beginPath();
      ctx.moveTo(padding.left, y);
      ctx.lineTo(width - padding.right, y);
      ctx.stroke();
    }

    // Zero line
    const zeroY = padding.top + plotHeight / 2;
    ctx.strokeStyle = "rgba(255,255,255,0.3)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padding.left, zeroY);
    ctx.lineTo(width - padding.right, zeroY);
    ctx.stroke();

    const maxVal = Math.max(1, Math.max(...envelopeI.map(Math.abs)), Math.max(...envelopeQ.map(Math.abs)));
    const scale = (plotHeight / 2) * 0.9 / maxVal;

    // Draw I envelope with fill
    ctx.fillStyle = "rgba(118, 185, 0, 0.2)";
    ctx.beginPath();
    ctx.moveTo(padding.left, zeroY);
    for (let i = 0; i < envelopeI.length; i++) {
      const x = padding.left + (i / (envelopeI.length - 1)) * plotWidth;
      const y = zeroY - envelopeI[i] * scale;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(padding.left + plotWidth, zeroY);
    ctx.closePath();
    ctx.fill();

    // Draw I envelope stroke
    ctx.strokeStyle = "#76b900";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < envelopeI.length; i++) {
      const x = padding.left + (i / (envelopeI.length - 1)) * plotWidth;
      const y = zeroY - envelopeI[i] * scale;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Draw Q envelope if enabled
    if (showQ) {
      ctx.strokeStyle = "#00d4ff";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let hasQ = false;
      for (let i = 0; i < envelopeQ.length; i++) {
        const x = padding.left + (i / (envelopeQ.length - 1)) * plotWidth;
        const y = zeroY - envelopeQ[i] * scale;
        if (envelopeQ[i] !== 0) hasQ = true;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      if (hasQ) ctx.stroke();
      ctx.setLineDash([]);
    }

    // Draw carrier modulated signal if enabled
    if (showCarrier && params.frequency !== 0) {
      ctx.strokeStyle = "rgba(236, 72, 153, 0.6)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < envelopeI.length; i++) {
        const x = padding.left + (i / (envelopeI.length - 1)) * plotWidth;
        const tNs = i / sampleRateGHz;
        const carrier = Math.cos(2 * Math.PI * params.frequency * tNs / 1000 + params.phase);
        const modulated = envelopeI[i] * carrier;
        const y = zeroY - modulated * scale;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Axis labels
    ctx.fillStyle = "#8b949e";
    ctx.font = "11px monospace";
    ctx.textAlign = "center";
    ctx.fillText("0", padding.left, height - 5);
    ctx.fillText(`${(params.duration / sampleRateGHz).toFixed(0)} ns`, width - padding.right, height - 5);
    ctx.fillText(`${(params.duration / sampleRateGHz / 2).toFixed(0)}`, padding.left + plotWidth / 2, height - 5);

    ctx.textAlign = "right";
    ctx.fillText(`${maxVal.toFixed(2)}`, padding.left - 3, padding.top + 8);
    ctx.fillText("0", padding.left - 3, zeroY + 3);
    ctx.fillText(`-${maxVal.toFixed(2)}`, padding.left - 3, height - padding.bottom - 2);

  }, [envelopeI, envelopeQ, showQ, showCarrier, params, sampleRateGHz]);

  // Draw spectrum
  const drawSpectrum = useCallback(() => {
    const canvas = spectrumCanvasRef.current;
    if (!canvas || !showSpectrum) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 15, bottom: 25, left: 45, right: 15 };
    const plotWidth = width - padding.left - padding.right;
    const plotHeight = height - padding.top - padding.bottom;

    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, width, height);

    const maxPower = Math.max(...spectrumData.map(d => d.power));
    const maxFreq = spectrumData[spectrumData.length - 1]?.freq || 1000;

    // Grid
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const x = padding.left + (i / 5) * plotWidth;
      ctx.beginPath();
      ctx.moveTo(x, padding.top);
      ctx.lineTo(x, height - padding.bottom);
      ctx.stroke();
    }

    // Spectrum fill
    ctx.fillStyle = "rgba(118, 185, 0, 0.3)";
    ctx.beginPath();
    ctx.moveTo(padding.left, height - padding.bottom);
    for (let i = 0; i < spectrumData.length; i++) {
      const x = padding.left + (spectrumData[i].freq / maxFreq) * plotWidth;
      const y = height - padding.bottom - (spectrumData[i].power / maxPower) * plotHeight;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(padding.left + plotWidth, height - padding.bottom);
    ctx.closePath();
    ctx.fill();

    // Spectrum line
    ctx.strokeStyle = "#76b900";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < spectrumData.length; i++) {
      const x = padding.left + (spectrumData[i].freq / maxFreq) * plotWidth;
      const y = height - padding.bottom - (spectrumData[i].power / maxPower) * plotHeight;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Labels
    ctx.fillStyle = "#8b949e";
    ctx.font = "11px monospace";
    ctx.textAlign = "center";
    ctx.fillText("0", padding.left, height - 5);
    ctx.fillText(`${maxFreq.toFixed(0)} MHz`, width - padding.right, height - 5);

  }, [spectrumData, showSpectrum]);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setResizeKey((k) => k + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    drawEnvelope();
    drawSpectrum();
  }, [drawEnvelope, drawSpectrum, resizeKey]);

  const fidelityResults = useMemo(() => {
    return Array.from(selectedQubits).map((q) => simulateFidelity(params, q));
  }, [params, selectedQubits]);

  const updateParam = useCallback(<K extends keyof PulseParams>(key: K, value: PulseParams[K]) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  }, []);

  const toggleQubit = useCallback((q: number) => {
    setSelectedQubits((prev) => {
      const next = new Set(prev);
      if (next.has(q)) next.delete(q);
      else next.add(q);
      return next;
    });
  }, []);

  return (
    <Panel title="Pulse Sketchpad" synthetic actions={<LearnButton topic="pulse_shaping" />}>
      <div className="grid grid-cols-12 gap-4">
        {/* Controls */}
        <div className="col-span-12 lg:col-span-4 space-y-3">
          <div>
            <label className="text-xs text-[var(--muted)] block mb-1">Pulse Shape</label>
            <select
              value={params.shape}
              onChange={(e) => updateParam("shape", e.target.value as PulseShape)}
              className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1.5 text-sm"
            >
              <optgroup label="Standard">
                <option value="gaussian">Gaussian</option>
                <option value="drag">DRAG</option>
                <option value="constant">Square</option>
                <option value="cosine">Raised Cosine</option>
                <option value="flattop">Flat-Top</option>
              </optgroup>
              <optgroup label="Advanced">
                <option value="sech">Sech (Hyperbolic)</option>
                <option value="hermite">Hermite-Gaussian</option>
                <option value="slepian">Slepian (DPSS)</option>
                <option value="blackman">Blackman</option>
                <option value="sinc">Windowed Sinc</option>
              </optgroup>
              <optgroup label="Smooth Edges">
                <option value="erf">Error Function</option>
                <option value="softSquare">Soft Square</option>
              </optgroup>
            </select>
          </div>

          <div>
            <label className="text-xs text-[var(--muted)] flex justify-between">
              <span>Duration</span>
              <span className="font-mono">{params.duration} samp ({(params.duration / sampleRateGHz).toFixed(1)} ns)</span>
            </label>
            <input type="range" min={20} max={400} value={params.duration}
              onChange={(e) => updateParam("duration", Number(e.target.value))}
              className="w-full accent-[var(--accent)]" />
          </div>

          <div>
            <label className="text-xs text-[var(--muted)] flex justify-between">
              <span>Amplitude</span>
              <span className="font-mono">{params.amplitude.toFixed(2)}</span>
            </label>
            <input type="range" min={0.05} max={1} step={0.01} value={params.amplitude}
              onChange={(e) => updateParam("amplitude", Number(e.target.value))}
              className="w-full accent-[var(--accent)]" />
          </div>

          {(params.shape === "gaussian" || params.shape === "drag" || params.shape === "sech" || params.shape === "hermite" || params.shape === "sinc") && (
            <div>
              <label className="text-xs text-[var(--muted)] flex justify-between">
                <span>Sigma (σ)</span>
                <span className="font-mono">{params.sigma} samp</span>
              </label>
              <input type="range" min={5} max={params.duration / 2} value={params.sigma}
                onChange={(e) => updateParam("sigma", Number(e.target.value))}
                className="w-full accent-[var(--accent)]" />
            </div>
          )}

          {(params.shape === "drag" || params.shape === "hermite") && (
            <div>
              <label className="text-xs text-[var(--muted)] flex justify-between">
                <span>{params.shape === "drag" ? "DRAG β" : "Q amplitude"}</span>
                <span className="font-mono">{params.beta.toFixed(2)}</span>
              </label>
              <input type="range" min={-1} max={1} step={0.01} value={params.beta}
                onChange={(e) => updateParam("beta", Number(e.target.value))}
                className="w-full accent-[var(--accent)]" />
            </div>
          )}

          {params.shape === "flattop" && (
            <div>
              <label className="text-xs text-[var(--muted)] flex justify-between">
                <span>Flat Fraction</span>
                <span className="font-mono">{(params.flatFraction * 100).toFixed(0)}%</span>
              </label>
              <input type="range" min={0.1} max={0.9} step={0.05} value={params.flatFraction}
                onChange={(e) => updateParam("flatFraction", Number(e.target.value))}
                className="w-full accent-[var(--accent)]" />
            </div>
          )}

          {params.shape === "slepian" && (
            <div>
              <label className="text-xs text-[var(--muted)] flex justify-between">
                <span>Bandwidth Parameter</span>
                <span className="font-mono">{params.flatFraction.toFixed(2)}</span>
              </label>
              <input type="range" min={0.05} max={0.5} step={0.01} value={params.flatFraction}
                onChange={(e) => updateParam("flatFraction", Number(e.target.value))}
                className="w-full accent-[var(--accent)]" />
            </div>
          )}

          {(params.shape === "erf" || params.shape === "softSquare") && (
            <div>
              <label className="text-xs text-[var(--muted)] flex justify-between">
                <span>Rise Time</span>
                <span className="font-mono">{params.riseTime} samp</span>
              </label>
              <input type="range" min={5} max={params.duration / 3} value={params.riseTime}
                onChange={(e) => updateParam("riseTime", Number(e.target.value))}
                className="w-full accent-[var(--accent)]" />
            </div>
          )}

          <div>
            <label className="text-xs text-[var(--muted)] flex justify-between">
              <span>Detuning</span>
              <span className="font-mono">{params.frequency.toFixed(0)} MHz</span>
            </label>
            <input type="range" min={-200} max={200} value={params.frequency}
              onChange={(e) => updateParam("frequency", Number(e.target.value))}
              className="w-full accent-[var(--accent)]" />
          </div>

          <div>
            <label className="text-xs text-[var(--muted)] flex justify-between">
              <span>Phase</span>
              <span className="font-mono">{((params.phase * 180) / Math.PI).toFixed(0)}°</span>
            </label>
            <input type="range" min={0} max={2 * Math.PI} step={0.05} value={params.phase}
              onChange={(e) => updateParam("phase", Number(e.target.value))}
              className="w-full accent-[var(--accent)]" />
          </div>

          <div>
            <label className="text-xs text-[var(--muted)] block mb-1">Window Function</label>
            <select value={params.window}
              onChange={(e) => updateParam("window", e.target.value as WindowFunction)}
              className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1.5 text-sm">
              <option value="none">None</option>
              <option value="hann">Hann</option>
              <option value="hamming">Hamming</option>
              <option value="blackman">Blackman</option>
              <option value="kaiser">Kaiser (α=3)</option>
            </select>
          </div>

          <div className="flex flex-wrap gap-3 pt-2">
            <label className="flex items-center gap-2 text-xs cursor-pointer">
              <input type="checkbox" checked={showQ} onChange={(e) => setShowQ(e.target.checked)}
                className="accent-[var(--accent)]" />
              <span className="text-cyan-400">Show Q</span>
            </label>
            <label className="flex items-center gap-2 text-xs cursor-pointer">
              <input type="checkbox" checked={showCarrier} onChange={(e) => setShowCarrier(e.target.checked)}
                className="accent-[var(--accent)]" />
              <span className="text-pink-400">Show Carrier</span>
            </label>
            <label className="flex items-center gap-2 text-xs cursor-pointer">
              <input type="checkbox" checked={showSpectrum} onChange={(e) => setShowSpectrum(e.target.checked)}
                className="accent-[var(--accent)]" />
              Spectrum
            </label>
          </div>
        </div>

        {/* Visualization */}
        <div className="col-span-12 lg:col-span-5 space-y-3">
          <div>
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs text-[var(--muted)]">Time Domain Envelope</span>
              <div className="flex items-center gap-3 text-[10px]">
                <span className="flex items-center gap-1">
                  <span className="w-3 h-0.5 bg-[#76b900]"></span> I
                </span>
                {showQ && (
                  <span className="flex items-center gap-1">
                    <span className="w-3 h-0.5 border-t border-dashed border-cyan-400"></span>
                    <span className="text-cyan-400">Q</span>
                  </span>
                )}
                {showCarrier && (
                  <span className="flex items-center gap-1">
                    <span className="w-3 h-0.5 bg-pink-400"></span>
                    <span className="text-pink-400">Mod</span>
                  </span>
                )}
              </div>
            </div>
            <canvas ref={canvasRef} className="w-full rounded-lg border border-[var(--border)]" style={{ height: "180px" }} />
          </div>

          {showSpectrum && (
            <div>
              <div className="text-xs text-[var(--muted)] mb-1">Frequency Spectrum</div>
              <canvas ref={spectrumCanvasRef} className="w-full rounded-lg border border-[var(--border)]" style={{ height: "120px" }} />
            </div>
          )}

          {/* Metrics */}
          <div className="grid grid-cols-3 gap-2">
            {[
              { label: "Peak Amp", value: metrics.peakAmplitude.toFixed(3) },
              { label: "Bandwidth", value: `${metrics.bandwidth3dB.toFixed(0)} MHz` },
              { label: "Est. Leakage", value: `${(metrics.leakageEstimate * 100).toFixed(3)}%` },
              { label: "Rise (10-90%)", value: `${metrics.riseTime.toFixed(1)} ns` },
              { label: "Fall (90-10%)", value: `${metrics.fallTime.toFixed(1)} ns` },
              { label: "FWHM", value: `${metrics.effectiveDuration.toFixed(1)} ns` },
            ].map((m) => (
              <div key={m.label} className="bg-[var(--panel)] rounded p-2 border border-[var(--border)]">
                <div className="text-[10px] text-[var(--muted)]">{m.label}</div>
                <div className="text-sm font-mono text-[var(--text)]">{m.value}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Fidelity simulation */}
        <div className="col-span-12 lg:col-span-3 space-y-3">
          <div>
            <div className="text-xs text-[var(--muted)] mb-2">Target Qubits</div>
            <div className="flex flex-wrap gap-1">
              {Array.from({ length: numQubits }, (_, i) => (
                <button key={i} onClick={() => toggleQubit(i)}
                  className={`text-xs px-2 py-1 rounded transition ${
                    selectedQubits.has(i)
                      ? "bg-[var(--accent)] text-black font-bold"
                      : "border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
                  }`}>
                  Q{i}
                </button>
              ))}
            </div>
          </div>

          <div className="text-xs text-[var(--muted)] mb-1">Estimated Gate Fidelity</div>
          <div className="space-y-2">
            {fidelityResults.map((result) => (
              <div key={result.qubit} className="bg-[var(--panel)] rounded p-2 border border-[var(--border)]">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-bold">Q{result.qubit}</span>
                  <span className={`text-xs font-mono font-bold ${
                    result.gateFidelity > 0.995 ? "text-green-400" : result.gateFidelity > 0.99 ? "text-yellow-400" : "text-red-400"
                  }`}>
                    {(result.gateFidelity * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="h-1.5 bg-[var(--bg)] rounded-full overflow-hidden mb-1">
                  <div className="h-full rounded-full transition-all" style={{
                    width: `${result.gateFidelity * 100}%`,
                    backgroundColor: result.gateFidelity > 0.995 ? "#22c55e" : result.gateFidelity > 0.99 ? "#f59e0b" : "#ef4444",
                  }} />
                </div>
                <div className="flex justify-between text-[10px] text-[var(--muted)]">
                  <span>Leak: {(result.leakage * 100).toFixed(3)}%</span>
                  <span>Phase: {(result.phaseError * 1000).toFixed(2)} mrad</span>
                </div>
              </div>
            ))}
          </div>

          {selectedQubits.size === 0 && (
            <div className="text-xs text-[var(--muted)] text-center py-4 border border-dashed border-[var(--border)] rounded">
              Select qubits to simulate
            </div>
          )}

          <button className="w-full px-3 py-2 rounded bg-[var(--accent)] text-black font-semibold text-xs hover:opacity-90">
            Apply to Schedule
          </button>
        </div>
      </div>
    </Panel>
  );
};

export default PulseSketchpad;
