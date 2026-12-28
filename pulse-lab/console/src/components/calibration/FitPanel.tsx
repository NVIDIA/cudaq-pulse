import { useState, useMemo, useCallback, useRef, useEffect } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { SYNTHETIC_CALIBRATION_CURVES } from "../../data/realDataSnapshots";
import { EXP_T1_DECAY, EXP_RAMSEY, EXP_RABI, EXP_SPECTROSCOPY } from "../../data/experimentData";

type FitModel =
  | "exponential_decay"
  | "damped_sinusoid"
  | "lorentzian"
  | "gaussian"
  | "linear"
  | "polynomial"
  | "rabi"
  | "ramsey"
  | "custom";

interface FitResult {
  model: FitModel;
  params: Record<string, number>;
  uncertainties: Record<string, number>;
  rSquared: number;
  chi2: number;
  residuals: number[];
}

interface FitModelDef {
  name: string;
  equation: string;
  params: string[];
  defaults: number[];
  description: string;
}

const FIT_MODELS: Record<FitModel, FitModelDef> = {
  exponential_decay: {
    name: "Exponential Decay",
    equation: "A × exp(-t/τ) + C",
    params: ["A", "τ", "C"],
    defaults: [1.0, 50.0, 0.0],
    description: "T1 relaxation measurement",
  },
  damped_sinusoid: {
    name: "Damped Sinusoid",
    equation: "A × exp(-t/τ) × cos(2πft + φ) + C",
    params: ["A", "τ", "f", "φ", "C"],
    defaults: [1.0, 40.0, 0.01, 0.0, 0.5],
    description: "Ramsey/T2* measurement",
  },
  lorentzian: {
    name: "Lorentzian",
    equation: "A / (1 + ((x-x₀)/γ)²) + C",
    params: ["A", "x₀", "γ", "C"],
    defaults: [1.0, 5.0, 0.1, 0.0],
    description: "Spectroscopy resonance",
  },
  gaussian: {
    name: "Gaussian",
    equation: "A × exp(-(x-μ)²/(2σ²)) + C",
    params: ["A", "μ", "σ", "C"],
    defaults: [1.0, 0.0, 1.0, 0.0],
    description: "General peak fitting",
  },
  linear: {
    name: "Linear",
    equation: "m × x + b",
    params: ["m", "b"],
    defaults: [1.0, 0.0],
    description: "Linear trend",
  },
  polynomial: {
    name: "Polynomial (3rd order)",
    equation: "a₀ + a₁x + a₂x² + a₃x³",
    params: ["a₀", "a₁", "a₂", "a₃"],
    defaults: [0.0, 1.0, 0.0, 0.0],
    description: "Polynomial approximation",
  },
  rabi: {
    name: "Rabi Oscillation",
    equation: "A × sin²(πt/(2*T_π)) + C",
    params: ["A", "T_π", "C"],
    defaults: [1.0, 42.0, 0.0],
    description: "π-pulse calibration",
  },
  ramsey: {
    name: "Ramsey Fringe",
    equation: "A × exp(-t/T₂*) × cos(2πΔft) + C",
    params: ["A", "T₂*", "Δf", "C"],
    defaults: [0.5, 35.0, 0.005, 0.5],
    description: "Detuning measurement",
  },
  custom: {
    name: "Custom Equation",
    equation: "y = f(x)",
    params: [],
    defaults: [],
    description: "User-defined equation",
  },
};

const EXP_CURVE_MAP: Record<string, { x: number[]; y: number[] } | undefined> = {
  exponential_decay: EXP_T1_DECAY,
  damped_sinusoid: EXP_RAMSEY,
  rabi: EXP_RABI,
  lorentzian: EXP_SPECTROSCOPY,
};

const SYNTHETIC_CURVE_MAP: Record<string, string> = {
  exponential_decay: "t1",
  ramsey: "t2_ramsey",
  rabi: "rabi",
};

const generateMockData = (model: FitModel, numPoints: number = 50): { x: number[]; y: number[]; yFit: number[] } => {
  const expCurve = EXP_CURVE_MAP[model];
  if (expCurve && expCurve.x.length > 0) {
    const x = expCurve.x;
    const y = expCurve.y;
    const yFit = y.map((v, i) => {
      if (i === 0 || i === y.length - 1) return v;
      return (y[i - 1] + v + y[i + 1]) / 3;
    });
    return { x, y, yFit };
  }

  const demoKey = SYNTHETIC_CURVE_MAP[model];
  if (demoKey && SYNTHETIC_CALIBRATION_CURVES[demoKey]) {
    const demo = SYNTHETIC_CALIBRATION_CURVES[demoKey];
    const x = demo.x;
    const y = demo.y;
    const yFit = demo.y.map((v, i) => {
      if (i === 0 || i === y.length - 1) return v;
      return (y[i - 1] + v + y[i + 1]) / 3;
    });
    return { x, y, yFit };
  }

  const x: number[] = [];
  const y: number[] = [];
  const yFit: number[] = [];

  for (let i = 0; i < numPoints; i++) {
    const xi = i * 4;
    x.push(xi);

    let yi: number;
    let yiFit: number;
    const noise = (Math.random() - 0.5) * 0.08;

    switch (model) {
      case "damped_sinusoid":
        yiFit = Math.exp(-xi / 35) * Math.cos(2 * Math.PI * xi * 0.02) * 0.5 + 0.5;
        yi = yiFit + noise;
        break;
      case "lorentzian":
        yiFit = 1 / (1 + Math.pow((xi - 100) / 20, 2));
        yi = yiFit + noise;
        break;
      default:
        yiFit = Math.exp(-xi / 50);
        yi = yiFit + noise;
    }

    y.push(Math.max(0, Math.min(1, yi)));
    yFit.push(yiFit);
  }

  return { x, y, yFit };
};

// Mock fit function
const performFit = (model: FitModel): FitResult => {
  const modelDef = FIT_MODELS[model];
  const params: Record<string, number> = {};
  const uncertainties: Record<string, number> = {};

  modelDef.params.forEach((p, i) => {
    const baseVal = modelDef.defaults[i];
    params[p] = baseVal * (0.9 + Math.random() * 0.2);
    uncertainties[p] = baseVal * (0.01 + Math.random() * 0.05);
  });

  return {
    model,
    params,
    uncertainties,
    rSquared: 0.95 + Math.random() * 0.049,
    chi2: 0.8 + Math.random() * 0.4,
    residuals: Array.from({ length: 50 }, () => (Math.random() - 0.5) * 0.1),
  };
};

/**
 * Fit configuration and results panel for calibration data.
 *
 * @returns Fit panel UI.
 */
const FitPanel = () => {
  const [selectedModel, setSelectedModel] = useState<FitModel>("exponential_decay");
  const [fitResult, setFitResult] = useState<FitResult | null>(null);
  const [isAutoFit, setIsAutoFit] = useState(true);
  const [showResiduals, setShowResiduals] = useState(false);
  const [customEquation, setCustomEquation] = useState("A * exp(-x/tau) + C");
  const [paramBounds, setParamBounds] = useState<Record<string, [number, number]>>({});
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const residualCanvasRef = useRef<HTMLCanvasElement>(null);
  const [resizeKey, setResizeKey] = useState(0);

  const modelDef = FIT_MODELS[selectedModel];
  const { x, y, yFit } = useMemo(() => generateMockData(selectedModel), [selectedModel]);

  const runFit = useCallback(() => {
    const result = performFit(selectedModel);
    setFitResult(result);
  }, [selectedModel]);

  // Auto-fit when model changes
  useEffect(() => {
    if (isAutoFit) {
      runFit();
    }
  }, [selectedModel, isAutoFit, runFit]);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setResizeKey((k) => k + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Draw main plot
  useEffect(() => {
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
    const padding = { top: 10, bottom: 25, left: 35, right: 10 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    // Background
    ctx.fillStyle = "var(--panel)";
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = "rgba(128, 128, 128, 0.2)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const yPos = padding.top + (i / 5) * plotH;
      ctx.beginPath();
      ctx.moveTo(padding.left, yPos);
      ctx.lineTo(width - padding.right, yPos);
      ctx.stroke();
    }

    // Data points
    ctx.fillStyle = "#60a5fa";
    const xMax = Math.max(...x);
    const yMax = 1.1;

    x.forEach((xi, i) => {
      const px = padding.left + (xi / xMax) * plotW;
      const py = padding.top + (1 - y[i] / yMax) * plotH;
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
    });

    // Fit line
    if (fitResult) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      x.forEach((xi, i) => {
        const px = padding.left + (xi / xMax) * plotW;
        const py = padding.top + (1 - yFit[i] / yMax) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // Axes labels
    ctx.fillStyle = "#9ca3af";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Time (ns)", width / 2, height - 5);

    ctx.save();
    ctx.translate(10, height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Signal", 0, 0);
    ctx.restore();

    // Y-axis ticks
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) {
      const val = (1 - i / 5) * yMax;
      const yPos = padding.top + (i / 5) * plotH;
      ctx.fillText(val.toFixed(1), padding.left - 5, yPos + 3);
    }
  }, [x, y, yFit, fitResult, resizeKey]);

  // Draw residuals
  useEffect(() => {
    if (!showResiduals || !fitResult) return;

    const canvas = residualCanvasRef.current;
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
    const padding = { top: 5, bottom: 15, left: 35, right: 10 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    // Background
    ctx.fillStyle = "var(--panel)";
    ctx.fillRect(0, 0, width, height);

    // Zero line
    ctx.strokeStyle = "#6b7280";
    ctx.lineWidth = 1;
    const zeroY = padding.top + plotH / 2;
    ctx.beginPath();
    ctx.moveTo(padding.left, zeroY);
    ctx.lineTo(width - padding.right, zeroY);
    ctx.stroke();

    // Residual points
    ctx.fillStyle = "#f97316";
    const maxResidual = 0.15;

    fitResult.residuals.forEach((r, i) => {
      const px = padding.left + (i / fitResult.residuals.length) * plotW;
      const py = padding.top + (0.5 - r / (2 * maxResidual)) * plotH;
      ctx.beginPath();
      ctx.arc(px, py, 2, 0, Math.PI * 2);
      ctx.fill();
    });
  }, [showResiduals, fitResult, resizeKey]);

  return (
    <Panel title="Curve Fitting" synthetic actions={<LearnButton topic="fidelity" />}>
      <div className="space-y-3 text-xs">
        {/* Model selection */}
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[var(--muted)] text-[10px] block mb-1">Fit Model</label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value as FitModel)}
              className="w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5"
            >
              {Object.entries(FIT_MODELS).map(([key, def]) => (
                <option key={key} value={key}>{def.name}</option>
              ))}
            </select>
          </div>
          <div className="flex items-end gap-2">
            <button
              onClick={runFit}
              className="flex-1 rounded-md bg-[var(--accent)] px-3 py-1.5 text-black font-bold"
            >
              Fit
            </button>
            <label className="flex items-center gap-1 text-[10px] text-[var(--muted)]">
              <input
                type="checkbox"
                checked={isAutoFit}
                onChange={(e) => setIsAutoFit(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              Auto
            </label>
          </div>
        </div>

        {/* Equation display */}
        <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] p-2">
          <div className="text-[10px] text-[var(--muted)] mb-1">Equation</div>
          {selectedModel === "custom" ? (
            <input
              type="text"
              value={customEquation}
              onChange={(e) => setCustomEquation(e.target.value)}
              className="w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 font-mono text-[var(--text)]"
              placeholder="A * exp(-x/tau) + C"
            />
          ) : (
            <div className="font-mono text-[var(--accent)]">{modelDef.equation}</div>
          )}
          <div className="text-[10px] text-[var(--muted)] mt-1">{modelDef.description}</div>
        </div>

        {/* Plot */}
        <div className="rounded-md border border-[var(--border)] overflow-hidden">
          <canvas
            ref={canvasRef}
            className="w-full bg-[var(--bg)]"
            style={{ height: "140px" }}
          />
        </div>

        {/* Residuals toggle */}
        <label className="flex items-center gap-2 text-[var(--muted)] cursor-pointer">
          <input
            type="checkbox"
            checked={showResiduals}
            onChange={(e) => setShowResiduals(e.target.checked)}
            className="accent-[var(--accent)]"
          />
          Show residuals
        </label>

        {showResiduals && (
          <div className="rounded-md border border-[var(--border)] overflow-hidden">
            <canvas
              ref={residualCanvasRef}
              className="w-full bg-[var(--bg)]"
              style={{ height: "60px" }}
            />
          </div>
        )}

        {/* Fit results */}
        {fitResult && (
          <div className="rounded-md border border-[var(--border)] p-3 space-y-2">
            <div className="flex items-center justify-between">
              <div className="text-[var(--text)] font-semibold">Fit Results</div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] text-[var(--muted)]">R² =</span>
                <span className={`font-mono ${fitResult.rSquared > 0.98 ? "text-green-400" : fitResult.rSquared > 0.95 ? "text-yellow-400" : "text-red-400"}`}>
                  {fitResult.rSquared.toFixed(4)}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {Object.entries(fitResult.params).map(([param, value]) => (
                <div key={param} className="bg-[var(--bg)] rounded p-2">
                  <div className="text-[10px] text-[var(--muted)]">{param}</div>
                  <div className="font-mono text-[var(--text)]">
                    {value.toFixed(4)}
                    <span className="text-[10px] text-[var(--muted)] ml-1">
                      ± {fitResult.uncertainties[param]?.toFixed(4)}
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <div className="flex items-center justify-between text-[10px] text-[var(--muted)]">
              <span>χ² = {fitResult.chi2.toFixed(3)}</span>
              <span>DOF = {50 - Object.keys(fitResult.params).length}</span>
            </div>
          </div>
        )}

        {/* Parameter bounds (collapsible) */}
        <details className="rounded-md border border-[var(--border)]">
          <summary className="px-3 py-2 cursor-pointer text-[var(--muted)] hover:text-[var(--text)]">
            Parameter Bounds
          </summary>
          <div className="px-3 pb-3 space-y-2">
            {modelDef.params.map((param, i) => (
              <div key={param} className="grid grid-cols-3 gap-2 items-center">
                <span className="text-[var(--muted)]">{param}</span>
                <input
                  type="number"
                  placeholder="Min"
                  className="rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-center"
                  onChange={(e) => setParamBounds(prev => ({
                    ...prev,
                    [param]: [Number(e.target.value), prev[param]?.[1] ?? Infinity]
                  }))}
                />
                <input
                  type="number"
                  placeholder="Max"
                  className="rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-center"
                  onChange={(e) => setParamBounds(prev => ({
                    ...prev,
                    [param]: [prev[param]?.[0] ?? -Infinity, Number(e.target.value)]
                  }))}
                />
              </div>
            ))}
          </div>
        </details>

        {/* Actions */}
        <div className="flex gap-2">
          <button className="flex-1 rounded-md bg-[var(--accent)]/20 px-3 py-2 text-[var(--accent)] hover:bg-[var(--accent)]/30">
            Save to Calibration DB
          </button>
          <button className="rounded-md border border-[var(--border)] px-3 py-2 text-[var(--muted)] hover:text-[var(--text)]">
            Export
          </button>
        </div>
      </div>
    </Panel>
  );
};

export default FitPanel;
