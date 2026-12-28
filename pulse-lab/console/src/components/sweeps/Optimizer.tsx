import { useState, useEffect, useRef, useCallback } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { EXP_OPTIMIZATION } from "../../data/experimentData";

type OptimizerMethod =
  | "nelder_mead"
  | "gradient_descent"
  | "bfgs"
  | "powell"
  | "cma_es"
  | "bayesian"
  | "grid_search";

type OptimizerStatus = "idle" | "running" | "converged" | "max_iter" | "error";

interface Parameter {
  name: string;
  min: number;
  max: number;
  current: number;
  optimal?: number;
}

interface OptimizationResult {
  iteration: number;
  cost: number;
  params: Record<string, number>;
}

interface OptimizerConfig {
  name: string;
  description: string;
  supportsConstraints: boolean;
  supportsGradient: boolean;
  hyperparams: { name: string; default: number; description: string }[];
}

const OPTIMIZERS: Record<OptimizerMethod, OptimizerConfig> = {
  nelder_mead: {
    name: "Nelder-Mead",
    description: "Simplex method, derivative-free. Good for noisy cost functions.",
    supportsConstraints: false,
    supportsGradient: false,
    hyperparams: [
      { name: "alpha", default: 1.0, description: "Reflection coefficient" },
      { name: "gamma", default: 2.0, description: "Expansion coefficient" },
      { name: "rho", default: 0.5, description: "Contraction coefficient" },
    ],
  },
  gradient_descent: {
    name: "Gradient Descent",
    description: "First-order optimization using gradients.",
    supportsConstraints: false,
    supportsGradient: true,
    hyperparams: [
      { name: "learning_rate", default: 0.01, description: "Step size" },
      { name: "momentum", default: 0.9, description: "Momentum factor" },
    ],
  },
  bfgs: {
    name: "BFGS",
    description: "Quasi-Newton method. Fast convergence for smooth functions.",
    supportsConstraints: false,
    supportsGradient: true,
    hyperparams: [
      { name: "gtol", default: 1e-5, description: "Gradient tolerance" },
    ],
  },
  powell: {
    name: "Powell",
    description: "Direction set method. No gradients required.",
    supportsConstraints: false,
    supportsGradient: false,
    hyperparams: [
      { name: "ftol", default: 1e-4, description: "Function tolerance" },
    ],
  },
  cma_es: {
    name: "CMA-ES",
    description: "Covariance Matrix Adaptation. Robust for non-convex problems.",
    supportsConstraints: true,
    supportsGradient: false,
    hyperparams: [
      { name: "sigma", default: 0.5, description: "Initial step size" },
      { name: "popsize", default: 10, description: "Population size" },
    ],
  },
  bayesian: {
    name: "Bayesian Optimization",
    description: "Gaussian process surrogate. Efficient for expensive evaluations.",
    supportsConstraints: true,
    supportsGradient: false,
    hyperparams: [
      { name: "n_initial", default: 5, description: "Initial random samples" },
      { name: "acquisition", default: 0, description: "0=EI, 1=UCB, 2=PI" },
    ],
  },
  grid_search: {
    name: "Grid Search",
    description: "Exhaustive search over parameter grid. Baseline comparison.",
    supportsConstraints: true,
    supportsGradient: false,
    hyperparams: [
      { name: "points_per_dim", default: 10, description: "Grid points per dimension" },
    ],
  },
};

/**
 * Optimization panel for sweep results and suggested parameter updates.
 *
 * @returns Optimizer panel.
 */
const Optimizer = () => {
  const [method, setMethod] = useState<OptimizerMethod>("nelder_mead");
  const [status, setStatus] = useState<OptimizerStatus>("idle");
  const [parameters, setParameters] = useState<Parameter[]>([
    { name: "Amplitude", min: 0, max: 1, current: 0.5 },
    { name: "Frequency", min: 4.8, max: 5.2, current: 5.0 },
    { name: "Phase", min: -3.14, max: 3.14, current: 0 },
  ]);
  const [maxIterations, setMaxIterations] = useState(100);
  const [tolerance, setTolerance] = useState(1e-6);
  const [history, setHistory] = useState<OptimizationResult[]>([]);
  const [hyperparams, setHyperparams] = useState<Record<string, number>>({});

  const canvasRef = useRef<HTMLCanvasElement>(null);

  const config = OPTIMIZERS[method];

  // Initialize hyperparams when method changes
  useEffect(() => {
    const defaults: Record<string, number> = {};
    config.hyperparams.forEach(h => {
      defaults[h.name] = h.default;
    });
    setHyperparams(defaults);
  }, [method, config.hyperparams]);

  // Mock cost function (Rosenbrock-like)
  const costFunction = useCallback((params: Record<string, number>): number => {
    const a = params.Amplitude ?? 0.5;
    const f = params.Frequency ?? 5.0;
    const p = params.Phase ?? 0;

    // Target: a=0.8, f=5.05, p=0.5
    const cost = Math.pow(0.8 - a, 2) + 10 * Math.pow(5.05 - f, 2) + Math.pow(0.5 - p, 2);
    return cost + (Math.random() - 0.5) * 0.001; // Add noise
  }, []);

  // Run optimization step
  const runOptimization = useCallback(() => {
    if (status !== "running") return;

    setHistory(prev => {
      const iteration = prev.length;
      if (iteration >= maxIterations) {
        setStatus("max_iter");
        return prev;
      }

      // Mock optimization step (gradient descent-like behavior)
      const currentParams: Record<string, number> = {};
      parameters.forEach(p => {
        currentParams[p.name] = p.current;
      });

      const currentCost = costFunction(currentParams);

      // Check convergence
      if (prev.length > 0 && Math.abs(currentCost - prev[prev.length - 1].cost) < tolerance) {
        setStatus("converged");
        // Set optimal values
        setParameters(params => params.map(p => ({
          ...p,
          optimal: currentParams[p.name],
        })));
        return prev;
      }

      // Update parameters (mock gradient step)
      const lr = 0.05;
      setParameters(params => params.map(p => {
        const target = p.name === "Amplitude" ? 0.8 : p.name === "Frequency" ? 5.05 : 0.5;
        const grad = 2 * (p.current - target);
        const newVal = p.current - lr * grad + (Math.random() - 0.5) * 0.01;
        return {
          ...p,
          current: Math.max(p.min, Math.min(p.max, newVal)),
        };
      }));

      return [...prev, { iteration, cost: currentCost, params: currentParams }];
    });
  }, [status, parameters, maxIterations, tolerance, costFunction]);

  const runOptimizationRef = useRef(runOptimization);
  runOptimizationRef.current = runOptimization;

  useEffect(() => {
    if (status !== "running") return;

    const interval = setInterval(() => {
      runOptimizationRef.current();
    }, 16);

    return () => clearInterval(interval);
  }, [status]);

  // Draw cost history
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || history.length === 0) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 15, bottom: 25, left: 50, right: 10 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    // Background
    const rootStyles = getComputedStyle(document.documentElement);
    ctx.fillStyle = rootStyles.getPropertyValue("--panel").trim() || "#0f1115";
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = "rgba(128, 128, 128, 0.2)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padding.top + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padding.left, y);
      ctx.lineTo(width - padding.right, y);
      ctx.stroke();
    }

    // Data
    const costs = history.map(h => h.cost);
    const minCost = Math.min(...costs);
    const maxCost = Math.max(...costs);
    const costRange = maxCost - minCost || 1;

    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((h, i) => {
      const x = padding.left + (i / Math.max(1, history.length - 1)) * plotW;
      const y = padding.top + (1 - (h.cost - minCost) / costRange) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Best point
    const bestIdx = costs.indexOf(minCost);
    const bestX = padding.left + (bestIdx / Math.max(1, history.length - 1)) * plotW;
    const bestY = padding.top + plotH;
    ctx.fillStyle = "#f97316";
    ctx.beginPath();
    ctx.arc(bestX, bestY, 5, 0, Math.PI * 2);
    ctx.fill();

    // Labels
    ctx.fillStyle = "#9ca3af";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Iteration", width / 2, height - 5);

    ctx.save();
    ctx.translate(12, height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Cost", 0, 0);
    ctx.restore();

    // Y-axis values
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    ctx.fillText(maxCost.toExponential(2), padding.left - 5, padding.top + 3);
    ctx.fillText(minCost.toExponential(2), padding.left - 5, height - padding.bottom);

  }, [history]);

  const startOptimization = () => {
    const seed: OptimizationResult[] = EXP_OPTIMIZATION.history.map((step) => ({
      iteration: step.iteration,
      cost: step.cost,
      params: {
        Amplitude: step.params[0],
        Frequency: step.params[1],
        Phase: step.params[2],
      },
    }));
    setHistory(seed);
    setStatus("running");
    setParameters(params => params.map(p => ({ ...p, optimal: undefined })));
  };

  const stopOptimization = () => {
    setStatus("idle");
  };

  const resetOptimization = () => {
    stopOptimization();
    setHistory([]);
    setParameters(params => params.map(p => ({
      ...p,
      current: (p.min + p.max) / 2,
      optimal: undefined,
    })));
  };

  const addParameter = () => {
    setParameters(prev => [
      ...prev,
      { name: `Param ${prev.length + 1}`, min: 0, max: 1, current: 0.5 },
    ]);
  };

  const removeParameter = (idx: number) => {
    setParameters(prev => prev.filter((_, i) => i !== idx));
  };

  const statusColor = {
    idle: "text-gray-400",
    running: "text-green-400",
    converged: "text-blue-400",
    max_iter: "text-yellow-400",
    error: "text-red-400",
  }[status];

  return (
    <Panel title="Optimizer" synthetic actions={<LearnButton topic="cost_function" />}>
      <div className="space-y-3 text-xs">
        {/* Method selection */}
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[10px] text-[var(--muted)] block mb-1">Method</label>
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value as OptimizerMethod)}
              disabled={status === "running"}
              className="w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5"
            >
              {Object.entries(OPTIMIZERS).map(([key, cfg]) => (
                <option key={key} value={key}>{cfg.name}</option>
              ))}
            </select>
          </div>
          <div className="flex items-end gap-2">
            <div className="flex-1">
              <label className="text-[10px] text-[var(--muted)] block mb-1">Max Iter</label>
              <input
                type="number"
                value={maxIterations}
                onChange={(e) => setMaxIterations(Number(e.target.value))}
                disabled={status === "running"}
                className="w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5"
              />
            </div>
          </div>
        </div>

        {/* Method description */}
        <div className="text-[10px] text-[var(--muted)] p-2 rounded bg-[var(--bg)]">
          {config.description}
          <div className="flex gap-2 mt-1">
            {config.supportsConstraints && (
              <span className="px-1.5 py-0.5 rounded bg-green-500/20 text-green-400">Constraints</span>
            )}
            {config.supportsGradient && (
              <span className="px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-400">Gradient</span>
            )}
          </div>
        </div>

        {/* Hyperparameters */}
        {config.hyperparams.length > 0 && (
          <details className="rounded border border-[var(--border)]">
            <summary className="px-2 py-1.5 cursor-pointer text-[var(--muted)] hover:text-[var(--text)]">
              Hyperparameters
            </summary>
            <div className="px-2 pb-2 space-y-2">
              {config.hyperparams.map(h => (
                <div key={h.name} className="flex items-center gap-2">
                  <span className="text-[var(--muted)] w-24" title={h.description}>{h.name}</span>
                  <input
                    type="number"
                    step="any"
                    value={hyperparams[h.name] ?? h.default}
                    onChange={(e) => setHyperparams(prev => ({ ...prev, [h.name]: Number(e.target.value) }))}
                    disabled={status === "running"}
                    className="flex-1 rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
                  />
                </div>
              ))}
            </div>
          </details>
        )}

        {/* Parameters */}
        <div className="rounded border border-[var(--border)] p-2">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[var(--text)] font-semibold">Parameters</span>
            <button
              onClick={addParameter}
              disabled={status === "running"}
              className="text-[10px] px-2 py-0.5 rounded border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
            >
              <span aria-hidden="true">+ </span>Add parameter
            </button>
          </div>
          <div className="space-y-2">
            {parameters.map((param, idx) => (
              <div key={idx} className="grid grid-cols-[1fr,auto,auto,auto,auto] gap-2 items-center">
                <input
                  type="text"
                  value={param.name}
                  onChange={(e) => setParameters(prev => prev.map((p, i) =>
                    i === idx ? { ...p, name: e.target.value } : p
                  ))}
                  disabled={status === "running"}
                  className="rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
                />
                <input
                  type="number"
                  step="any"
                  value={param.min}
                  onChange={(e) => setParameters(prev => prev.map((p, i) =>
                    i === idx ? { ...p, min: Number(e.target.value) } : p
                  ))}
                  disabled={status === "running"}
                  className="w-16 rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-center"
                  title="Min"
                />
                <input
                  type="number"
                  step="any"
                  value={param.max}
                  onChange={(e) => setParameters(prev => prev.map((p, i) =>
                    i === idx ? { ...p, max: Number(e.target.value) } : p
                  ))}
                  disabled={status === "running"}
                  className="w-16 rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-center"
                  title="Max"
                />
                <span className="font-mono text-[var(--accent)] w-16 text-right">
                  {param.current.toFixed(3)}
                </span>
                <button
                  onClick={() => removeParameter(idx)}
                  disabled={status === "running" || parameters.length <= 1}
                  className="text-red-400 hover:text-red-300 disabled:opacity-30"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Controls */}
        <div className="flex gap-2">
          {status === "running" ? (
            <button
              onClick={stopOptimization}
              className="flex-1 rounded bg-amber-500/20 px-3 py-2 text-amber-400 font-bold"
            >
              ⏸ Stop
            </button>
          ) : (
            <button
              onClick={startOptimization}
              className="flex-1 rounded bg-[var(--accent)] px-3 py-2 text-black font-bold"
            >
              ▶ Optimize
            </button>
          )}
          <button
            onClick={resetOptimization}
            className="rounded border border-[var(--border)] px-3 py-2 text-[var(--muted)] hover:text-[var(--text)]"
          >
            Reset
          </button>
        </div>

        {/* Status */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className={`w-2 h-2 rounded-full ${status === "running" ? "bg-green-400 animate-pulse" : "bg-gray-400"}`} />
            <span className={`capitalize ${statusColor}`}>{status.replace("_", " ")}</span>
          </div>
          <span className="text-[var(--muted)]">
            Iteration: {history.length} / {maxIterations}
          </span>
        </div>

        {/* Cost history plot */}
        {history.length > 0 && (
          <div className="rounded border border-[var(--border)] overflow-hidden">
            <canvas
              ref={canvasRef}
              aria-label="Optimization cost history"
              className="w-full"
              style={{ height: "120px" }}
            />
          </div>
        )}

        {/* Results */}
        {(status === "converged" || status === "max_iter") && history.length > 0 && (
          <div className="rounded border border-[var(--border)] bg-[var(--bg)] p-3">
            <div className="text-[var(--text)] font-semibold mb-2">
              {status === "converged" ? "✓ Converged" : "⚠ Max iterations reached"}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="text-[10px] text-[var(--muted)]">Best Cost</div>
                <div className="font-mono text-[var(--accent)]">
                  {Math.min(...history.map(h => h.cost)).toExponential(4)}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[var(--muted)]">Iterations</div>
                <div className="font-mono">{history.length}</div>
              </div>
            </div>
            <div className="mt-2 pt-2 border-t border-[var(--border)]">
              <div className="text-[10px] text-[var(--muted)] mb-1">Optimal Parameters</div>
              {parameters.map(p => (
                <div key={p.name} className="flex justify-between">
                  <span className="text-[var(--muted)]">{p.name}</span>
                  <span className="font-mono text-[var(--text)]">{p.optimal?.toFixed(4) ?? p.current.toFixed(4)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </Panel>
  );
};

export default Optimizer;
