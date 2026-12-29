import { useState, useRef, useEffect, useMemo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { EXP_READOUT_IQ } from "../../data/experimentData";

interface Channel {
  id: string;
  name: string;
  color: string;
  data: { x: number; y: number }[];
  unit: string;
}

type LayoutMode = "1x1" | "2x1" | "1x2" | "2x2" | "3x1" | "overlay";

const generateMockChannels = (): Channel[] => {
  if (EXP_READOUT_IQ && EXP_READOUT_IQ.channels.length > 0) {
    return EXP_READOUT_IQ.channels.map((ch, idx) => ({
      id: `ch${idx + 1}`,
      name: ch.label.includes("I") ? "I (In-phase)"
        : ch.label.includes("Q") ? "Q (Quadrature)"
        : ch.label.includes("Mag") ? "Magnitude"
        : ch.label.includes("Phase") ? "Phase"
        : ch.label,
      color: ch.label.includes("I") ? "#22c55e"
        : ch.label.includes("Q") ? "#3b82f6"
        : ch.label.includes("Mag") ? "#f59e0b"
        : "#a855f7",
      unit: ch.label.includes("Phase") ? "rad" : "V",
      data: ch.x.map((x, i) => ({ x, y: ch.y[i] })),
    }));
  }

  const numPoints = 100;
  const x = Array.from({ length: numPoints }, (_, i) => i * 2);

  return [
    {
      id: "ch1",
      name: "I (In-phase)",
      color: "#60a5fa",
      unit: "V",
      data: x.map(xi => ({
        x: xi,
        y: Math.exp(-xi / 80) * Math.cos(2 * Math.PI * xi * 0.02) * 0.5 + (Math.random() - 0.5) * 0.05
      })),
    },
    {
      id: "ch2",
      name: "Q (Quadrature)",
      color: "#22c55e",
      unit: "V",
      data: x.map(xi => ({
        x: xi,
        y: Math.exp(-xi / 80) * Math.sin(2 * Math.PI * xi * 0.02) * 0.5 + (Math.random() - 0.5) * 0.05
      })),
    },
    {
      id: "ch3",
      name: "Population",
      color: "#f97316",
      unit: "",
      data: x.map(xi => ({
        x: xi,
        y: 0.5 + 0.45 * Math.exp(-xi / 60) * Math.cos(2 * Math.PI * xi * 0.015) + (Math.random() - 0.5) * 0.03
      })),
    },
    {
      id: "ch4",
      name: "Phase",
      color: "#a855f7",
      unit: "rad",
      data: x.map(xi => ({
        x: xi,
        y: Math.atan2(
          Math.exp(-xi / 80) * Math.sin(2 * Math.PI * xi * 0.02),
          Math.exp(-xi / 80) * Math.cos(2 * Math.PI * xi * 0.02)
        )
      })),
    },
  ];
};

const LAYOUT_OPTIONS: { value: LayoutMode; label: string; rows: number; cols: number }[] = [
  { value: "1x1", label: "1×1", rows: 1, cols: 1 },
  { value: "2x1", label: "2×1", rows: 2, cols: 1 },
  { value: "1x2", label: "1×2", rows: 1, cols: 2 },
  { value: "2x2", label: "2×2", rows: 2, cols: 2 },
  { value: "3x1", label: "3×1", rows: 3, cols: 1 },
  { value: "overlay", label: "Overlay", rows: 1, cols: 1 },
];

/**
 * Multi-panel calibration graph for correlated metrics.
 *
 * @returns Multi-panel graph component.
 */
const MultiPanelGraph = () => {
  const [layout, setLayout] = useState<LayoutMode>("2x2");
  const [channelAssignments, setChannelAssignments] = useState<Record<number, string[]>>({
    0: ["ch1"],
    1: ["ch2"],
    2: ["ch3"],
    3: ["ch4"],
  });
  const [syncX, setSyncX] = useState(true);
  const [syncY, setSyncY] = useState(false);
  const [showLegend, setShowLegend] = useState(true);
  const [cursorX, setCursorX] = useState<number | null>(null);

  const canvasRefs = useRef<(HTMLCanvasElement | null)[]>([]);
  const channels = useMemo(() => generateMockChannels(), []);

  const layoutConfig = LAYOUT_OPTIONS.find(l => l.value === layout) || LAYOUT_OPTIONS[0];
  const numPanels = layout === "overlay" ? 1 : layoutConfig.rows * layoutConfig.cols;

  // Calculate global X/Y ranges for sync
  const { globalXMin, globalXMax, globalYMin, globalYMax } = useMemo(() => {
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    channels.forEach(ch => {
      ch.data.forEach(pt => {
        xMin = Math.min(xMin, pt.x);
        xMax = Math.max(xMax, pt.x);
        yMin = Math.min(yMin, pt.y);
        yMax = Math.max(yMax, pt.y);
      });
    });
    return { globalXMin: xMin, globalXMax: xMax, globalYMin: yMin, globalYMax: yMax };
  }, [channels]);

  // Draw a single panel
  const drawPanel = (
    canvas: HTMLCanvasElement,
    panelChannels: Channel[],
    panelIndex: number
  ) => {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 20, bottom: 25, left: 45, right: 10 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    // Background
    const rootStyles = getComputedStyle(document.documentElement);
    const panelColor = rootStyles.getPropertyValue("--panel").trim() || "#0f1115";
    const gridColor = rootStyles.getPropertyValue("--grid").trim() || "rgba(48, 54, 61, 0.8)";
    const mutedColor = rootStyles.getPropertyValue("--muted").trim() || "#8b949e";

    ctx.fillStyle = panelColor;
    ctx.fillRect(0, 0, width, height);

    // Calculate ranges
    let xMin = globalXMin, xMax = globalXMax;
    let yMin = Infinity, yMax = -Infinity;

    if (!syncX) {
      xMin = Infinity;
      xMax = -Infinity;
      panelChannels.forEach(ch => {
        ch.data.forEach(pt => {
          xMin = Math.min(xMin, pt.x);
          xMax = Math.max(xMax, pt.x);
        });
      });
    }

    if (syncY) {
      yMin = globalYMin;
      yMax = globalYMax;
    } else {
      panelChannels.forEach(ch => {
        ch.data.forEach(pt => {
          yMin = Math.min(yMin, pt.y);
          yMax = Math.max(yMax, pt.y);
        });
      });
    }

    // Add padding to Y range
    const yRange = yMax - yMin || 1;
    yMin -= yRange * 0.05;
    yMax += yRange * 0.05;
    const xRange = xMax - xMin || 1;

    // Grid
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const yPos = padding.top + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padding.left, yPos);
      ctx.lineTo(width - padding.right, yPos);
      ctx.stroke();

      const xPos = padding.left + (i / 4) * plotW;
      ctx.beginPath();
      ctx.moveTo(xPos, padding.top);
      ctx.lineTo(xPos, height - padding.bottom);
      ctx.stroke();
    }

    // Draw each channel
    panelChannels.forEach(ch => {
      ctx.strokeStyle = ch.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();

      ch.data.forEach((pt, i) => {
        const px = padding.left + ((pt.x - xMin) / xRange) * plotW;
        const py = padding.top + (1 - (pt.y - yMin) / (yMax - yMin)) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });

    // Cursor line
    if (cursorX !== null) {
      const cursorPx = padding.left + ((cursorX - xMin) / xRange) * plotW;
      if (cursorPx >= padding.left && cursorPx <= width - padding.right) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(cursorPx, padding.top);
        ctx.lineTo(cursorPx, height - padding.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Y-axis labels
    ctx.fillStyle = mutedColor;
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const val = yMax - (i / 4) * (yMax - yMin);
      const yPos = padding.top + (i / 4) * plotH;
      ctx.fillText(val.toFixed(2), padding.left - 5, yPos + 3);
    }

    // X-axis labels
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const val = xMin + (i / 4) * xRange;
      const xPos = padding.left + (i / 4) * plotW;
      ctx.fillText(val.toFixed(0), xPos, height - padding.bottom + 12);
    }

    // Legend
    if (showLegend && panelChannels.length > 0) {
      const legendY = 8;
      let legendX = padding.left + 5;
      ctx.font = "10px sans-serif";

      panelChannels.forEach(ch => {
        ctx.fillStyle = ch.color;
        ctx.fillRect(legendX, legendY, 12, 3);
        ctx.fillStyle = mutedColor;
        ctx.textAlign = "left";
        ctx.fillText(ch.name, legendX + 15, legendY + 4);
        legendX += ctx.measureText(ch.name).width + 25;
      });
    }
  };

  // Redraw all panels
  useEffect(() => {
    for (let i = 0; i < numPanels; i++) {
      const canvas = canvasRefs.current[i];
      if (!canvas) continue;

      const assignedIds = channelAssignments[i] || [];
      const panelChannels = layout === "overlay"
        ? channels
        : channels.filter(ch => assignedIds.includes(ch.id));

      drawPanel(canvas, panelChannels, i);
    }
  }, [channels, layout, channelAssignments, syncX, syncY, showLegend, cursorX, numPanels, globalXMin, globalXMax, globalYMin, globalYMax]);

  // Handle mouse move for cursor
  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>, panelIndex: number) => {
    const canvas = canvasRefs.current[panelIndex];
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const padding = { left: 45, right: 10 };
    const plotW = rect.width - padding.left - padding.right;
    const relX = e.clientX - rect.left - padding.left;

    if (relX >= 0 && relX <= plotW) {
      const xRange = globalXMax - globalXMin;
      const xVal = globalXMin + (relX / plotW) * xRange;
      setCursorX(xVal);
    }
  };

  const handleMouseLeave = () => {
    setCursorX(null);
  };

  // Toggle channel assignment
  const toggleChannelInPanel = (panelIdx: number, channelId: string) => {
    setChannelAssignments(prev => {
      const current = prev[panelIdx] || [];
      const newAssignment = current.includes(channelId)
        ? current.filter(id => id !== channelId)
        : [...current, channelId];
      return { ...prev, [panelIdx]: newAssignment };
    });
  };

  return (
    <Panel title="Multi-Panel Graph" synthetic actions={<LearnButton topic="t1" />}>
      <div className="space-y-3 text-xs">
        {/* Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[var(--muted)]">Layout:</span>
          {LAYOUT_OPTIONS.map(opt => (
            <button
              key={opt.value}
              onClick={() => setLayout(opt.value)}
              className={`px-2 py-1 rounded text-[10px] ${
                layout === opt.value
                  ? "bg-[var(--accent)] text-black"
                  : "border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
              }`}
            >
              {opt.label}
            </button>
          ))}

          <span className="text-[var(--border)]">|</span>

          <label className="flex items-center gap-1 text-[var(--muted)] cursor-pointer">
            <input
              type="checkbox"
              checked={syncX}
              onChange={(e) => setSyncX(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Sync X
          </label>
          <label className="flex items-center gap-1 text-[var(--muted)] cursor-pointer">
            <input
              type="checkbox"
              checked={syncY}
              onChange={(e) => setSyncY(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Sync Y
          </label>
          <label className="flex items-center gap-1 text-[var(--muted)] cursor-pointer">
            <input
              type="checkbox"
              checked={showLegend}
              onChange={(e) => setShowLegend(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Legend
          </label>
        </div>

        {/* Channel assignment (only for non-overlay modes) */}
        {layout !== "overlay" && (
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] mb-2">Assign channels to panels (click to toggle)</div>
            <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${Math.min(numPanels, 4)}, 1fr)` }}>
              {Array.from({ length: numPanels }, (_, i) => (
                <div key={i} className="space-y-1">
                  <div className="text-[10px] text-[var(--muted)]">Panel {i + 1}</div>
                  <div className="flex flex-wrap gap-1">
                    {channels.map(ch => {
                      const isAssigned = (channelAssignments[i] || []).includes(ch.id);
                      return (
                        <button
                          key={ch.id}
                          onClick={() => toggleChannelInPanel(i, ch.id)}
                          className={`px-1.5 py-0.5 rounded text-[9px] border transition ${
                            isAssigned
                              ? "border-transparent text-black"
                              : "border-[var(--border)] text-[var(--muted)]"
                          }`}
                          style={{
                            backgroundColor: isAssigned ? ch.color : "transparent",
                          }}
                        >
                          {ch.name.split(" ")[0]}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Graph panels */}
        <div
          className="grid gap-2"
          style={{
            gridTemplateRows: `repeat(${layoutConfig.rows}, 1fr)`,
            gridTemplateColumns: `repeat(${layoutConfig.cols}, 1fr)`,
          }}
        >
          {Array.from({ length: numPanels }, (_, i) => (
            <canvas
              key={i}
              ref={(el) => { canvasRefs.current[i] = el; }}
              className="w-full rounded border border-[var(--border)]"
              style={{ height: `${180 / layoutConfig.rows}px` }}
              onMouseMove={(e) => handleMouseMove(e, i)}
              onMouseLeave={handleMouseLeave}
            />
          ))}
        </div>

        {/* Cursor readout */}
        {cursorX !== null && (
          <div className="flex gap-4 text-[10px]">
            <span className="text-[var(--muted)]">X = {cursorX.toFixed(1)} ns</span>
            {channels.map(ch => {
              const closestPt = ch.data.reduce((prev, curr) =>
                Math.abs(curr.x - cursorX) < Math.abs(prev.x - cursorX) ? curr : prev
              );
              return (
                <span key={ch.id} style={{ color: ch.color }}>
                  {ch.name}: {closestPt.y.toFixed(4)} {ch.unit}
                </span>
              );
            })}
          </div>
        )}
      </div>
    </Panel>
  );
};

export default MultiPanelGraph;
