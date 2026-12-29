import { useState, useEffect, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { useAnimationLoop } from "../../hooks/useAnimationLoop";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

interface TrapZone {
  id: string;
  type: "storage" | "gate" | "readout" | "loading" | "junction";
  x: number;
  y: number;
  width: number;
  height: number;
  capacity: number;
  ions: Ion[];
}

interface Ion {
  id: string;
  species: "171Yb+" | "138Ba+" | "40Ca+" | "9Be+";
  qubitState: number; // 0-1 population
  motionalState: number;
  position: { x: number; y: number };
  targetZone?: string;
}

interface ShuttleOperation {
  ionId: string;
  fromZone: string;
  toZone: string;
  progress: number; // 0-1
  duration: number; // ms
}

const ZONE_COLORS: Record<TrapZone["type"], string> = {
  storage: "#3b82f6",
  gate: "#76b900",
  readout: "#f59e0b",
  loading: "#8b5cf6",
  junction: "#64748b",
};

const ION_COLORS: Record<Ion["species"], string> = {
  "171Yb+": "#00d4ff",
  "138Ba+": "#22c55e",
  "40Ca+": "#f97316",
  "9Be+": "#ec4899",
};

// Default QCCD layout
const DEFAULT_ZONES: TrapZone[] = [
  { id: "load", type: "loading", x: 50, y: 200, width: 60, height: 40, capacity: 2, ions: [] },
  { id: "storage1", type: "storage", x: 150, y: 120, width: 100, height: 40, capacity: 8, ions: [] },
  { id: "storage2", type: "storage", x: 150, y: 280, width: 100, height: 40, capacity: 8, ions: [] },
  { id: "junc1", type: "junction", x: 280, y: 180, width: 50, height: 80, capacity: 2, ions: [] },
  { id: "gate1", type: "gate", x: 360, y: 120, width: 80, height: 40, capacity: 2, ions: [] },
  { id: "gate2", type: "gate", x: 360, y: 280, width: 80, height: 40, capacity: 2, ions: [] },
  { id: "junc2", type: "junction", x: 470, y: 180, width: 50, height: 80, capacity: 2, ions: [] },
  { id: "readout1", type: "readout", x: 550, y: 120, width: 70, height: 40, capacity: 2, ions: [] },
  { id: "readout2", type: "readout", x: 550, y: 280, width: 70, height: 40, capacity: 2, ions: [] },
  { id: "storage3", type: "storage", x: 550, y: 200, width: 100, height: 40, capacity: 8, ions: [] },
];

const CONNECTIONS = [
  ["load", "storage1"], ["load", "storage2"],
  ["storage1", "junc1"], ["storage2", "junc1"],
  ["junc1", "gate1"], ["junc1", "gate2"],
  ["gate1", "junc2"], ["gate2", "junc2"],
  ["junc2", "readout1"], ["junc2", "readout2"], ["junc2", "storage3"],
];

/**
 * QCCD trap layout visualization for ion-trap architectures.
 *
 * @returns QCCD trap view panel.
 */
const QCCDTrapView = () => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const [zones, setZones] = useState<TrapZone[]>(DEFAULT_ZONES);
  const [ions, setIons] = useState<Ion[]>([]);
  const [shuttleOps, setShuttleOps] = useState<ShuttleOperation[]>([]);
  const [selectedZone, setSelectedZone] = useState<string | null>(null);
  const [selectedIon, setSelectedIon] = useState<string | null>(null);
  const [isSimulating, setIsSimulating] = useState(false);
  const [ionSpecies, setIonSpecies] = useState<Ion["species"]>("171Yb+");
  const [showLabels, setShowLabels] = useState(true);

  // Initialize ions
  useEffect(() => {
    const initialIons: Ion[] = [];
    for (let i = 0; i < 6; i++) {
      const zone = zones.find(z => z.id === "storage1") || zones[0];
      initialIons.push({
        id: `ion-${i}`,
        species: "171Yb+",
        qubitState: Math.random(),
        motionalState: Math.random() * 0.1,
        position: {
          x: zone.x + zone.width / 2 + (i - 2.5) * 10,
          y: zone.y + zone.height / 2,
        },
      });
    }
    setIons(initialIons);
  }, []);

  // Simulate shuttling
  useEffect(() => {
    if (!isSimulating) return;

    const interval = setInterval(() => {
      // Randomly initiate shuttle operations
      if (Math.random() < 0.1 && shuttleOps.length < 3) {
        const availableIons = ions.filter(ion =>
          !shuttleOps.some(op => op.ionId === ion.id)
        );
        if (availableIons.length > 0) {
          const ion = availableIons[Math.floor(Math.random() * availableIons.length)];
          const currentZone = zones.find(z =>
            ion.position.x >= z.x && ion.position.x <= z.x + z.width &&
            ion.position.y >= z.y && ion.position.y <= z.y + z.height
          );
          if (currentZone) {
            const connectedZones = CONNECTIONS
              .filter(c => c.includes(currentZone.id))
              .map(c => c.find(z => z !== currentZone.id))
              .filter(Boolean) as string[];

            if (connectedZones.length > 0) {
              const targetZoneId = connectedZones[Math.floor(Math.random() * connectedZones.length)];
              setShuttleOps(prev => [...prev, {
                ionId: ion.id,
                fromZone: currentZone.id,
                toZone: targetZoneId,
                progress: 0,
                duration: 500 + Math.random() * 500,
              }]);
            }
          }
        }
      }

      // Update shuttle progress
      setShuttleOps(prev => prev.map(op => ({
        ...op,
        progress: Math.min(1, op.progress + 0.05),
      })).filter(op => op.progress < 1));

      // Move ions based on shuttle operations
      setIons(prev => prev.map(ion => {
        const op = shuttleOps.find(o => o.ionId === ion.id);
        if (op && op.progress < 1) {
          const fromZone = zones.find(z => z.id === op.fromZone);
          const toZone = zones.find(z => z.id === op.toZone);
          if (fromZone && toZone) {
            return {
              ...ion,
              position: {
                x: fromZone.x + fromZone.width / 2 + (toZone.x + toZone.width / 2 - fromZone.x - fromZone.width / 2) * op.progress,
                y: fromZone.y + fromZone.height / 2 + (toZone.y + toZone.height / 2 - fromZone.y - fromZone.height / 2) * op.progress,
              },
              qubitState: Math.max(0, Math.min(1, ion.qubitState + (Math.random() - 0.5) * 0.02)),
            };
          }
        }
        return {
          ...ion,
          qubitState: Math.max(0, Math.min(1, ion.qubitState + (Math.random() - 0.5) * 0.01)),
        };
      }));
    }, 50);

    return () => clearInterval(interval);
  }, [isSimulating, ions, zones, shuttleOps]);

  // Draw canvas
  const draw = useCallback(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;

    const width = dimensions.width;
    const height = dimensions.height;

    // Background
    ctx.fillStyle = getCssVar("--bg", "#0a0c0f");
    ctx.fillRect(0, 0, width, height);

    // Draw connections (RF rails)
    ctx.strokeStyle = "#374151";
    ctx.lineWidth = 8;
    ctx.lineCap = "round";
    CONNECTIONS.forEach(([from, to]) => {
      const fromZone = zones.find(z => z.id === from);
      const toZone = zones.find(z => z.id === to);
      if (fromZone && toZone) {
        ctx.beginPath();
        ctx.moveTo(fromZone.x + fromZone.width / 2, fromZone.y + fromZone.height / 2);
        ctx.lineTo(toZone.x + toZone.width / 2, toZone.y + toZone.height / 2);
        ctx.stroke();
      }
    });

    // Draw electrode pattern overlay
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 2;
    CONNECTIONS.forEach(([from, to]) => {
      const fromZone = zones.find(z => z.id === from);
      const toZone = zones.find(z => z.id === to);
      if (fromZone && toZone) {
        const dx = toZone.x + toZone.width / 2 - fromZone.x - fromZone.width / 2;
        const dy = toZone.y + toZone.height / 2 - fromZone.y - fromZone.height / 2;
        const len = Math.sqrt(dx * dx + dy * dy);
        const segments = Math.floor(len / 15);
        for (let i = 0; i < segments; i++) {
          const t = i / segments;
          const x = fromZone.x + fromZone.width / 2 + dx * t;
          const y = fromZone.y + fromZone.height / 2 + dy * t;
          ctx.beginPath();
          ctx.arc(x, y, 2, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    });

    // Draw zones
    zones.forEach(zone => {
      const isSelected = selectedZone === zone.id;
      const color = ZONE_COLORS[zone.type];

      // Zone background
      ctx.fillStyle = `${color}20`;
      ctx.strokeStyle = isSelected ? "#fff" : color;
      ctx.lineWidth = isSelected ? 3 : 2;
      ctx.beginPath();
      ctx.roundRect(zone.x, zone.y, zone.width, zone.height, 8);
      ctx.fill();
      ctx.stroke();

      // Zone glow for gate zones
      if (zone.type === "gate") {
        ctx.shadowColor = color;
        ctx.shadowBlur = 15;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.shadowBlur = 0;
      }

      // Labels
      if (showLabels) {
        ctx.fillStyle = "#9ca3af";
        ctx.font = "10px monospace";
        ctx.textAlign = "center";
        ctx.fillText(zone.type.toUpperCase(), zone.x + zone.width / 2, zone.y - 5);
        ctx.fillStyle = "#6b7280";
        ctx.font = "9px monospace";
        ctx.fillText(zone.id, zone.x + zone.width / 2, zone.y + zone.height + 12);
      }
    });

    // Draw ions
    ions.forEach(ion => {
      const isSelected = selectedIon === ion.id;
      const color = ION_COLORS[ion.species];
      const size = isSelected ? 10 : 7;

      // Ion glow
      ctx.shadowColor = color;
      ctx.shadowBlur = isSelected ? 20 : 10;

      // Ion body
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(ion.position.x, ion.position.y, size, 0, Math.PI * 2);
      ctx.fill();

      // Qubit state indicator (inner ring)
      ctx.shadowBlur = 0;
      ctx.strokeStyle = `rgba(255, 255, 255, ${ion.qubitState})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ion.position.x, ion.position.y, size - 2, 0, Math.PI * 2);
      ctx.stroke();

      // Selection ring
      if (isSelected) {
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(ion.position.x, ion.position.y, size + 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });

    // Draw shuttle paths
    shuttleOps.forEach(op => {
      const fromZone = zones.find(z => z.id === op.fromZone);
      const toZone = zones.find(z => z.id === op.toZone);
      if (fromZone && toZone) {
        ctx.strokeStyle = "#76b900";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(fromZone.x + fromZone.width / 2, fromZone.y + fromZone.height / 2);
        ctx.lineTo(toZone.x + toZone.width / 2, toZone.y + toZone.height / 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    });

  }, [zones, ions, shuttleOps, selectedZone, selectedIon, showLabels, dimensions, prepareCanvas]);

  useEffect(() => {
    draw();
  }, [draw]);
  useAnimationLoop(draw, 20);

  // Handle canvas click
  const handleCanvasClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    // Check ion clicks
    for (const ion of ions) {
      const dist = Math.sqrt((x - ion.position.x) ** 2 + (y - ion.position.y) ** 2);
      if (dist < 15) {
        setSelectedIon(ion.id);
        setSelectedZone(null);
        return;
      }
    }

    // Check zone clicks
    for (const zone of zones) {
      if (x >= zone.x && x <= zone.x + zone.width &&
          y >= zone.y && y <= zone.y + zone.height) {
        setSelectedZone(zone.id);
        setSelectedIon(null);
        return;
      }
    }

    setSelectedZone(null);
    setSelectedIon(null);
  }, [ions, zones]);

  const addIon = () => {
    const loadZone = zones.find(z => z.id === "load");
    if (loadZone) {
      const newIon: Ion = {
        id: `ion-${Date.now()}`,
        species: ionSpecies,
        qubitState: 0,
        motionalState: 0.05,
        position: {
          x: loadZone.x + loadZone.width / 2,
          y: loadZone.y + loadZone.height / 2,
        },
      };
      setIons(prev => [...prev, newIon]);
    }
  };

  const selectedIonData = ions.find(i => i.id === selectedIon);
  const selectedZoneData = zones.find(z => z.id === selectedZone);

  return (
    <Panel title="QCCD Ion Trap Architecture" synthetic actions={<LearnButton topic="trapped_ion" />}>
      <div className="flex flex-col xl:flex-row gap-4">
        {/* Canvas */}
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            className="w-full rounded-lg border border-[var(--border)] cursor-crosshair h-[260px] sm:h-[320px] lg:h-[380px]"
          />
        </div>

        {/* Controls */}
        <div className="w-full xl:w-56 space-y-3 text-xs">
          {/* Simulation controls */}
          <div className="flex gap-2">
            <button
              onClick={() => setIsSimulating(!isSimulating)}
              className={`flex-1 px-3 py-2 rounded font-semibold ${
                isSimulating
                  ? "bg-amber-500/20 text-amber-400 border border-amber-500/50"
                  : "bg-[var(--accent)] text-black"
              }`}
            >
              {isSimulating ? "⏸ Pause" : "▶ Simulate"}
            </button>
          </div>

          {/* Add ion */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Load Ion</div>
            <select
              value={ionSpecies}
              onChange={(e) => setIonSpecies(e.target.value as Ion["species"])}
              className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1 mb-2"
            >
              <option value="171Yb+">¹⁷¹Yb⁺</option>
              <option value="138Ba+">¹³⁸Ba⁺</option>
              <option value="40Ca+">⁴⁰Ca⁺</option>
              <option value="9Be+">⁹Be⁺</option>
            </select>
            <button
              onClick={addIon}
              className="w-full px-3 py-1.5 rounded bg-purple-500/20 text-purple-400 border border-purple-500/50 hover:bg-purple-500/30"
            >
              <span aria-hidden="true">+ </span>Add ion
            </button>
          </div>

          {/* Display options */}
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={showLabels}
              onChange={(e) => setShowLabels(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span className="text-[var(--muted)]">Show Labels</span>
          </label>

          {/* Stats */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Total Ions</span>
              <span className="font-mono text-[var(--text)]">{ions.length}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Active Shuttles</span>
              <span className="font-mono text-[var(--accent)]">{shuttleOps.length}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Zones</span>
              <span className="font-mono">{zones.length}</span>
            </div>
          </div>

          {/* Selected ion details */}
          {selectedIonData && (
            <div className="rounded-md border border-cyan-500 p-2 bg-cyan-500/10">
              <div className="font-semibold text-cyan-400 mb-2">{selectedIonData.species}</div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Qubit |1⟩</span>
                  <span className="font-mono">{(selectedIonData.qubitState * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Motional</span>
                  <span className="font-mono">{selectedIonData.motionalState.toFixed(3)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Position</span>
                  <span className="font-mono text-[10px]">
                    ({selectedIonData.position.x.toFixed(0)}, {selectedIonData.position.y.toFixed(0)})
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Selected zone details */}
          {selectedZoneData && (
            <div
              className="rounded-md border-2 p-2"
              style={{ borderColor: ZONE_COLORS[selectedZoneData.type] }}
            >
              <div
                className="font-semibold mb-2 capitalize"
                style={{ color: ZONE_COLORS[selectedZoneData.type] }}
              >
                {selectedZoneData.type} Zone
              </div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">ID</span>
                  <span className="font-mono">{selectedZoneData.id}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Capacity</span>
                  <span className="font-mono">{selectedZoneData.capacity}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--muted)]">Ions</span>
                  <span className="font-mono">
                    {ions.filter(i =>
                      i.position.x >= selectedZoneData.x &&
                      i.position.x <= selectedZoneData.x + selectedZoneData.width
                    ).length}
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Legend */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Zone Types</div>
            <div className="space-y-1">
              {Object.entries(ZONE_COLORS).map(([type, color]) => (
                <div key={type} className="flex items-center gap-2">
                  <span className="w-3 h-3 rounded" style={{ backgroundColor: color }} />
                  <span className="text-[var(--muted)] capitalize">{type}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(QCCDTrapView);
