import { useState, useCallback } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";

interface TrapZoneTemplate {
  type: "storage" | "gate" | "readout" | "loading" | "junction";
  width: number;
  height: number;
  capacity: number;
}

interface TrapZone {
  id: string;
  type: TrapZoneTemplate["type"];
  x: number;
  y: number;
  width: number;
  height: number;
  capacity: number;
  label: string;
}

interface TrapConnection {
  id: string;
  from: string;
  to: string;
  type: "rf" | "dc";
}

type ToolId = "select" | "add" | "connect" | "delete";

const ZONE_TEMPLATES: Record<string, TrapZoneTemplate> = {
  storage: { type: "storage", width: 100, height: 40, capacity: 8 },
  gate: { type: "gate", width: 80, height: 40, capacity: 2 },
  readout: { type: "readout", width: 70, height: 40, capacity: 2 },
  loading: { type: "loading", width: 60, height: 40, capacity: 2 },
  junction: { type: "junction", width: 50, height: 80, capacity: 2 },
};

const ZONE_COLORS: Record<TrapZoneTemplate["type"], string> = {
  storage: "#3b82f6",
  gate: "#76b900",
  readout: "#f59e0b",
  loading: "#8b5cf6",
  junction: "#64748b",
};

const PRESET_LAYOUTS = [
  { name: "Linear 3-Zone", zones: 3, topology: "linear" },
  { name: "T-Junction", zones: 5, topology: "t-junction" },
  { name: "X-Junction", zones: 7, topology: "x-junction" },
  { name: "2D Grid (2×2)", zones: 8, topology: "grid-2x2" },
  { name: "2D Grid (3×3)", zones: 13, topology: "grid-3x3" },
  { name: "Racetrack", zones: 8, topology: "racetrack" },
];

const TOOL_OPTIONS: Array<{ id: ToolId; label: string; icon: string }> = [
  { id: "select", label: "Select", icon: "☝" },
  { id: "add", label: "Add", icon: "➕" },
  { id: "connect", label: "Connect", icon: "🔗" },
  { id: "delete", label: "Delete", icon: "🗑" },
];

/**
 * Interactive trap layout editor for QCCD systems.
 *
 * @returns Trap editor panel.
 */
const TrapEditor = () => {
  const [zones, setZones] = useState<TrapZone[]>([]);
  const [connections, setConnections] = useState<TrapConnection[]>([]);
  const [selectedZone, setSelectedZone] = useState<string | null>(null);
  const [selectedTool, setSelectedTool] = useState<ToolId>("select");
  const [addingZoneType, setAddingZoneType] = useState<TrapZoneTemplate["type"]>("storage");
  const [connectFrom, setConnectFrom] = useState<string | null>(null);
  const [gridSnap, setGridSnap] = useState(true);
  const [showElectrodes, setShowElectrodes] = useState(true);

  const generateId = () => `zone-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const generateConnId = () => `conn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

  const snapToGrid = (val: number, gridSize = 20) => gridSnap ? Math.round(val / gridSize) * gridSize : val;

  const loadPreset = useCallback((presetName: string) => {
    const newZones: TrapZone[] = [];
    const newConnections: TrapConnection[] = [];
    const preset = PRESET_LAYOUTS.find(p => p.name === presetName);
    if (!preset) return;

    switch (preset.topology) {
      case "linear": {
        // Loading - Gate - Readout
        newZones.push({ id: "load", type: "loading", x: 50, y: 150, width: 60, height: 40, capacity: 2, label: "Load" });
        newZones.push({ id: "gate1", type: "gate", x: 150, y: 150, width: 80, height: 40, capacity: 2, label: "Gate" });
        newZones.push({ id: "read1", type: "readout", x: 270, y: 150, width: 70, height: 40, capacity: 2, label: "Readout" });
        newConnections.push({ id: generateConnId(), from: "load", to: "gate1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "gate1", to: "read1", type: "rf" });
        break;
      }
      case "t-junction": {
        newZones.push({ id: "load", type: "loading", x: 50, y: 150, width: 60, height: 40, capacity: 2, label: "Load" });
        newZones.push({ id: "junc", type: "junction", x: 150, y: 130, width: 50, height: 80, capacity: 2, label: "Junction" });
        newZones.push({ id: "gate1", type: "gate", x: 240, y: 150, width: 80, height: 40, capacity: 2, label: "Gate 1" });
        newZones.push({ id: "store1", type: "storage", x: 130, y: 50, width: 90, height: 40, capacity: 8, label: "Storage" });
        newZones.push({ id: "read1", type: "readout", x: 360, y: 150, width: 70, height: 40, capacity: 2, label: "Readout" });
        newConnections.push({ id: generateConnId(), from: "load", to: "junc", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc", to: "gate1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc", to: "store1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "gate1", to: "read1", type: "rf" });
        break;
      }
      case "x-junction": {
        newZones.push({ id: "junc", type: "junction", x: 200, y: 130, width: 50, height: 80, capacity: 2, label: "X-Junction" });
        newZones.push({ id: "store1", type: "storage", x: 50, y: 150, width: 100, height: 40, capacity: 8, label: "Storage 1" });
        newZones.push({ id: "store2", type: "storage", x: 300, y: 150, width: 100, height: 40, capacity: 8, label: "Storage 2" });
        newZones.push({ id: "gate1", type: "gate", x: 185, y: 50, width: 80, height: 40, capacity: 2, label: "Gate" });
        newZones.push({ id: "read1", type: "readout", x: 185, y: 250, width: 80, height: 40, capacity: 2, label: "Readout" });
        newZones.push({ id: "load", type: "loading", x: 50, y: 50, width: 60, height: 40, capacity: 2, label: "Load" });
        newConnections.push({ id: generateConnId(), from: "store1", to: "junc", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc", to: "store2", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "gate1", to: "junc", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc", to: "read1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "load", to: "gate1", type: "rf" });
        break;
      }
      case "grid-2x2": {
        const positions = [[100, 100], [250, 100], [100, 200], [250, 200]];
        positions.forEach((pos, i) => {
          newZones.push({ id: `zone${i}`, type: i % 2 === 0 ? "storage" : "gate", x: pos[0], y: pos[1], width: 80, height: 40, capacity: 4, label: `Zone ${i + 1}` });
        });
        newZones.push({ id: "junc1", type: "junction", x: 175, y: 80, width: 50, height: 80, capacity: 2, label: "J1" });
        newZones.push({ id: "junc2", type: "junction", x: 175, y: 180, width: 50, height: 80, capacity: 2, label: "J2" });
        newZones.push({ id: "read1", type: "readout", x: 370, y: 150, width: 70, height: 40, capacity: 2, label: "Readout" });
        newZones.push({ id: "load", type: "loading", x: 20, y: 150, width: 60, height: 40, capacity: 2, label: "Load" });
        newConnections.push({ id: generateConnId(), from: "zone0", to: "junc1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc1", to: "zone1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "zone2", to: "junc2", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc2", to: "zone3", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "junc1", to: "junc2", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "zone3", to: "read1", type: "rf" });
        newConnections.push({ id: generateConnId(), from: "load", to: "zone0", type: "rf" });
        break;
      }
      default:
        break;
    }

    setZones(newZones);
    setConnections(newConnections);
    setSelectedZone(null);
    setConnectFrom(null);
  }, []);

  const handleCanvasClick = useCallback((e: React.MouseEvent<SVGSVGElement>) => {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    const x = snapToGrid(e.clientX - rect.left);
    const y = snapToGrid(e.clientY - rect.top);

    if (selectedTool === "add") {
      const template = ZONE_TEMPLATES[addingZoneType];
      const newZone: TrapZone = {
        id: generateId(),
        type: template.type,
        x: x - template.width / 2,
        y: y - template.height / 2,
        width: template.width,
        height: template.height,
        capacity: template.capacity,
        label: `${template.type.charAt(0).toUpperCase() + template.type.slice(1)} ${zones.filter(z => z.type === template.type).length + 1}`,
      };
      setZones(prev => [...prev, newZone]);
    }
  }, [selectedTool, addingZoneType, zones, snapToGrid]);

  const handleZoneClick = useCallback((zoneId: string, e: React.MouseEvent) => {
    e.stopPropagation();

    if (selectedTool === "select") {
      setSelectedZone(zoneId);
    } else if (selectedTool === "connect") {
      if (!connectFrom) {
        setConnectFrom(zoneId);
      } else if (connectFrom !== zoneId) {
        // Check if connection already exists
        const exists = connections.some(
          c => (c.from === connectFrom && c.to === zoneId) || (c.from === zoneId && c.to === connectFrom)
        );
        if (!exists) {
          setConnections(prev => [...prev, { id: generateConnId(), from: connectFrom, to: zoneId, type: "rf" }]);
        }
        setConnectFrom(null);
      }
    } else if (selectedTool === "delete") {
      setZones(prev => prev.filter(z => z.id !== zoneId));
      setConnections(prev => prev.filter(c => c.from !== zoneId && c.to !== zoneId));
      if (selectedZone === zoneId) setSelectedZone(null);
    }
  }, [selectedTool, connectFrom, connections, selectedZone]);

  const deleteConnection = (connId: string) => {
    setConnections(prev => prev.filter(c => c.id !== connId));
  };

  const updateZoneLabel = (zoneId: string, newLabel: string) => {
    setZones(prev => prev.map(z => z.id === zoneId ? { ...z, label: newLabel } : z));
  };

  const clearAll = () => {
    setZones([]);
    setConnections([]);
    setSelectedZone(null);
    setConnectFrom(null);
  };

  const selectedZoneData = zones.find(z => z.id === selectedZone);

  return (
    <Panel title="Trap Layout Editor" actions={<LearnButton topic="trapped_ion" />}>
      <div className="flex flex-col xl:flex-row gap-4">
        {/* Editor Canvas */}
        <div className="flex-1">
          <svg
            onClick={handleCanvasClick}
            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] h-[240px] sm:h-[280px] lg:h-[350px]"
            style={{ cursor: selectedTool === "add" ? "crosshair" : "default" }}
          >
            {/* Grid */}
            {gridSnap && (
              <defs>
                <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
                  <path d="M 20 0 L 0 0 0 20" fill="none" stroke="rgba(100,100,100,0.2)" strokeWidth="0.5" />
                </pattern>
              </defs>
            )}
            {gridSnap && <rect width="100%" height="100%" fill="url(#grid)" />}

            {/* Connections */}
            {connections.map(conn => {
              const fromZone = zones.find(z => z.id === conn.from);
              const toZone = zones.find(z => z.id === conn.to);
              if (!fromZone || !toZone) return null;

              const fx = fromZone.x + fromZone.width / 2;
              const fy = fromZone.y + fromZone.height / 2;
              const tx = toZone.x + toZone.width / 2;
              const ty = toZone.y + toZone.height / 2;

              return (
                <g key={conn.id} onClick={(e) => { e.stopPropagation(); deleteConnection(conn.id); }}>
                  <line
                    x1={fx} y1={fy} x2={tx} y2={ty}
                    stroke="#374151"
                    strokeWidth={showElectrodes ? 8 : 4}
                    strokeLinecap="round"
                    className="cursor-pointer hover:stroke-red-500"
                  />
                  {showElectrodes && (
                    <line
                      x1={fx} y1={fy} x2={tx} y2={ty}
                      stroke="#1f2937"
                      strokeWidth={2}
                      strokeLinecap="round"
                      strokeDasharray="4 8"
                      pointerEvents="none"
                    />
                  )}
                </g>
              );
            })}

            {/* Pending connection line */}
            {connectFrom && (
              <line
                x1={zones.find(z => z.id === connectFrom)!.x + zones.find(z => z.id === connectFrom)!.width / 2}
                y1={zones.find(z => z.id === connectFrom)!.y + zones.find(z => z.id === connectFrom)!.height / 2}
                x2={zones.find(z => z.id === connectFrom)!.x + zones.find(z => z.id === connectFrom)!.width / 2 + 50}
                y2={zones.find(z => z.id === connectFrom)!.y + zones.find(z => z.id === connectFrom)!.height / 2}
                stroke="#76b900"
                strokeWidth={2}
                strokeDasharray="5 5"
              />
            )}

            {/* Zones */}
            {zones.map(zone => {
              const color = ZONE_COLORS[zone.type];
              const isSelected = selectedZone === zone.id;
              const isConnectSource = connectFrom === zone.id;

              return (
                <g key={zone.id} onClick={(e) => handleZoneClick(zone.id, e)} style={{ cursor: "pointer" }}>
                  <rect
                    x={zone.x}
                    y={zone.y}
                    width={zone.width}
                    height={zone.height}
                    rx={8}
                    fill={`${color}20`}
                    stroke={isSelected || isConnectSource ? "#fff" : color}
                    strokeWidth={isSelected || isConnectSource ? 3 : 2}
                  />
                  <text
                    x={zone.x + zone.width / 2}
                    y={zone.y + zone.height / 2}
                    fill="#fff"
                    fontSize="11"
                    fontFamily="monospace"
                    textAnchor="middle"
                    dominantBaseline="middle"
                  >
                    {zone.label}
                  </text>
                  <text
                    x={zone.x + zone.width / 2}
                    y={zone.y - 5}
                    fill="#6b7280"
                    fontSize="9"
                    fontFamily="monospace"
                    textAnchor="middle"
                  >
                    {zone.type.toUpperCase()}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Controls */}
        <div className="w-full xl:w-52 space-y-3 text-xs">
          {/* Tools */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Tools</div>
            <div className="grid grid-cols-2 gap-1">
              {TOOL_OPTIONS.map(tool => (
                <button
                  key={tool.id}
                  onClick={() => {
                    setSelectedTool(tool.id);
                    setConnectFrom(null);
                  }}
                  className={`px-2 py-1.5 rounded text-[10px] font-medium ${
                    selectedTool === tool.id
                      ? "bg-[var(--accent)] text-black"
                      : "border border-[var(--border)] hover:bg-[var(--border)]/20"
                  }`}
                >
                  {tool.icon} {tool.label}
                </button>
              ))}
            </div>
          </div>

          {/* Zone type (when adding) */}
          {selectedTool === "add" && (
            <div className="rounded-md border border-[var(--border)] p-2">
              <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Zone Type</div>
              <select
                value={addingZoneType}
                onChange={(e) => setAddingZoneType(e.target.value as TrapZoneTemplate["type"])}
                className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1"
              >
                {Object.keys(ZONE_TEMPLATES).map(type => (
                  <option key={type} value={type}>{type.charAt(0).toUpperCase() + type.slice(1)}</option>
                ))}
              </select>
              <p className="text-[10px] text-[var(--muted)] mt-1">Click canvas to place</p>
            </div>
          )}

          {/* Presets */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-2">Load Preset</div>
            <select
              onChange={(e) => loadPreset(e.target.value)}
              className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1"
              defaultValue=""
            >
              <option value="" disabled>Select preset...</option>
              {PRESET_LAYOUTS.map(p => (
                <option key={p.name} value={p.name}>{p.name}</option>
              ))}
            </select>
          </div>

          {/* Options */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-2">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={gridSnap}
                onChange={(e) => setGridSnap(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span className="text-[var(--muted)]">Snap to Grid</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={showElectrodes}
                onChange={(e) => setShowElectrodes(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span className="text-[var(--muted)]">Show Electrodes</span>
            </label>
          </div>

          {/* Selected zone properties */}
          {selectedZoneData && (
            <div className="rounded-md border border-cyan-500 p-2 bg-cyan-500/10">
              <div className="text-[10px] text-cyan-400 uppercase mb-2">Selected Zone</div>
              <div className="space-y-2">
                <div>
                  <label className="text-[var(--muted)] text-[10px]">Label</label>
                  <input
                    type="text"
                    value={selectedZoneData.label}
                    onChange={(e) => updateZoneLabel(selectedZoneData.id, e.target.value)}
                    className="w-full bg-[var(--panel)] border border-[var(--border)] rounded px-2 py-1 mt-0.5"
                  />
                </div>
                <div className="grid grid-cols-2 gap-1 text-[10px]">
                  <div>
                    <span className="text-[var(--muted)]">Type</span>
                    <div className="font-mono">{selectedZoneData.type}</div>
                  </div>
                  <div>
                    <span className="text-[var(--muted)]">Capacity</span>
                    <div className="font-mono">{selectedZoneData.capacity} ions</div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Stats */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Zones</span>
              <span className="font-mono text-[var(--text)]">{zones.length}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Connections</span>
              <span className="font-mono text-[var(--text)]">{connections.length}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Total Capacity</span>
              <span className="font-mono text-[var(--accent)]">{zones.reduce((sum, z) => sum + z.capacity, 0)} ions</span>
            </div>
          </div>

          <button
            onClick={clearAll}
            className="w-full px-3 py-1.5 rounded bg-red-500/20 text-red-400 border border-red-500/50 text-[10px] hover:bg-red-500/30"
          >
            Clear All
          </button>
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap gap-3 mt-3 pt-3 border-t border-[var(--border)] text-[10px]">
        {Object.entries(ZONE_COLORS).map(([type, color]) => (
          <span key={type} className="flex items-center gap-1">
            <span className="w-3 h-3 rounded" style={{ backgroundColor: color }} />
            <span className="text-[var(--muted)] capitalize">{type}</span>
          </span>
        ))}
      </div>
    </Panel>
  );
};

export default TrapEditor;
