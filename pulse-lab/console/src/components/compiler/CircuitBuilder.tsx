import { useCallback, useRef, useEffect } from "react";
import { useCircuitStore, GATE_DEFS, type GateType } from "../../stores/circuitStore";
import GatePalette from "./GatePalette";

const WIRE_Y_START = 12;
const WIRE_SPACING = 48;
const COL_WIDTH = 56;
const COL_START = 64;
const GATE_SIZE = 32;
const LABEL_WIDTH = 52;

function wireY(qubit: number): number {
  return WIRE_Y_START + qubit * WIRE_SPACING + WIRE_SPACING / 2;
}

function colX(col: number): number {
  return COL_START + col * COL_WIDTH + COL_WIDTH / 2;
}

function colFromX(x: number): number {
  return Math.max(0, Math.round((x - COL_START - COL_WIDTH / 2) / COL_WIDTH));
}

function qubitFromY(y: number, numQubits: number): number {
  const raw = Math.round((y - WIRE_Y_START - WIRE_SPACING / 2) / WIRE_SPACING);
  return Math.max(0, Math.min(numQubits - 1, raw));
}

const CircuitBuilder = () => {
  const numQubits = useCircuitStore((s) => s.numQubits);
  const gates = useCircuitStore((s) => s.gates);
  const selectedGateId = useCircuitStore((s) => s.selectedGateId);
  const placingGateType = useCircuitStore((s) => s.placingGateType);
  const placingCxControl = useCircuitStore((s) => s.placingCxControl);
  const addGate = useCircuitStore((s) => s.addGate);
  const selectGate = useCircuitStore((s) => s.selectGate);
  const deleteSelected = useCircuitStore((s) => s.deleteSelected);
  const setPlacingCxControl = useCircuitStore((s) => s.setPlacingCxControl);
  const setPlacingGateType = useCircuitStore((s) => s.setPlacingGateType);
  const moveGate = useCircuitStore((s) => s.moveGate);

  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ gateId: string; startX: number; startCol: number } | null>(null);

  const maxCol = gates.reduce((m, g) => Math.max(m, g.column), -1);
  const totalCols = Math.max(maxCol + 2, 4);
  const svgWidth = COL_START + totalCols * COL_WIDTH + 24;
  const svgHeight = WIRE_Y_START + numQubits * WIRE_SPACING + 12;

  // Keyboard: Delete selected gate, Escape to cancel placement
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedGateId && !(e.target instanceof HTMLElement && e.target.closest("input, textarea, [contenteditable], .monaco-editor"))) {
          e.preventDefault();
          deleteSelected();
        }
      }
      if (e.key === "Escape") {
        setPlacingGateType(null);
        selectGate(null);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [selectedGateId, deleteSelected, setPlacingGateType, selectGate]);

  const getSvgPoint = useCallback(
    (e: React.MouseEvent): { x: number; y: number } => {
      const svg = svgRef.current;
      if (!svg) return { x: 0, y: 0 };
      const rect = svg.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      };
    },
    [],
  );

  const handleWireClick = useCallback(
    (e: React.MouseEvent) => {
      if (!placingGateType) {
        selectGate(null);
        return;
      }

      const pt = getSvgPoint(e);
      const qubit = qubitFromY(pt.y, numQubits);
      const col = colFromX(pt.x);

      if (placingGateType === "cx") {
        if (placingCxControl === null) {
          setPlacingCxControl(qubit);
          return;
        }
        if (qubit !== placingCxControl) {
          addGate("cx", [placingCxControl, qubit], col);
        }
        return;
      }

      addGate(placingGateType, [qubit], col);
    },
    [placingGateType, placingCxControl, numQubits, addGate, setPlacingCxControl, selectGate, getSvgPoint],
  );

  const handleGateMouseDown = useCallback(
    (gateId: string, e: React.MouseEvent) => {
      e.stopPropagation();
      selectGate(gateId);

      const gate = gates.find((g) => g.id === gateId);
      if (!gate) return;

      const pt = getSvgPoint(e);
      dragRef.current = { gateId, startX: pt.x, startCol: gate.column };

      const onMove = (ev: MouseEvent) => {
        if (!dragRef.current || !svgRef.current) return;
        const rect = svgRef.current.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const newCol = colFromX(mx);
        if (newCol !== gate.column) {
          moveGate(dragRef.current.gateId, newCol);
        }
      };

      const onUp = () => {
        dragRef.current = null;
        document.removeEventListener("mousemove", onMove);
        document.removeEventListener("mouseup", onUp);
      };

      document.addEventListener("mousemove", onMove);
      document.addEventListener("mouseup", onUp);
    },
    [gates, getSvgPoint, selectGate, moveGate],
  );

  const cursorClass = placingGateType ? "cursor-crosshair" : "cursor-default";

  return (
    <div className="flex h-full flex-col">
      <GatePalette />
      <div className={`flex-1 min-h-0 overflow-auto bg-[var(--bg)] ${cursorClass}`}>
        <svg
          ref={svgRef}
          width={svgWidth}
          height={svgHeight}
          className="select-none"
          onClick={handleWireClick}
        >
          {/* Qubit labels and wires */}
          {Array.from({ length: numQubits }, (_, q) => {
            const y = wireY(q);
            return (
              <g key={`wire-${q}`}>
                <text
                  x={12}
                  y={y + 1}
                  fill="var(--muted)"
                  fontSize={11}
                  fontFamily="monospace"
                  dominantBaseline="middle"
                >
                  q{q}
                </text>
                <line
                  x1={LABEL_WIDTH}
                  y1={y}
                  x2={svgWidth - 12}
                  y2={y}
                  stroke="var(--border)"
                  strokeWidth={1.5}
                />
              </g>
            );
          })}

          {/* Column grid lines (faint) */}
          {Array.from({ length: totalCols }, (_, c) => {
            const x = colX(c);
            return (
              <line
                key={`col-${c}`}
                x1={x}
                y1={WIRE_Y_START}
                x2={x}
                y2={svgHeight - 8}
                stroke="var(--grid)"
                strokeWidth={0.5}
                strokeDasharray="2 4"
              />
            );
          })}

          {/* Gates */}
          {gates.map((gate) => {
            const def = GATE_DEFS[gate.type];
            const cx = colX(gate.column);
            const isSelected = gate.id === selectedGateId;
            const strokeColor = isSelected ? "var(--accent)" : def.color;
            const strokeWidth = isSelected ? 2.5 : 1.5;

            if (gate.type === "cx") {
              const cy0 = wireY(gate.targets[0]);
              const cy1 = wireY(gate.targets[1]);
              return (
                <g
                  key={gate.id}
                  onMouseDown={(e) => handleGateMouseDown(gate.id, e)}
                  style={{ cursor: "grab" }}
                >
                  {/* Vertical connector */}
                  <line
                    x1={cx}
                    y1={cy0}
                    x2={cx}
                    y2={cy1}
                    stroke={strokeColor}
                    strokeWidth={strokeWidth}
                  />
                  {/* Control dot */}
                  <circle
                    cx={cx}
                    cy={cy0}
                    r={5}
                    fill={def.color}
                    stroke={strokeColor}
                    strokeWidth={strokeWidth}
                  />
                  {/* Target (circled plus) */}
                  <circle
                    cx={cx}
                    cy={cy1}
                    r={12}
                    fill="none"
                    stroke={strokeColor}
                    strokeWidth={strokeWidth}
                  />
                  <line
                    x1={cx - 8}
                    y1={cy1}
                    x2={cx + 8}
                    y2={cy1}
                    stroke={strokeColor}
                    strokeWidth={1.5}
                  />
                  <line
                    x1={cx}
                    y1={cy1 - 8}
                    x2={cx}
                    y2={cy1 + 8}
                    stroke={strokeColor}
                    strokeWidth={1.5}
                  />
                </g>
              );
            }

            // Single-qubit gate
            const cy = wireY(gate.targets[0]);
            const half = GATE_SIZE / 2;

            if (gate.type === "mz") {
              return (
                <g
                  key={gate.id}
                  onMouseDown={(e) => handleGateMouseDown(gate.id, e)}
                  style={{ cursor: "grab" }}
                >
                  <rect
                    x={cx - half}
                    y={cy - half}
                    width={GATE_SIZE}
                    height={GATE_SIZE}
                    rx={4}
                    fill="var(--panel)"
                    stroke={strokeColor}
                    strokeWidth={strokeWidth}
                  />
                  {/* Meter arc */}
                  <path
                    d={`M${cx - 8} ${cy + 6} A 10 10 0 0 1 ${cx + 8} ${cy + 6}`}
                    fill="none"
                    stroke={def.color}
                    strokeWidth={1.5}
                  />
                  {/* Meter needle */}
                  <line
                    x1={cx}
                    y1={cy + 6}
                    x2={cx + 6}
                    y2={cy - 6}
                    stroke={def.color}
                    strokeWidth={1.5}
                  />
                </g>
              );
            }

            return (
              <g
                key={gate.id}
                onMouseDown={(e) => handleGateMouseDown(gate.id, e)}
                style={{ cursor: "grab" }}
              >
                <rect
                  x={cx - half}
                  y={cy - half}
                  width={GATE_SIZE}
                  height={GATE_SIZE}
                  rx={4}
                  fill="var(--panel)"
                  stroke={strokeColor}
                  strokeWidth={strokeWidth}
                />
                <text
                  x={cx}
                  y={cy + 1}
                  fill={def.color}
                  fontSize={14}
                  fontWeight="bold"
                  fontFamily="monospace"
                  textAnchor="middle"
                  dominantBaseline="middle"
                >
                  {def.label}
                </text>
              </g>
            );
          })}

          {/* CX placement hint: first click done, waiting for target */}
          {placingGateType === "cx" && placingCxControl !== null && (
            <circle
              cx={LABEL_WIDTH + 16}
              cy={wireY(placingCxControl)}
              r={6}
              fill={GATE_DEFS.cx.color}
              opacity={0.5}
            />
          )}
        </svg>
      </div>

      {/* Status bar */}
      <div className="flex items-center gap-3 border-t border-[var(--border)] bg-[var(--panel)] px-3 py-1 text-[10px] text-[var(--muted)]">
        <span>{numQubits} qubit{numQubits !== 1 ? "s" : ""}</span>
        <span>{gates.length} gate{gates.length !== 1 ? "s" : ""}</span>
        {placingGateType && (
          <span className="text-[var(--accent)]">
            Click wire to place {GATE_DEFS[placingGateType].label}
            {placingGateType === "cx" && placingCxControl === null && " (control qubit)"}
            {placingGateType === "cx" && placingCxControl !== null && ` (target qubit, control=q${placingCxControl})`}
          </span>
        )}
        {selectedGateId && (
          <span className="text-amber-400">
            Selected -- press Delete to remove, Esc to deselect
          </span>
        )}
      </div>
    </div>
  );
};

export default CircuitBuilder;
