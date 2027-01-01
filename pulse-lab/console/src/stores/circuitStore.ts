import { create } from "zustand";
import type { SourceLanguage } from "./compilerStore";

export type GateType = "h" | "x" | "cx" | "mz";

export interface CircuitGate {
  id: string;
  type: GateType;
  targets: number[];
  column: number;
}

export const GATE_DEFS: Record<
  GateType,
  { label: string; qubits: number; color: string; description: string }
> = {
  h: { label: "H", qubits: 1, color: "#38bdf8", description: "Hadamard" },
  x: { label: "X", qubits: 1, color: "#76b900", description: "Pauli-X (NOT)" },
  cx: { label: "CX", qubits: 2, color: "#f59e0b", description: "CNOT" },
  mz: { label: "M", qubits: 1, color: "#a855f7", description: "Measure Z" },
};

interface CircuitState {
  numQubits: number;
  gates: CircuitGate[];
  builderActive?: boolean;
  synced: boolean;
  selectedGateId: string | null;
  placingGateType: GateType | null;
  placingCxControl: number | null;

  addQubit: () => void;
  removeQubit: () => void;
  addGate: (type: GateType, targets: number[], column?: number) => void;
  removeGate: (id: string) => void;
  moveGate: (id: string, newColumn: number, newTargets?: number[]) => void;
  selectGate: (id: string | null) => void;
  deleteSelected: () => void;
  setBuilderActive: (active: boolean) => void;
  setSynced: (synced: boolean) => void;
  setPlacingGateType: (type: GateType | null) => void;
  setPlacingCxControl: (qubit: number | null) => void;
  clear: () => void;
}

let _nextId = 1;
function nextGateId(): string {
  return `g${_nextId++}`;
}

function nextFreeColumn(gates: CircuitGate[], targets: number[]): number {
  let maxCol = -1;
  for (const g of gates) {
    if (g.targets.some((t) => targets.includes(t))) {
      maxCol = Math.max(maxCol, g.column);
    }
  }
  return maxCol + 1;
}

// ---- Code generation ----

function gatesSorted(gates: CircuitGate[]): CircuitGate[] {
  return [...gates].sort((a, b) => a.column - b.column || a.targets[0] - b.targets[0]);
}

function toCpp(numQubits: number, gates: CircuitGate[]): string {
  const qnames = Array.from({ length: numQubits }, (_, i) => `q${i}`);
  const decl = qnames.map((n) => `    cudaq::qubit ${n};`).join("\n");
  const ops = gatesSorted(gates)
    .map((g) => {
      const t = g.targets.map((i) => qnames[i]);
      switch (g.type) {
        case "h": return `    h(${t[0]});`;
        case "x": return `    x(${t[0]});`;
        case "cx": return `    cx(${t[0]}, ${t[1]});`;
        case "mz": return `    mz(${t[0]});`;
      }
    })
    .join("\n");
  return `#include <cudaq.h>\n\nstruct circuit {\n  void operator()() __qpu__ {\n${decl}\n${ops}\n  }\n};`;
}

function toPython(numQubits: number, gates: CircuitGate[]): string {
  const alloc = Array.from(
    { length: numQubits },
    (_, i) => `    q${i} = cudaq.qubit()`,
  ).join("\n");
  const ops = gatesSorted(gates)
    .map((g) => {
      const t = g.targets.map((i) => `q${i}`);
      switch (g.type) {
        case "h": return `    h(${t[0]})`;
        case "x": return `    x(${t[0]})`;
        case "cx": return `    cx(${t[0]}, ${t[1]})`;
        case "mz": return `    mz(${t[0]})`;
      }
    })
    .join("\n");
  return `import cudaq\n\n@cudaq.kernel\ndef circuit():\n${alloc}\n${ops}\n`;
}

function toMlir(numQubits: number, gates: CircuitGate[]): string {
  const alloc = Array.from(
    { length: numQubits },
    (_, i) => `    %q${i} = quake.alloca !quake.ref`,
  ).join("\n");
  const ops = gatesSorted(gates)
    .map((g) => {
      switch (g.type) {
        case "h":
          return `    quake.h %q${g.targets[0]} : (!quake.ref) -> ()`;
        case "x":
          if (g.targets.length === 1)
            return `    quake.x %q${g.targets[0]} : (!quake.ref) -> ()`;
          return `    quake.x [%q${g.targets[0]}] %q${g.targets[1]} : (!quake.ref, !quake.ref) -> ()`;
        case "cx":
          return `    quake.x [%q${g.targets[0]}] %q${g.targets[1]} : (!quake.ref, !quake.ref) -> ()`;
        case "mz":
          return `    %r${g.targets[0]} = quake.mz %q${g.targets[0]} name "q${g.targets[0]}" : (!quake.ref) -> !quake.measure`;
      }
    })
    .join("\n");
  return `module {\n  func.func @circuit() attributes {"cudaq-kernel"} {\n${alloc}\n${ops}\n    return\n  }\n}`;
}

export function toSource(
  numQubits: number,
  gates: CircuitGate[],
  language: SourceLanguage,
): string {
  if (numQubits === 0) return "";
  switch (language) {
    case "cpp": return toCpp(numQubits, gates);
    case "python": return toPython(numQubits, gates);
    case "mlir": return toMlir(numQubits, gates);
  }
}

export const useCircuitStore = create<CircuitState>((set, get) => ({
  numQubits: 2,
  gates: [],
  builderActive: undefined,
  synced: true,
  selectedGateId: null,
  placingGateType: null,
  placingCxControl: null,

  addQubit: () =>
    set((s) => ({ numQubits: Math.min(s.numQubits + 1, 8) })),

  removeQubit: () =>
    set((s) => {
      const nq = Math.max(1, s.numQubits - 1);
      const gates = s.gates.filter((g) => g.targets.every((t) => t < nq));
      return { numQubits: nq, gates };
    }),

  addGate: (type, targets, column) => {
    const { gates } = get();
    const col = column ?? nextFreeColumn(gates, targets);
    set({
      gates: [...gates, { id: nextGateId(), type, targets, column: col }],
      placingGateType: null,
      placingCxControl: null,
    });
  },

  removeGate: (id) =>
    set((s) => ({
      gates: s.gates.filter((g) => g.id !== id),
      selectedGateId: s.selectedGateId === id ? null : s.selectedGateId,
    })),

  moveGate: (id, newColumn, newTargets) =>
    set((s) => ({
      gates: s.gates.map((g) =>
        g.id === id
          ? { ...g, column: newColumn, targets: newTargets ?? g.targets }
          : g,
      ),
    })),

  selectGate: (id) => set({ selectedGateId: id }),

  deleteSelected: () => {
    const { selectedGateId } = get();
    if (selectedGateId) {
      set((s) => ({
        gates: s.gates.filter((g) => g.id !== selectedGateId),
        selectedGateId: null,
      }));
    }
  },

  setBuilderActive: (builderActive) => set({ builderActive }),
  setSynced: (synced) => set({ synced }),
  setPlacingGateType: (placingGateType) =>
    set({ placingGateType, placingCxControl: null }),
  setPlacingCxControl: (placingCxControl) => set({ placingCxControl }),
  clear: () => set({ gates: [], selectedGateId: null }),
}));
