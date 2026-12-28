import { create } from "zustand";
import type { CircuitGate } from "./circuitStore";
import type { SourceLanguage, CompileTarget } from "./compilerStore";

export interface ProgramSnapshot {
  circuit: { numQubits: number; gates: CircuitGate[] };
  source: { code: string; language: SourceLanguage };
  compiled: { output: string; target: CompileTarget } | null;
  timestamp: number;
}

interface ProgramState {
  active: ProgramSnapshot | null;
  publish: (snapshot: ProgramSnapshot) => void;
  clear: () => void;
}

export const useProgramStore = create<ProgramState>((set) => ({
  active: null,
  publish: (snapshot) => set({ active: snapshot }),
  clear: () => set({ active: null }),
}));
