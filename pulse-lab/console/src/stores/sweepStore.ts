import { create } from "zustand";
import type { ArchitectureType } from "./experimentStore";
import type { Heatmap2D } from "../data/experimentData";

export interface SweepTemplate {
  name: string;
  description?: string;
  sweep?: string;
  fit?: string;
  architecture?: ArchitectureType | ArchitectureType[] | "generic";
  outerParam: string;
  innerParam: string;
  outerStart: number;
  outerStop: number;
  outerPoints: number;
  innerStart: number;
  innerStop: number;
  innerPoints: number;
  tags?: string[];
}

interface SweepState {
  activeTemplate: SweepTemplate | null;
  sweepHeatmap: Heatmap2D | null;
  applyTemplate: (template: SweepTemplate) => void;
  clearTemplate: () => void;
  setSweepHeatmap: (data: Heatmap2D | null) => void;
}

export const useSweepStore = create<SweepState>((set) => ({
  activeTemplate: null,
  sweepHeatmap: null,
  applyTemplate: (template) => set({ activeTemplate: template }),
  clearTemplate: () => set({ activeTemplate: null }),
  setSweepHeatmap: (data) => set({ sweepHeatmap: data }),
}));
