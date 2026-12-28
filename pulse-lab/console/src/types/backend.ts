import type { PulseSchedule, PulseTelemetry } from "./pulse";
import type { ArchitectureType } from "../stores/experimentStore";

export interface ExperimentConfig {
  schedule: PulseSchedule;
  architecture: ArchitectureType;
  shots: number;
  speed: number;
  target: string;
}

export interface ExperimentResult {
  status: "completed" | "error";
  telemetry: PulseTelemetry | null;
  shotsCompleted: number;
  errorMessage?: string;
}

export interface CompiledPulse {
  schedule: PulseSchedule;
  totalDurationNs: number;
  channelCount: number;
  warnings: string[];
}

export interface SimulationResult {
  populations: number[];
  iqPoints: Array<{ i: number; q: number }>;
  fidelity: number;
  leakage: number;
}

export type CalibrationType =
  | "t1"
  | "t2_ramsey"
  | "t2_echo"
  | "rabi"
  | "resonator_spectroscopy"
  | "two_tone"
  | "allxy"
  | "drag_calibration"
  | "readout_optimization"
  | "randomized_benchmarking";

export interface CalibrationParams {
  qubit: number;
  startValue: number;
  stopValue: number;
  numPoints: number;
  averages: number;
}

export interface CalibrationResult {
  data: Array<{ x: number; y: number }>;
  fitParams: Record<string, number>;
  extractedValue: number;
  unit: string;
  fitModel: string;
}

export interface StimCircuitConfig {
  circuit: string;
  shots: number;
  decoder?: string;
}

export interface StimResult {
  detectionEvents: Array<{
    shot_index: number;
    detectors: number[];
    observable_flip: boolean;
  }>;
  totalShots: number;
  logicalErrorRate: number;
  decoderUsed: string;
}

export interface DecoderResult {
  corrections: Array<{ shot: number; correction: number[] }>;
  logicalErrorRate: number;
  averageDecodingTimeUs: number;
  decoderName: string;
}

export interface DeviceTopology {
  numQubits: number;
  couplingMap: [number, number][];
  qubitFrequencies: number[];
  t1Values: number[];
  t2Values: number[];
  gateErrors: Record<string, number>;
}

export interface CalibrationSnapshot {
  timestamp: string;
  qubitParams: Array<{
    index: number;
    t1_us: number;
    t2_us: number;
    frequency_ghz: number;
    readoutError: number;
    anharmonicity_mhz: number;
  }>;
  gateErrors: Record<string, { error: number; length_ns: number }>;
}

export interface BackendStatus {
  connected: boolean;
  mode: "demo" | "simulation" | "hardware";
  backendName: string;
  version?: string;
}
