import { create } from "zustand";
import type {
  DriveEvent,
  IQPoint,
  PulseQPUModel,
  PulseSchedule,
  PulseTelemetry,
  WSMessage,
} from "../types/pulse";
import type { ExperimentSummary } from "../types/experiment";

export type Theme = "nvidia" | "nvidia-light" | "nvidia-retro";
export type FontScale = 0.875 | 1 | 1.125;
export type LearnerMode = "learner" | "research";
export type ConnectionStatus =
  | "disconnected"
  | "connecting"
  | "connected"
  | "error";
export type ExperimentStatus = "idle" | "running" | "paused" | "completed" | "error";
export type ArchitectureType = "superconducting" | "ion-trap" | "neutral-atom" | "photonic" | "spin-qubit" | "cat-qubit" | "nv-center" | "diamond" | "topological" | "electron-helium";
export type TargetType = "Simulator" | "Hardware" | "QCCD-Simulator" | "Ion-Trap-Hardware" | "Spin-Qubit-Hardware" | "Cat-Qubit-Hardware" | "NV-Center-Hardware" | "Diamond-Hardware" | "Topological-Hardware" | "Electron-Helium-Hardware";

interface PopulationHistoryPoint {
  time_ns: number;
  values: number[];
}

interface WaveformFocus {
  segmentIndex: number;
  qubit?: number;
  lineType?: "drive" | "readout";
  source?: "schedule" | "circuit";
  issuedAt: number;
}

export interface CudaqExperimentResult {
  experiment_type: string;
  status: "running" | "completed" | "error";
  progress?: number;
  data?: Record<string, unknown>;
  error?: string;
  receivedAt: number;
}

type CompilerExperiment = {
  path: string;
  dirty: boolean;
  capture?: { payload: string; captured_sources: Array<{ path: string; text: string }> };
};

interface ExperimentState {
  status: ExperimentStatus;
  connectionStatus: ConnectionStatus;
  schedule: PulseSchedule | null;
  qpuModel: PulseQPUModel | null;
  telemetry: PulseTelemetry | null;
  timeNs: number;
  populations: number[];
  populationHistory: PopulationHistoryPoint[];
  activeDrives: DriveEvent[];
  iqPoints: IQPoint[];
  shotsCompleted: number;
  shotsTotal: number;
  speed: number;
  target: TargetType;
  architecture: ArchitectureType;
  theme: Theme;
  fontScale: FontScale;
  workspaceRecipe: string;
  compilerExperiment?: CompilerExperiment;
  experiments: ExperimentSummary[];
  errors: string[];
  waveformFocus: WaveformFocus | null;
  cudaqResult: CudaqExperimentResult | null;
  cudaqAvailable: boolean;
  copilotOpen: boolean;
  copilotNotifications: number;
  learnPanelTopic: string | null;
  setCudaqResult: (result: CudaqExperimentResult | null) => void;
  setCudaqAvailable: (available: boolean) => void;
  runCudaqExperiment: (type: string, params: Record<string, unknown>) => void;
  setLearnPanelTopic: (topic: string | null) => void;
  setSchedule: (schedule: PulseSchedule) => void;
  setQpuModel: (model: PulseQPUModel) => void;
  setTelemetry: (telemetry: PulseTelemetry | null) => void;
  setExperiments: (experiments: ExperimentSummary[]) => void;
  setConnectionStatus: (status: ConnectionStatus) => void;
  setStatus: (status: ExperimentStatus) => void;
  setSpeed: (speed: number) => void;
  setTarget: (target: TargetType) => void;
  setArchitecture: (arch: ArchitectureType) => void;
  setTheme: (theme: Theme) => void;
  setFontScale: (scale: FontScale) => void;
  setWorkspaceRecipe: (path: string) => void;
  setCompilerExperiment: (experiment: CompilerExperiment) => void;
  sendControl: (action: "pause" | "resume" | "reset" | "run", speed?: number) => void;
  setSendControl: (
    sender: (action: "pause" | "resume" | "reset" | "run", speed?: number) => void
  ) => void;
  setWaveformFocus: (focus: Omit<WaveformFocus, "issuedAt">) => void;
  clearWaveformFocus: () => void;
  resetExperiment: () => void;
  applyWSMessage: (message: WSMessage) => void;
  addError: (message: string) => void;
  clearErrors: () => void;
  setCopilotOpen: (open: boolean) => void;
  setCopilotNotifications: (n: number) => void;
  learnerMode: LearnerMode;
  setLearnerMode: (mode: LearnerMode) => void;
}

function readStored(key: string): string | null {
  try {
    return typeof window.localStorage?.getItem === "function" ? window.localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function writeStored(key: string, value: string) {
  try {
    if (typeof window.localStorage?.setItem === "function") window.localStorage.setItem(key, value);
  } catch { /* The in-memory preference still applies. */ }
}

const resolveTheme = (): Theme => {
  if (typeof window === "undefined") {
    return "nvidia";
  }
  const stored = readStored("nvqconsole.theme");
  if (
    stored === "nvidia" ||
    stored === "nvidia-light" ||
    stored === "nvidia-retro"
  ) {
    return stored;
  }
  return "nvidia";
};

const resolveFontScale = (): FontScale => {
  try {
    const scale = window.localStorage.getItem("pulse-console.fontScale");
    if (scale === "0.875") return 0.875;
    if (scale === "1.125") return 1.125;
  } catch { /* Storage may be unavailable. */ }
  return 1;
};

const resolveLearnerMode = (): LearnerMode => {
  if (typeof window === "undefined") {
    return "learner";
  }
  const stored = readStored("nvqconsole.learnerMode");
  if (stored === "learner" || stored === "research") {
    return stored;
  }
  return "learner";
};

/**
 * Global experiment store for schedules, telemetry, and UI state.
 */
export const useExperimentStore = create<ExperimentState>((set, get) => ({
  status: "idle",
  connectionStatus: "disconnected",
  schedule: null,
  qpuModel: null,
  telemetry: null,
  timeNs: 0,
  populations: [],
  populationHistory: [],
  activeDrives: [],
  iqPoints: [],
  shotsCompleted: 0,
  shotsTotal: 1000,
  speed: 1,
  target: "Simulator",
  architecture: "superconducting",
  theme: resolveTheme(),
  fontScale: resolveFontScale(),
  workspaceRecipe: "",
  setWorkspaceRecipe: (workspaceRecipe) => set({ workspaceRecipe }),
  setCompilerExperiment: (compilerExperiment) => set({ compilerExperiment }),
  experiments: [],
  errors: [],
  waveformFocus: null,
  cudaqResult: null,
  cudaqAvailable: false,
  copilotOpen: false,
  copilotNotifications: 0,
  learnPanelTopic: null,
  setCudaqResult: (result) => set({ cudaqResult: result }),
  setCudaqAvailable: (available) => set({ cudaqAvailable: available }),
  runCudaqExperiment: (_type, _params) => {
    // Intentionally empty: experiment execution is handled by useExperiment hook
    // when the CUDA-Q backend is connected. This store method exists only for
    // interface compatibility.
  },
  setLearnPanelTopic: (topic) => set({ learnPanelTopic: topic }),
  sendControl: () => {},
  setSendControl: (sender) => set({ sendControl: sender }),
  setSchedule: (schedule) => set({ schedule }),
  setQpuModel: (model) => set({ qpuModel: model }),
  setTelemetry: (telemetry) => set({ telemetry }),
  setExperiments: (experiments) => set({ experiments }),
  setConnectionStatus: (connectionStatus) => set({ connectionStatus }),
  setStatus: (status) => set({ status }),
  setSpeed: (speed) => set({ speed }),
  setTarget: (target) => set({ target }),
  setArchitecture: (architecture) => set({ architecture }),
  setWaveformFocus: (focus) =>
    set({
      waveformFocus: {
        ...focus,
        issuedAt: Date.now(),
      },
    }),
  clearWaveformFocus: () => set({ waveformFocus: null }),
  setTheme: (theme) => {
    if (typeof window !== "undefined") {
      writeStored("nvqconsole.theme", theme);
    }
    set({ theme });
  },
  setFontScale: (fontScale) => {
    try {
      window.localStorage.setItem("pulse-console.fontScale", String(fontScale));
    } catch { /* The in-memory preference still applies. */ }
    set({ fontScale });
  },
  resetExperiment: () =>
    set({
      status: "idle",
      timeNs: 0,
      populations: [],
      populationHistory: [],
      activeDrives: [],
      iqPoints: [],
      shotsCompleted: 0,
      telemetry: null,
    }),
  applyWSMessage: (message) =>
    set((state) => {
      if (state.status === "paused" && message.type === "state_update") {
        return {};
      }
      switch (message.type) {
        case "state_update": {
          const history = [
            ...state.populationHistory,
            { time_ns: message.time_ns, values: message.populations },
          ].slice(-120);
          return {
            timeNs: message.time_ns,
            populations: message.populations,
            activeDrives: message.active_drives,
            populationHistory: history,
            status: state.status === "idle" ? "running" : state.status,
          };
        }
        case "measurement": {
          const points = [...state.iqPoints, message.iq].slice(-500);
          return {
            iqPoints: points,
            shotsCompleted: state.shotsCompleted + 1,
          };
        }
        case "segment_complete": {
          return {};
        }
        case "experiment_complete": {
          return {
            status: "completed",
            telemetry: message.telemetry,
            shotsCompleted: message.shots_completed,
          };
        }
        case "experiment_progress": {
          return {
            cudaqResult: {
              experiment_type: message.experiment_type,
              status: "running" as const,
              progress: message.progress,
              receivedAt: Date.now(),
            },
          };
        }
        case "experiment_result": {
          return {
            cudaqResult: {
              experiment_type: message.experiment_type,
              status: message.status,
              data: message.data,
              error: message.error,
              receivedAt: Date.now(),
            },
          };
        }
        default:
          return {};
      }
    }),
  addError: (message) => set((state) => ({ errors: [...state.errors, message] })),
  clearErrors: () => set({ errors: [] }),
  setCopilotOpen: (open) => set({ copilotOpen: open }),
  setCopilotNotifications: (n) => set({ copilotNotifications: n }),
  learnerMode: resolveLearnerMode(),
  setLearnerMode: (mode) => {
    if (typeof window !== "undefined") {
      writeStored("nvqconsole.learnerMode", mode);
    }
    set({ learnerMode: mode });
  },
}));
