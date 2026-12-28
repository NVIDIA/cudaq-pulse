import type {
  ExperimentConfig,
  ExperimentResult,
  CompiledPulse,
  SimulationResult,
  CalibrationType,
  CalibrationParams,
  CalibrationResult,
  StimCircuitConfig,
  StimResult,
  DecoderResult,
  DeviceTopology,
  CalibrationSnapshot,
  BackendStatus,
} from "../types/backend";
import type { PulseSchedule } from "../types/pulse";

export interface BackendService {
  getStatus(): Promise<BackendStatus>;

  runExperiment(config: ExperimentConfig): Promise<ExperimentResult>;
  pauseExperiment(): Promise<void>;
  resumeExperiment(): Promise<void>;
  resetExperiment(): Promise<void>;

  compilePulse(schedule: PulseSchedule): Promise<CompiledPulse>;
  simulatePulse(schedule: PulseSchedule): Promise<SimulationResult>;

  runCalibration(type: CalibrationType, params: CalibrationParams): Promise<CalibrationResult>;

  runStimCircuit(config: StimCircuitConfig): Promise<StimResult>;
  decodeEvents(
    events: Array<{ shot_index: number; detectors: number[]; observable_flip: boolean }>,
    decoder: string,
  ): Promise<DecoderResult>;

  getDeviceTopology(): Promise<DeviceTopology>;
  getCalibrationData(): Promise<CalibrationSnapshot>;
}
