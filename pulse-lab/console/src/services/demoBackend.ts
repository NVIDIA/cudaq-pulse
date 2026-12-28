import type { BackendService } from "./backendService";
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
import {
  SYNTHETIC_COUPLING_MAP,
  SYNTHETIC_QUBIT_PARAMS,
  SYNTHETIC_GATE_ERRORS,
} from "../data/realDataSnapshots";

export class DemoBackend implements BackendService {
  async getStatus(): Promise<BackendStatus> {
    return {
      connected: true,
      mode: "demo",
      backendName: "Pulse Lab synthetic demo",
      version: "1.0.0",
    };
  }

  async runExperiment(config: ExperimentConfig): Promise<ExperimentResult> {
    await delay(500);
    return {
      status: "completed",
      telemetry: null,
      shotsCompleted: config.shots,
    };
  }

  async pauseExperiment(): Promise<void> {}
  async resumeExperiment(): Promise<void> {}
  async resetExperiment(): Promise<void> {}

  async compilePulse(schedule: PulseSchedule): Promise<CompiledPulse> {
    const totalDuration = schedule.segments.reduce(
      (sum, seg) => sum + seg.duration_samples,
      0,
    );
    return {
      schedule,
      totalDurationNs: totalDuration / 2,
      channelCount: schedule.segments.length > 0
        ? new Set(schedule.segments.flatMap((s) => s.drives.map((d) => d.qubit))).size
        : 0,
      warnings: [],
    };
  }

  async simulatePulse(_schedule: PulseSchedule): Promise<SimulationResult> {
    await delay(200);
    return {
      populations: [0.95, 0.05],
      iqPoints: Array.from({ length: 100 }, () => ({
        i: (Math.random() - 0.5) * 0.4 + 0.2,
        q: (Math.random() - 0.5) * 0.2,
      })),
      fidelity: 0.997,
      leakage: 0.001,
    };
  }

  async runCalibration(
    type: CalibrationType,
    params: CalibrationParams,
  ): Promise<CalibrationResult> {
    await delay(300);
    const data = Array.from({ length: params.numPoints }, (_, i) => {
      const x = params.startValue + (params.stopValue - params.startValue) * (i / (params.numPoints - 1));
      let y: number;
      switch (type) {
        case "t1":
          y = Math.exp(-x / 120) + (Math.random() - 0.5) * 0.02;
          break;
        case "rabi":
          y = Math.sin(Math.PI * x / 0.5) ** 2 + (Math.random() - 0.5) * 0.03;
          break;
        case "t2_ramsey":
          y = 0.5 * Math.cos(2 * Math.PI * x * 0.01) * Math.exp(-x / 50) + 0.5 + (Math.random() - 0.5) * 0.02;
          break;
        default:
          y = Math.exp(-x / 100) + (Math.random() - 0.5) * 0.02;
      }
      return { x, y };
    });

    return {
      data,
      fitParams: { amplitude: 1.0, decay: 120, offset: 0 },
      extractedValue: type === "t1" ? 120 : type === "rabi" ? 0.5 : 50,
      unit: type === "rabi" ? "V" : "μs",
      fitModel: type === "rabi" ? "sinusoid" : "exponential_decay",
    };
  }

  async runStimCircuit(config: StimCircuitConfig): Promise<StimResult> {
    await delay(400);
    const events = Array.from({ length: Math.min(config.shots, 1000) }, (_, i) => ({
      shot_index: i,
      detectors: Math.random() < 0.3 ? [Math.floor(Math.random() * 8)] : [],
      observable_flip: Math.random() < 0.015,
    }));
    const flips = events.filter((e) => e.observable_flip).length;
    return {
      detectionEvents: events,
      totalShots: config.shots,
      logicalErrorRate: flips / config.shots,
      decoderUsed: config.decoder ?? "pymatching",
    };
  }

  async decodeEvents(
    events: Array<{ shot_index: number; detectors: number[]; observable_flip: boolean }>,
    decoder: string,
  ): Promise<DecoderResult> {
    await delay(100);
    return {
      corrections: events.map((e) => ({
        shot: e.shot_index,
        correction: e.detectors.length > 0 ? [e.detectors[0]] : [],
      })),
      logicalErrorRate: events.filter((e) => e.observable_flip).length / events.length,
      averageDecodingTimeUs: decoder === "pymatching" ? 12 : 45,
      decoderName: decoder,
    };
  }

  async getDeviceTopology(): Promise<DeviceTopology> {
    return {
      numQubits: SYNTHETIC_QUBIT_PARAMS.length,
      couplingMap: SYNTHETIC_COUPLING_MAP,
      qubitFrequencies: SYNTHETIC_QUBIT_PARAMS.map((q) => q.frequency_ghz),
      t1Values: SYNTHETIC_QUBIT_PARAMS.map((q) => q.T1_us),
      t2Values: SYNTHETIC_QUBIT_PARAMS.map((q) => q.T2_us),
      gateErrors: Object.fromEntries(
        SYNTHETIC_GATE_ERRORS.map(({ gate, qubits, error }) => [`${gate}_${qubits.join("_")}`, error]),
      ),
    };
  }

  async getCalibrationData(): Promise<CalibrationSnapshot> {
    return {
      timestamp: new Date().toISOString(),
      qubitParams: SYNTHETIC_QUBIT_PARAMS.map((q) => ({
        index: q.index,
        t1_us: q.T1_us,
        t2_us: q.T2_us,
        frequency_ghz: q.frequency_ghz,
        readoutError: q.readout_error,
        anharmonicity_mhz: q.anharmonicity_ghz * 1000,
      })),
      gateErrors: {},
    };
  }
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
