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

export interface CudaqExperimentRequest {
  type: string;
  params: Record<string, unknown>;
}

export interface CudaqExperimentResponse {
  status: "completed" | "error";
  experiment_type: string;
  data: Record<string, unknown>;
  error?: string;
}

export class CudaqBackend implements BackendService {
  private baseUrl: string;

  constructor(baseUrl: string = "http://localhost:8080") {
    this.baseUrl = baseUrl;
  }

  async getStatus(): Promise<BackendStatus> {
    try {
      const res = await fetch(`${this.baseUrl}/api/status`);
      if (!res.ok) throw new Error(res.statusText);
      return await res.json();
    } catch {
      return { connected: false, mode: "simulation", backendName: "CUDA-Q" };
    }
  }

  async runExperiment(config: ExperimentConfig): Promise<ExperimentResult> {
    const res = await fetch(`${this.baseUrl}/api/experiments/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        type: "rabi",
        params: {
          mode: "time_trace",
          drive_amplitude_ghz: 0.05,
          num_points: 200,
          duration: 200,
        },
      }),
    });
    if (!res.ok) throw new Error(`Experiment failed: ${res.statusText}`);
    const result = await res.json();
    return {
      status: result.status === "completed" ? "completed" : "error",
      telemetry: null,
      shotsCompleted: result.data?.population?.length ?? 0,
      errorMessage: result.error,
    };
  }

  async runCudaqExperiment(
    request: CudaqExperimentRequest,
  ): Promise<CudaqExperimentResponse> {
    const res = await fetch(`${this.baseUrl}/api/experiments/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (!res.ok) throw new Error(`Experiment failed: ${res.statusText}`);
    return res.json();
  }

  async getAvailableExperiments(): Promise<string[]> {
    try {
      const res = await fetch(`${this.baseUrl}/api/experiments/available`);
      if (!res.ok) return [];
      const data = await res.json();
      return data.experiments ?? [];
    } catch {
      return [];
    }
  }

  async pauseExperiment(): Promise<void> {
    // Streaming control via WebSocket; no-op for REST
  }

  async resumeExperiment(): Promise<void> {
    // Streaming control via WebSocket; no-op for REST
  }

  async resetExperiment(): Promise<void> {
    // Streaming control via WebSocket; no-op for REST
  }

  async compilePulse(_schedule: PulseSchedule): Promise<CompiledPulse> {
    throw new Error("Pulse compilation not yet implemented");
  }

  async simulatePulse(schedule: PulseSchedule): Promise<SimulationResult> {
    const result = await this.runCudaqExperiment({
      type: "rabi",
      params: { mode: "time_trace", num_points: 200, duration: 200 },
    });
    const pops = (result.data?.population as number[]) ?? [];
    return {
      populations: pops,
      iqPoints: [],
      fidelity: pops.length > 0 ? Math.max(...pops) : 0,
      leakage: 0,
    };
  }

  async runCalibration(
    type: CalibrationType,
    params: CalibrationParams,
  ): Promise<CalibrationResult> {
    const result = await this.runCudaqExperiment({
      type,
      params: { ...params },
    });
    if (result.status === "error") {
      throw new Error(result.error ?? "Calibration failed");
    }
    const xArr = (result.data?.amplitudes ?? result.data?.time ?? []) as number[];
    const yArr = (result.data?.population ?? []) as number[];
    return {
      data: xArr.map((x, i) => ({ x, y: yArr[i] ?? 0 })),
      fitParams: {},
      extractedValue: 0,
      unit: "",
      fitModel: result.data?.metadata
        ? String((result.data.metadata as Record<string, unknown>).experiment ?? "")
        : "",
    };
  }

  async runStimCircuit(_config: StimCircuitConfig): Promise<StimResult> {
    // Out-of-scope for controller realism: STIM integration is a QEC-level concern.
    throw new Error("STIM circuits not yet implemented via CUDA-Q backend");
  }

  async decodeEvents(
    _events: Array<{ shot_index: number; detectors: number[]; observable_flip: boolean }>,
    _decoder: string,
  ): Promise<DecoderResult> {
    // Out-of-scope for controller realism: QEC decoding is a QEC-level concern.
    throw new Error("QEC decoding not yet implemented via CUDA-Q backend");
  }

  async getDeviceTopology(): Promise<DeviceTopology> {
    const res = await fetch(`${this.baseUrl}/api/topology`);
    if (!res.ok) throw new Error("Failed to fetch topology");
    const model = await res.json();
    return {
      numQubits: model.num_qubits,
      couplingMap: [],
      qubitFrequencies: model.qubit_params?.map(
        (p: { frequency_ghz: number }) => p.frequency_ghz,
      ) ?? [],
      t1Values: model.qubit_params?.map(
        (p: { t1_us: number }) => p.t1_us,
      ) ?? [],
      t2Values: model.qubit_params?.map(
        (p: { t2_us: number }) => p.t2_us,
      ) ?? [],
      gateErrors: {},
    };
  }

  async getCalibrationData(): Promise<CalibrationSnapshot> {
    const res = await fetch(`${this.baseUrl}/api/calibration`);
    if (!res.ok) throw new Error("Failed to fetch calibration");
    const cal = await res.json();
    return {
      timestamp: new Date().toISOString(),
      qubitParams: (cal.qubit_frequencies_ghz ?? []).map(
        (freq: number, i: number) => ({
          index: i,
          t1_us: 50 + 2 * i,
          t2_us: 40 + 1.5 * i,
          frequency_ghz: freq,
          readoutError: 0.02,
          anharmonicity_mhz: -330,
        }),
      ),
      gateErrors: {},
    };
  }
}
