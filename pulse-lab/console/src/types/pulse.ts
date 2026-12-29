/**
 * NVQConsole Pulse Types
 *
 * These interfaces MIRROR the cudaq-pulse C++ structs exactly.
 * Do not add fields that don't exist in the C++ source.
 *
 * Source files:
 * - pulse_schedule.h: DriveEvent, PulseSegment, PulseSchedule
 * - iq_discriminator.h: IQPoint, IQCalibrationData
 * - pulse_telemetry.h: PulseTelemetry
 * - pulse_qpu_descriptor.h: DriveLine, QubitParams, PulseQPUModel
 * - backend_config.h: BackendConfig, ReadoutType
 */

// ============================================================================
// From pulse_schedule.h
// ============================================================================

export enum InterpolationType {
  CONSTANT = 0,
  LINEAR = 1,
  CUBIC = 2,
}

export interface DriveEvent {
  qubit: number;
  amplitude_ghz: number;
  amplitude_q_ghz: number;
  frequency_ghz: number;
  phase_offset: number;
  start_sample: number;
  duration_samples: number;
  interpolation: InterpolationType;
  envelope_i?: number[];
  envelope_q?: number[];
}

export interface PulseSegment {
  drives: DriveEvent[];
  duration_samples: number;
  affected_qubits: number[];
  is_measurement: boolean;
  measurement_qubit: number;
}

export interface PulseSchedule {
  segments: PulseSegment[];
}

// ============================================================================
// From iq_discriminator.h
// ============================================================================

export enum DiscriminatorType {
  THRESHOLD = 0,
  RAW_IQ = 1,
  ML_CLASSIFIER = 2,
  LDA = 3,
}

export interface IQPoint {
  i: number;
  q: number;
}

export interface IQCalibrationData {
  center_0: IQPoint;
  center_1: IQPoint;
  noise_sigma: number;
  threshold_angle: number;
  threshold_offset: number;
  fidelity_0: number;
  fidelity_1: number;
}

// ============================================================================
// From pulse_telemetry.h
// ============================================================================

export interface PulseTelemetry {
  hamiltonian_cache_hits: number;
  hamiltonian_cache_misses: number;
  propagator_cache_hits: number;
  propagator_cache_misses: number;
  total_evolution_time_us: number;
  hamiltonian_build_time_us: number;
  matrix_exp_time_us: number;
  unitary_apply_time_us: number;
  decoherence_time_us: number;
  measurement_time_us: number;
  num_segments_executed: number;
  num_measurements: number;
  num_resets: number;
  num_matrix_exponentials: number;
}

// ============================================================================
// From pulse_qpu_descriptor.h
// ============================================================================

export interface QubitParams {
  t1_us: number;
  t2_us: number;
  frequency_ghz: number;
  anharmonicity_ghz: number;
}

export interface DriveLine {
  name: string;
  frequency_ghz: number;
  max_amplitude: number;
  targets: number[];
  is_readout: boolean;
  readout_fidelity: number;
}

export interface PulseQPUModel {
  name: string;
  description: string;
  num_qubits: number;
  drives: DriveLine[];
  qubit_params: QubitParams[];
  sample_rate_ghz: number;
  use_rwa: boolean;
}

// ============================================================================
// From backend_config.h
// ============================================================================

export enum ReadoutType {
  IQ = 0,
  VOLTAGE = 1,
  BITSTRING = 2,
}

export enum BackendType {
  TRANSMON = 0,
  FLUXONIUM = 1,
  TIMING_MOCK = 2,
  CUSTOM = 3,
  SPIN_QUBIT = 4,
  CAT_QUBIT = 5,
  NV_CENTER = 6,
  DIAMOND = 7,
  TOPOLOGICAL = 8,
  ELECTRON_HELIUM = 9,
}

export interface BackendConfig {
  type: BackendType;
  num_qubits: number;
  seed: number;
}

// ============================================================================
// NVQConsole-specific (WebSocket streaming)
// ============================================================================

export type WSMessageType =
  | 'state_update'
  | 'measurement'
  | 'segment_complete'
  | 'experiment_complete'
  | 'experiment_progress'
  | 'experiment_result'
  | 'error';

export interface StateUpdateMessage {
  type: 'state_update';
  time_ns: number;
  populations: number[];
  active_drives: DriveEvent[];
}

export interface MeasurementMessage {
  type: 'measurement';
  qubit: number;
  result: 0 | 1;
  iq: IQPoint;
  time_ns: number;
}

export interface SegmentCompleteMessage {
  type: 'segment_complete';
  segment_index: number;
  duration_ns: number;
}

export interface ExperimentCompleteMessage {
  type: 'experiment_complete';
  total_time_ns: number;
  shots_completed: number;
  telemetry: PulseTelemetry;
}

export interface ExperimentProgressMessage {
  type: 'experiment_progress';
  experiment_type: string;
  status: string;
  progress: number;
}

export interface ExperimentResultMessage {
  type: 'experiment_result';
  experiment_type: string;
  status: 'completed' | 'error';
  data?: Record<string, unknown>;
  error?: string;
}

export type WSMessage =
  | StateUpdateMessage
  | MeasurementMessage
  | SegmentCompleteMessage
  | ExperimentCompleteMessage
  | ExperimentProgressMessage
  | ExperimentResultMessage;
