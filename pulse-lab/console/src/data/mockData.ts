/**
 * Embedded mock data for standalone demo mode.
 * This data is used when the backend API is unavailable (e.g., when running as a single HTML file).
 */

import type { PulseSchedule, PulseQPUModel, PulseTelemetry } from "../types/pulse";
import type { ExperimentSummary } from "../types/experiment";
import type { GpuStatsResponse } from "../types/system";

// Helper functions to generate realistic pulse envelopes
function gaussianEnvelope(points: number, amplitude: number, sigma?: number): number[] {
  const s = sigma ?? points / 4.0;
  const center = (points - 1) / 2.0;
  const result: number[] = [];
  for (let i = 0; i < points; i++) {
    result.push(amplitude * Math.exp(-Math.pow(i - center, 2) / (2 * s * s)));
  }
  return result;
}

function dragEnvelope(
  points: number,
  amplitude: number,
  sigma?: number,
  beta: number = 0.5
): { i: number[]; q: number[] } {
  const s = sigma ?? points / 4.0;
  const center = (points - 1) / 2.0;
  const envI: number[] = [];
  const envQ: number[] = [];
  for (let i = 0; i < points; i++) {
    const gauss = amplitude * Math.exp(-Math.pow(i - center, 2) / (2 * s * s));
    const deriv = gauss * (-(i - center) / (s * s));
    envI.push(gauss);
    envQ.push(beta * deriv);
  }
  return { i: envI, q: envQ };
}

function constantEnvelope(points: number, amplitude: number): number[] {
  return Array(points).fill(amplitude);
}

/**
 * Slepian (DPSS) pulse envelope - optimal for bandwidth-limited pulses
 * Approximation using a raised cosine window with tapered edges
 */
function slepianEnvelope(points: number, amplitude: number, bandwidth: number = 0.3): number[] {
  const result: number[] = [];
  const alpha = bandwidth * points;
  for (let i = 0; i < points; i++) {
    const t = (2 * i) / (points - 1) - 1; // normalized time [-1, 1]
    // Approximation of zeroth-order Slepian using Kaiser-like window
    const x = Math.sqrt(1 - t * t);
    const slepian = amplitude * Math.pow(Math.sin(Math.PI * alpha * x) / (Math.PI * alpha * x + 1e-10), 2);
    result.push(isNaN(slepian) ? amplitude : slepian);
  }
  return result;
}

/**
 * Flat-top pulse with smooth rise/fall (cosine tapered)
 */
function flatTopEnvelope(points: number, amplitude: number, riseRatio: number = 0.15): number[] {
  const result: number[] = [];
  const risePoints = Math.floor(points * riseRatio);
  for (let i = 0; i < points; i++) {
    let val: number;
    if (i < risePoints) {
      // Rising edge - cosine taper
      val = amplitude * 0.5 * (1 - Math.cos(Math.PI * i / risePoints));
    } else if (i >= points - risePoints) {
      // Falling edge - cosine taper
      val = amplitude * 0.5 * (1 - Math.cos(Math.PI * (points - 1 - i) / risePoints));
    } else {
      // Flat top
      val = amplitude;
    }
    result.push(val);
  }
  return result;
}

/**
 * Hermite pulse envelope - used in some QEC implementations
 */
function hermiteEnvelope(points: number, amplitude: number, order: number = 2): number[] {
  const result: number[] = [];
  const sigma = points / 5;
  const center = (points - 1) / 2;
  for (let i = 0; i < points; i++) {
    const t = (i - center) / sigma;
    // Hermite polynomial approximation (order 2)
    const hermite = order === 2 ? (4 * t * t - 2) : (8 * t * t * t - 12 * t);
    const gauss = Math.exp(-t * t / 2);
    result.push(amplitude * hermite * gauss * 0.15); // Scaled for visibility
  }
  return result;
}

/**
 * Blackman pulse - very low sidelobes, good for spectroscopy
 */
function blackmanEnvelope(points: number, amplitude: number): number[] {
  const result: number[] = [];
  const a0 = 0.42, a1 = 0.5, a2 = 0.08;
  for (let i = 0; i < points; i++) {
    const val = amplitude * (
      a0 - a1 * Math.cos(2 * Math.PI * i / (points - 1)) +
      a2 * Math.cos(4 * Math.PI * i / (points - 1))
    );
    result.push(val);
  }
  return result;
}

// Build mock schedule
function buildMockSchedule(numQubits: number = 4): PulseSchedule {
  const segments = [];

  // Segment 0: Initial X90 pulses (DRAG)
  const drives0 = [];
  for (let q = 0; q < numQubits; q++) {
    const duration = 100;
    const amplitude = 0.12 + 0.01 * q;
    const env = dragEnvelope(duration, amplitude, 25.0, 0.4);
    drives0.push({
      qubit: q,
      amplitude_ghz: amplitude,
      amplitude_q_ghz: amplitude * 0.4,
      frequency_ghz: 5.0 + 0.1 * q,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: duration,
      interpolation: 1,
      envelope_i: env.i,
      envelope_q: env.q,
    });
  }
  segments.push({
    drives: drives0,
    duration_samples: 120,
    affected_qubits: Array.from({ length: numQubits }, (_, i) => i),
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 1: Wait period
  const waitDuration = 200;
  const drives1 = [];
  for (let q = 0; q < numQubits; q++) {
    drives1.push({
      qubit: q,
      amplitude_ghz: 0.0,
      amplitude_q_ghz: 0.0,
      frequency_ghz: 5.0 + 0.1 * q,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: waitDuration,
      interpolation: 0,
      envelope_i: constantEnvelope(waitDuration, 0.0),
      envelope_q: constantEnvelope(waitDuration, 0.0),
    });
  }
  segments.push({
    drives: drives1,
    duration_samples: waitDuration,
    affected_qubits: Array.from({ length: numQubits }, (_, i) => i),
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 2: Second X90 with phase shift (Ramsey) - using Slepian for Q0, Blackman for Q1
  const drives2 = [];
  for (let q = 0; q < numQubits; q++) {
    const duration = 100;
    const amplitude = 0.12 + 0.01 * q;
    // Vary pulse shapes across qubits for demonstration
    let envI: number[], envQ: number[];
    if (q === 0) {
      envI = slepianEnvelope(duration, amplitude, 0.25);
      envQ = slepianEnvelope(duration, amplitude * 0.3, 0.25);
    } else if (q === 1) {
      envI = blackmanEnvelope(duration, amplitude);
      envQ = blackmanEnvelope(duration, amplitude * 0.3);
    } else if (q === 2) {
      envI = flatTopEnvelope(duration, amplitude, 0.2);
      envQ = flatTopEnvelope(duration, amplitude * 0.3, 0.2);
    } else {
      envI = gaussianEnvelope(duration, amplitude, 25.0);
      envQ = gaussianEnvelope(duration, amplitude * 0.3, 25.0);
    }
    drives2.push({
      qubit: q,
      amplitude_ghz: amplitude,
      amplitude_q_ghz: amplitude * 0.3,
      frequency_ghz: 5.0 + 0.1 * q,
      phase_offset: Math.PI / 4,
      start_sample: 0,
      duration_samples: duration,
      interpolation: 1,
      envelope_i: envI,
      envelope_q: envQ,
    });
  }
  segments.push({
    drives: drives2,
    duration_samples: 120,
    affected_qubits: Array.from({ length: numQubits }, (_, i) => i),
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 3: Readout pulses
  const readoutDuration = 800;
  const drives3 = [];
  for (let q = 0; q < numQubits; q++) {
    const amplitude = 0.2;
    drives3.push({
      qubit: q,
      amplitude_ghz: amplitude,
      amplitude_q_ghz: 0.0,
      frequency_ghz: 6.5 + 0.05 * q,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: readoutDuration,
      interpolation: 0,
      envelope_i: constantEnvelope(readoutDuration, amplitude),
      envelope_q: constantEnvelope(readoutDuration, 0.0),
    });
  }
  segments.push({
    drives: drives3,
    duration_samples: readoutDuration + 50,
    affected_qubits: Array.from({ length: numQubits }, (_, i) => i),
    is_measurement: true,
    measurement_qubit: 0,
  });

  return { segments };
}

// Build mock QPU model
function buildMockQpuModel(numQubits: number = 4): PulseQPUModel {
  return {
    name: "MockQPU",
    description: "Mock pulse QPU model for NVQConsole Demo",
    num_qubits: numQubits,
    sample_rate_ghz: 2.0,
    use_rwa: true,
    drives: Array.from({ length: numQubits }, (_, q) => ({
      name: `drive_q${q}`,
      frequency_ghz: 5.0 + 0.1 * q,
      max_amplitude: 0.5,
      targets: [q],
      is_readout: false,
      readout_fidelity: 0.98,
    })),
    qubit_params: Array.from({ length: numQubits }, (_, q) => ({
      t1_us: 40.0 + 2.0 * q,
      t2_us: 32.0 + 1.5 * q,
      frequency_ghz: 5.0 + 0.1 * q,
      anharmonicity_ghz: -0.3,
    })),
  };
}

// Build mock telemetry
function buildMockTelemetry(): PulseTelemetry {
  const rand = () => Math.random();
  const randInt = (min: number, max: number) => Math.floor(rand() * (max - min + 1)) + min;
  const randFloat = (min: number, max: number) => rand() * (max - min) + min;

  return {
    hamiltonian_cache_hits: randInt(100, 200),
    hamiltonian_cache_misses: randInt(5, 20),
    propagator_cache_hits: randInt(80, 160),
    propagator_cache_misses: randInt(4, 15),
    total_evolution_time_us: randFloat(120.0, 220.0),
    hamiltonian_build_time_us: randFloat(15.0, 40.0),
    matrix_exp_time_us: randFloat(25.0, 60.0),
    unitary_apply_time_us: randFloat(8.0, 20.0),
    decoherence_time_us: randFloat(6.0, 12.0),
    measurement_time_us: randFloat(10.0, 18.0),
    num_segments_executed: randInt(20, 40),
    num_measurements: randInt(200, 400),
    num_resets: randInt(5, 12),
    num_matrix_exponentials: randInt(30, 60),
  };
}

// Build mock experiment history
function buildMockExperiments(): ExperimentSummary[] {
  const now = new Date();
  return [
    {
      id: 1,
      name: "Rabi Oscillation",
      qubit: "Q0",
      result: "0.987",
      fidelity: 0.987,
      created_at: new Date(now.getTime() - 3600000).toISOString(),
      tags: ["calibration", "x-gate"],
    },
    {
      id: 2,
      name: "T1 Measurement",
      qubit: "Q0",
      result: "42.3 μs",
      fidelity: null,
      created_at: new Date(now.getTime() - 7200000).toISOString(),
      tags: ["calibration", "decoherence"],
    },
    {
      id: 3,
      name: "Ramsey Fringe",
      qubit: "Q0, Q1, Q2",
      result: "5.12 MHz",
      fidelity: 0.965,
      created_at: new Date(now.getTime() - 1800000).toISOString(),
      tags: ["calibration", "frequency"],
    },
    {
      id: 4,
      name: "DRAG Calibration",
      qubit: "Q0",
      result: "β = 0.42",
      fidelity: 0.9945,
      created_at: new Date(now.getTime() - 86400000).toISOString(),
      tags: ["calibration", "drag"],
    },
    {
      id: 5,
      name: "CR Gate Tune-up",
      qubit: "Q0-Q1",
      result: "Failed",
      fidelity: 0.89,
      created_at: new Date(now.getTime() - 172800000).toISOString(),
      tags: ["gate_tuning", "two-qubit"],
    },
  ];
}

// --- Spin qubit envelope helpers ---

function rampEnvelope(points: number, startV: number, endV: number): number[] {
  const result: number[] = [];
  for (let i = 0; i < points; i++) {
    result.push(startV + (endV - startV) * (i / (points - 1)));
  }
  return result;
}

function exchangePulse(points: number, amplitude: number, riseRatio: number = 0.2): number[] {
  const result: number[] = [];
  const risePoints = Math.floor(points * riseRatio);
  for (let i = 0; i < points; i++) {
    let val: number;
    if (i < risePoints) {
      val = amplitude * 0.5 * (1 - Math.cos(Math.PI * i / risePoints));
    } else if (i >= points - risePoints) {
      val = amplitude * 0.5 * (1 - Math.cos(Math.PI * (points - 1 - i) / risePoints));
    } else {
      val = amplitude;
    }
    result.push(val);
  }
  return result;
}

function edsrBurst(points: number, amplitude: number, freqCycles: number = 8, sigma?: number): number[] {
  const s = sigma ?? points / 4.0;
  const center = (points - 1) / 2.0;
  const result: number[] = [];
  for (let i = 0; i < points; i++) {
    const gauss = Math.exp(-Math.pow(i - center, 2) / (2 * s * s));
    const sinusoid = Math.sin(2 * Math.PI * freqCycles * i / points);
    result.push(amplitude * gauss * sinusoid);
  }
  return result;
}

function virtualGateCorrection(primary: number[], crossCap: number): number[] {
  return primary.map(v => -v * crossCap);
}

/**
 * Spin qubit schedule: multi-channel DC voltage pulses on gate electrodes.
 * Channels: P1 (plunger 1), P2 (plunger 2), B1 (barrier), S1 (sensor).
 */
function buildSpinQubitSchedule(): PulseSchedule {
  const numChannels = 4; // P1, P2, B1, sensor
  const segments = [];

  // Segment 0: Initialization -- ramp plungers to load point, barrier held
  const initDuration = 150;
  const initDrives = [];
  const p1Ramp = rampEnvelope(initDuration, 0.0, 0.15);
  const p2Ramp = rampEnvelope(initDuration, 0.0, 0.14);
  const b1Hold = constantEnvelope(initDuration, 0.08);
  const sensorBias = constantEnvelope(initDuration, 0.05);
  const corrections = virtualGateCorrection(p1Ramp, 0.12);
  for (let ch = 0; ch < numChannels; ch++) {
    const envI = [p1Ramp, p2Ramp.map((v, i) => v + corrections[i]), b1Hold, sensorBias][ch];
    initDrives.push({
      qubit: ch,
      amplitude_ghz: 0.15,
      amplitude_q_ghz: 0.0,
      frequency_ghz: 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: initDuration,
      interpolation: 1 as const,
      envelope_i: envI,
      envelope_q: constantEnvelope(initDuration, 0.0),
    });
  }
  segments.push({
    drives: initDrives,
    duration_samples: initDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 1: EDSR single-qubit gate -- AC burst on P1, others DC
  const edsrDuration = 120;
  const edsrDrives = [];
  const edsrSig = edsrBurst(edsrDuration, 0.08, 10);
  const dcHolds = [
    constantEnvelope(edsrDuration, 0.15),
    constantEnvelope(edsrDuration, 0.14),
    constantEnvelope(edsrDuration, 0.08),
    constantEnvelope(edsrDuration, 0.05),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    const envI = ch === 0
      ? edsrSig.map((v, i) => v + dcHolds[0][i])
      : dcHolds[ch];
    edsrDrives.push({
      qubit: ch,
      amplitude_ghz: ch === 0 ? 0.23 : 0.15,
      amplitude_q_ghz: 0.0,
      frequency_ghz: ch === 0 ? 18.0 : 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: edsrDuration,
      interpolation: 1 as const,
      envelope_i: envI,
      envelope_q: ch === 0
        ? edsrBurst(edsrDuration, 0.04, 10).map((v, i) => v + 0.0)
        : constantEnvelope(edsrDuration, 0.0),
    });
  }
  segments.push({
    drives: edsrDrives,
    duration_samples: edsrDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 2: Exchange two-qubit gate -- barrier pulse + virtual gate corrections
  const exchDuration = 100;
  const exchDrives = [];
  const barrierPulse = exchangePulse(exchDuration, 0.12, 0.2);
  const vgCorr1 = virtualGateCorrection(barrierPulse, 0.08);
  const vgCorr2 = virtualGateCorrection(barrierPulse, 0.06);
  const exchEnvelopes = [
    constantEnvelope(exchDuration, 0.15).map((v, i) => v + vgCorr1[i]),
    constantEnvelope(exchDuration, 0.14).map((v, i) => v + vgCorr2[i]),
    barrierPulse,
    constantEnvelope(exchDuration, 0.05),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    exchDrives.push({
      qubit: ch,
      amplitude_ghz: ch === 2 ? 0.2 : 0.15,
      amplitude_q_ghz: 0.0,
      frequency_ghz: 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: exchDuration,
      interpolation: 1 as const,
      envelope_i: exchEnvelopes[ch],
      envelope_q: constantEnvelope(exchDuration, 0.0),
    });
  }
  segments.push({
    drives: exchDrives,
    duration_samples: exchDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 3: PSB readout -- ramp plungers to measurement point, sensor active
  const readDuration = 200;
  const readDrives = [];
  const p1Read = rampEnvelope(readDuration, 0.15, 0.22);
  const p2Read = rampEnvelope(readDuration, 0.14, 0.21);
  const bRead = rampEnvelope(readDuration, 0.08, 0.04);
  const sRead = flatTopEnvelope(readDuration, 0.12, 0.1);
  const readEnvelopes = [p1Read, p2Read, bRead, sRead];
  for (let ch = 0; ch < numChannels; ch++) {
    readDrives.push({
      qubit: ch,
      amplitude_ghz: 0.22,
      amplitude_q_ghz: 0.0,
      frequency_ghz: 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: readDuration,
      interpolation: 1 as const,
      envelope_i: readEnvelopes[ch],
      envelope_q: constantEnvelope(readDuration, 0.0),
    });
  }
  segments.push({
    drives: readDrives,
    duration_samples: readDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: true,
    measurement_qubit: 0,
  });

  return { segments };
}

// --- Cat qubit envelope helpers ---

function stabilizationDrive(points: number, amplitude: number): number[] {
  return flatTopEnvelope(points, amplitude, 0.05);
}

function displacementPulse(points: number, alpha: number, sigma?: number): number[] {
  return gaussianEnvelope(points, alpha * 0.15, sigma);
}

/**
 * Cat qubit schedule: cavity drives + ancilla control.
 * Channels: C1 (cavity 1), C2 (cavity 2), A1 (ancilla 1), A2 (ancilla 2).
 */
function buildCatQubitSchedule(): PulseSchedule {
  const numChannels = 4; // C1, C2, A1, A2
  const segments = [];

  // Segment 0: Stabilization -- continuous two-photon pump on cavities, ancillas idle
  const stabDuration = 200;
  const stabDrives = [];
  const stabEnvelopes = [
    stabilizationDrive(stabDuration, 0.18),
    stabilizationDrive(stabDuration, 0.17),
    constantEnvelope(stabDuration, 0.0),
    constantEnvelope(stabDuration, 0.0),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    stabDrives.push({
      qubit: ch,
      amplitude_ghz: ch < 2 ? 0.18 : 0.0,
      amplitude_q_ghz: 0.0,
      frequency_ghz: ch < 2 ? 7.2 : 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: stabDuration,
      interpolation: 1 as const,
      envelope_i: stabEnvelopes[ch],
      envelope_q: constantEnvelope(stabDuration, 0.0),
    });
  }
  segments.push({
    drives: stabDrives,
    duration_samples: stabDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 1: X gate -- displacement pulse on cavity 1, stabilization paused
  const xDuration = 80;
  const xDrives = [];
  const dispPulse = displacementPulse(xDuration, 2.0);
  const xEnvelopes = [
    dispPulse,
    constantEnvelope(xDuration, 0.0),
    constantEnvelope(xDuration, 0.0),
    constantEnvelope(xDuration, 0.0),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    xDrives.push({
      qubit: ch,
      amplitude_ghz: ch === 0 ? 0.3 : 0.0,
      amplitude_q_ghz: 0.0,
      frequency_ghz: ch === 0 ? 5.8 : 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: xDuration,
      interpolation: 1 as const,
      envelope_i: xEnvelopes[ch],
      envelope_q: ch === 0
        ? gaussianEnvelope(xDuration, 0.05)
        : constantEnvelope(xDuration, 0.0),
    });
  }
  segments.push({
    drives: xDrives,
    duration_samples: xDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 2: Z gate (Zeno) -- ancilla pi-pulse (DRAG) + cavity phase shift, stabilization active
  const zDuration = 100;
  const zDrives = [];
  const ancillaDrag = dragEnvelope(zDuration, 0.14, 25.0, 0.4);
  const zEnvelopes_i = [
    stabilizationDrive(zDuration, 0.18),
    stabilizationDrive(zDuration, 0.17),
    ancillaDrag.i,
    constantEnvelope(zDuration, 0.0),
  ];
  const zEnvelopes_q = [
    constantEnvelope(zDuration, 0.0),
    constantEnvelope(zDuration, 0.0),
    ancillaDrag.q,
    constantEnvelope(zDuration, 0.0),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    zDrives.push({
      qubit: ch,
      amplitude_ghz: ch === 2 ? 0.14 : (ch < 2 ? 0.18 : 0.0),
      amplitude_q_ghz: ch === 2 ? 0.056 : 0.0,
      frequency_ghz: ch === 2 ? 4.8 : (ch < 2 ? 7.2 : 0.0),
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: zDuration,
      interpolation: 1 as const,
      envelope_i: zEnvelopes_i[ch],
      envelope_q: zEnvelopes_q[ch],
    });
  }
  segments.push({
    drives: zDrives,
    duration_samples: zDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: false,
    measurement_qubit: -1,
  });

  // Segment 3: Readout -- ancilla dispersive readout, cavity drives off
  const roDuration = 150;
  const roDrives = [];
  const roEnvelopes = [
    constantEnvelope(roDuration, 0.0),
    constantEnvelope(roDuration, 0.0),
    flatTopEnvelope(roDuration, 0.1, 0.08),
    flatTopEnvelope(roDuration, 0.1, 0.08),
  ];
  for (let ch = 0; ch < numChannels; ch++) {
    roDrives.push({
      qubit: ch,
      amplitude_ghz: ch >= 2 ? 0.1 : 0.0,
      amplitude_q_ghz: 0.0,
      frequency_ghz: ch >= 2 ? 6.5 : 0.0,
      phase_offset: 0.0,
      start_sample: 0,
      duration_samples: roDuration,
      interpolation: 0 as const,
      envelope_i: roEnvelopes[ch],
      envelope_q: constantEnvelope(roDuration, 0.0),
    });
  }
  segments.push({
    drives: roDrives,
    duration_samples: roDuration,
    affected_qubits: [0, 1, 2, 3],
    is_measurement: true,
    measurement_qubit: 2,
  });

  return { segments };
}

/**
 * NV Center schedule: MW drive, 532nm laser, and RF for nuclear control.
 * Channels: MW (0), Laser532 (1), RF (2).
 */
function buildNVCenterSchedule(): PulseSchedule {
  const N = 100;
  const zero = () => constantEnvelope(N, 0.0);

  function drv(ch: number, amp: number, freq: number, envI: number[]) {
    return {
      qubit: ch, amplitude_ghz: amp, amplitude_q_ghz: 0.0,
      frequency_ghz: freq, phase_offset: 0.0, start_sample: 0,
      duration_samples: N, interpolation: 1 as const,
      envelope_i: envI, envelope_q: zero(),
    };
  }

  return { segments: [
    {
      drives: [
        drv(0, 0.0, 2.87, zero()),
        drv(1, 1.0, 0.0, Array.from({length: N}, (_, i) => (i >= 10 && i < 90) ? 1.0 : 0.0)),
        drv(2, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: [0, 1, 2], is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.8, 2.87, gaussianEnvelope(N, 0.8)),
        drv(1, 0.0, 0.0, zero()),
        drv(2, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: [0, 1, 2], is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.0, 2.87, zero()),
        drv(1, 0.0, 0.0, zero()),
        drv(2, 0.15, 0.0, Array.from({length: N}, (_, i) => 0.15 * Math.sin(2 * Math.PI * 4 * i / N))),
      ],
      duration_samples: N, affected_qubits: [0, 1, 2], is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.0, 2.87, zero()),
        drv(1, 1.0, 0.0, Array.from({length: N}, (_, i) => (i >= 5 && i < 95) ? 1.0 : 0.0)),
        drv(2, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: [0, 1, 2], is_measurement: true, measurement_qubit: 1,
    },
  ]};
}

/**
 * Diamond processor schedule: two NV center MW drives, shared laser, and readout.
 * Channels: MW_NV1 (0), MW_NV2 (1), Laser (2), Readout (3).
 */
function buildDiamondSchedule(): PulseSchedule {
  const N = 100;
  const zero = () => constantEnvelope(N, 0.0);
  const chs = [0, 1, 2, 3];

  function drv(ch: number, amp: number, freq: number, envI: number[]) {
    return {
      qubit: ch, amplitude_ghz: amp, amplitude_q_ghz: 0.0,
      frequency_ghz: freq, phase_offset: 0.0, start_sample: 0,
      duration_samples: N, interpolation: 1 as const,
      envelope_i: envI, envelope_q: zero(),
    };
  }

  return { segments: [
    {
      drives: [
        drv(0, 0.0, 2.87, zero()),
        drv(1, 0.0, 2.87, zero()),
        drv(2, 1.0, 0.0, Array.from({length: N}, (_, i) => (i >= 10 && i < 90) ? 1.0 : 0.0)),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.8, 2.87, gaussianEnvelope(N, 0.8)),
        drv(1, 0.0, 2.87, zero()),
        drv(2, 0.0, 0.0, zero()),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.4, 2.87, Array.from({length: N}, (_, i) => 0.4 * Math.sin(2 * Math.PI * 6 * i / N))),
        drv(1, 0.4, 2.87, Array.from({length: N}, (_, i) => 0.4 * Math.sin(2 * Math.PI * 6 * i / N + Math.PI / 4))),
        drv(2, 0.0, 0.0, zero()),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.0, 2.87, zero()),
        drv(1, 0.0, 2.87, zero()),
        drv(2, 1.0, 0.0, Array.from({length: N}, (_, i) => (i >= 5 && i < 95) ? 1.0 : 0.0)),
        drv(3, 0.5, 0.0, Array.from({length: N}, (_, i) => 0.5 * i / (N - 1))),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: true, measurement_qubit: 3,
    },
  ]};
}

/**
 * Topological QPU schedule: gate electrode ramps, braiding staircases, and probe.
 * Channels: G1 (0), G2 (1), G3 (2), Probe (3).
 */
function buildTopologicalSchedule(): PulseSchedule {
  const N = 100;
  const zero = () => constantEnvelope(N, 0.0);
  const chs = [0, 1, 2, 3];
  const stairs = [0.2, 0.4, 0.6, 0.8];
  const invStairs = [0.6, 0.45, 0.3, 0.15];

  function drv(ch: number, amp: number, freq: number, envI: number[]) {
    return {
      qubit: ch, amplitude_ghz: amp, amplitude_q_ghz: 0.0,
      frequency_ghz: freq, phase_offset: 0.0, start_sample: 0,
      duration_samples: N, interpolation: 1 as const,
      envelope_i: envI, envelope_q: zero(),
    };
  }

  return { segments: [
    {
      drives: [
        drv(0, 0.8, 0.0, Array.from({length: N}, (_, i) => 0.8 * i / (N - 1))),
        drv(1, 0.6, 0.0, Array.from({length: N}, (_, i) => 0.6 * i / (N - 1))),
        drv(2, 0.7, 0.0, Array.from({length: N}, (_, i) => 0.7 * i / (N - 1))),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.8, 0.0, Array.from({length: N}, (_, i) => stairs[Math.min(Math.floor(i / 25), 3)])),
        drv(1, 0.6, 0.0, Array.from({length: N}, (_, i) => invStairs[Math.min(Math.floor(i / 25), 3)])),
        drv(2, 0.7, 0.0, constantEnvelope(N, 0.7)),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.8, 0.0, constantEnvelope(N, 0.8)),
        drv(1, 0.6, 0.0, constantEnvelope(N, 0.15)),
        drv(2, 0.7, 0.0, constantEnvelope(N, 0.7)),
        drv(3, 0.5, 0.0, Array.from({length: N}, (_, i) => (i >= 10 && i < 90) ? 0.5 : 0.0)),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: true, measurement_qubit: 3,
    },
    {
      drives: [
        drv(0, 0.8, 0.0, Array.from({length: N}, (_, i) => 0.8 * (1 - i / (N - 1)))),
        drv(1, 0.6, 0.0, Array.from({length: N}, (_, i) => 0.6 * (1 - i / (N - 1)))),
        drv(2, 0.7, 0.0, Array.from({length: N}, (_, i) => 0.7 * (1 - i / (N - 1)))),
        drv(3, 0.0, 0.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
  ]};
}

/**
 * Electron-on-helium schedule: trap electrodes, MW Rydberg drive, and cavity readout.
 * Channels: Trap1 (0), Trap2 (1), MW (2), Cavity (3).
 */
function buildElectronHeliumSchedule(): PulseSchedule {
  const N = 100;
  const zero = () => constantEnvelope(N, 0.0);
  const chs = [0, 1, 2, 3];

  function drv(ch: number, amp: number, freq: number, envI: number[]) {
    return {
      qubit: ch, amplitude_ghz: amp, amplitude_q_ghz: 0.0,
      frequency_ghz: freq, phase_offset: 0.0, start_sample: 0,
      duration_samples: N, interpolation: 1 as const,
      envelope_i: envI, envelope_q: zero(),
    };
  }

  return { segments: [
    {
      drives: [
        drv(0, 0.6, 0.0, Array.from({length: N}, (_, i) => 0.6 * i / (N - 1))),
        drv(1, 0.5, 0.0, Array.from({length: N}, (_, i) => 0.5 * i / (N - 1))),
        drv(2, 0.0, 15.0, zero()),
        drv(3, 0.0, 8.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.6, 0.0, constantEnvelope(N, 0.6)),
        drv(1, 0.5, 0.0, constantEnvelope(N, 0.5)),
        drv(2, 0.7, 15.0, gaussianEnvelope(N, 0.7)),
        drv(3, 0.0, 8.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.6, 0.0, Array.from({length: N}, (_, i) => 0.6 + 0.05 * Math.sin(2 * Math.PI * 5 * i / N))),
        drv(1, 0.5, 0.0, Array.from({length: N}, (_, i) => 0.5 + 0.05 * Math.sin(2 * Math.PI * 5 * i / N))),
        drv(2, 0.0, 15.0, zero()),
        drv(3, 0.0, 8.0, zero()),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: false, measurement_qubit: -1,
    },
    {
      drives: [
        drv(0, 0.6, 0.0, constantEnvelope(N, 0.6)),
        drv(1, 0.5, 0.0, constantEnvelope(N, 0.5)),
        drv(2, 0.0, 15.0, zero()),
        drv(3, 0.4, 8.0, Array.from({length: N}, (_, i) => (i >= 10 && i < 90) ? 0.4 : 0.0)),
      ],
      duration_samples: N, affected_qubits: chs, is_measurement: true, measurement_qubit: 3,
    },
  ]};
}

// Export pre-built mock data
export const MOCK_SCHEDULE = buildMockSchedule(4);
export const MOCK_SPIN_QUBIT_SCHEDULE = buildSpinQubitSchedule();
export const MOCK_CAT_QUBIT_SCHEDULE = buildCatQubitSchedule();
export const MOCK_NV_CENTER_SCHEDULE = buildNVCenterSchedule();
export const MOCK_DIAMOND_SCHEDULE = buildDiamondSchedule();
export const MOCK_TOPOLOGICAL_SCHEDULE = buildTopologicalSchedule();
export const MOCK_ELECTRON_HELIUM_SCHEDULE = buildElectronHeliumSchedule();
export const MOCK_QPU_MODEL = buildMockQpuModel(4);
export const MOCK_TELEMETRY = buildMockTelemetry();
export const MOCK_EXPERIMENTS = buildMockExperiments();

export const MOCK_GPU_STATS: GpuStatsResponse = {
  timestamp: new Date().toISOString(),
  source: "mock",
  gpus: [
    {
      index: 0,
      name: "NVIDIA RTX 6000 Ada",
      power_w: 185,
      power_limit_w: 300,
      temperature_c: 62,
      utilization_gpu_pct: 78,
      utilization_mem_pct: 54,
      memory_used_mb: 18000,
      memory_total_mb: 49152,
      sm_clock_mhz: 2010,
      mem_clock_mhz: 9500,
    },
  ],
  system: {
    total_power_w: 1480,
    gpu_power_w: 185,
    control_stack_w: 110,
    rf_chain_w: 160,
    cryostat_w: 950,
    networking_w: 75,
    supply_voltage_v: 12,
    estimated_current_a: 123.3,
  },
};

// Demo mode detection
// The full static build includes all data — demo mode only for singlefile HTML
// or explicit opt-in via ?demo=true URL parameter.
export const isDemoMode = (): boolean => {
  if (typeof window === "undefined") return false;

  const params = new URLSearchParams(window.location.search);
  if (params.get("demo") === "false") return false;
  if (params.get("demo") === "true") return true;

  // Singlefile HTML opened directly as a file — always demo
  if (window.location.protocol === "file:") return true;

  // Set by switchToDemoMode() when API is unavailable
  if (window.localStorage.getItem("nvqconsole.demoMode") === "true") return true;

  return false;
};

// Mark as demo mode (called when API is unavailable)
export const enableDemoMode = (): void => {
  if (typeof window !== "undefined") {
    window.localStorage.setItem("nvqconsole.demoMode", "true");
  }
};

// Clear demo mode (to try API again)
export const clearDemoMode = (): void => {
  if (typeof window !== "undefined") {
    window.localStorage.removeItem("nvqconsole.demoMode");
  }
};
