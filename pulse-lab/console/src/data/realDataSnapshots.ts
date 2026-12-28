/** Deterministic synthetic fixtures for the legacy demo panels. */

export const SYNTHETIC_BACKEND_NAME = "Synthetic transmon";
export const SYNTHETIC_N_QUBITS = 20;
export const SYNTHETIC_BASIS_GATES = ["ecr", "id", "rz", "sx", "x"];

const columns = 5;

export const SYNTHETIC_COUPLING_MAP: [number, number][] = [];
for (let index = 0; index < SYNTHETIC_N_QUBITS; index += 1) {
  if (index % columns < columns - 1) SYNTHETIC_COUPLING_MAP.push([index, index + 1]);
  if (index + columns < SYNTHETIC_N_QUBITS) SYNTHETIC_COUPLING_MAP.push([index, index + columns]);
}

export interface QubitCalibration {
  index: number;
  T1_us: number;
  T2_us: number;
  frequency_ghz: number;
  readout_error: number;
  readout_length_ns: number;
  anharmonicity_ghz: number;
}

export const SYNTHETIC_QUBIT_PARAMS: QubitCalibration[] = Array.from({ length: SYNTHETIC_N_QUBITS }, (_, index) => ({
  index,
  T1_us: 65 + (index * 17) % 110,
  T2_us: 40 + (index * 23) % 80,
  frequency_ghz: 4.2 + ((index * 9) % 41) / 50,
  readout_error: (9 + (index * 11) % 47) / 1000,
  readout_length_ns: 960 + (index % 4) * 80,
  anharmonicity_ghz: -.25 - (index % 5) * .008,
}));

export interface GateError {
  gate: string;
  qubits: number[];
  error: number;
  length_ns: number;
}

export const SYNTHETIC_GATE_ERRORS: GateError[] = [
  ...SYNTHETIC_QUBIT_PARAMS.flatMap(({ index }) => [
    { gate: "sx", qubits: [index], error: (9 + (index * 7) % 16) / 10_000, length_ns: 24 },
    { gate: "x", qubits: [index], error: (12 + (index * 5) % 18) / 10_000, length_ns: 28 },
    { gate: "rz", qubits: [index], error: 0, length_ns: 0 },
  ]),
  ...SYNTHETIC_COUPLING_MAP.map((qubits, index) => ({
    gate: "ecr",
    qubits,
    error: (7 + (index * 9) % 19) / 1000,
    length_ns: 320 + (index % 4) * 32,
  })),
];

export interface CalibrationCurve {
  x: number[];
  y: number[];
  model: string;
  [key: string]: unknown;
}

function samples(count: number, start: number, stop: number) {
  return Array.from({ length: count }, (_, index) => start + (stop - start) * index / (count - 1));
}

const decayTime = SYNTHETIC_QUBIT_PARAMS[0].T1_us;
const coherenceTime = SYNTHETIC_QUBIT_PARAMS[0].T2_us;
const decayTimes = samples(51, 0, decayTime * 3);
const ramseyTimes = samples(56, 0, coherenceTime * 3);
const rabiTimes = samples(61, 0, 480);

export const SYNTHETIC_CALIBRATION_CURVES: Record<string, CalibrationCurve> = {
  t1: {
    x: decayTimes,
    y: decayTimes.map(time => Math.exp(-time / decayTime)),
    model: "T1 decay",
    T1_us: decayTime,
  },
  t2_ramsey: {
    x: ramseyTimes,
    y: ramseyTimes.map(time => .5 + .45 * Math.exp(-time / coherenceTime) * Math.cos(time / 2)),
    model: "Ramsey",
    T2_us: coherenceTime,
  },
  rabi: {
    x: rabiTimes,
    y: rabiTimes.map(time => Math.sin(Math.PI * time / 140) ** 2),
    model: "Rabi",
    period_ns: 140,
  },
};

export interface IQPoint {
  i: number;
  q: number;
  result: number;
}

export const SYNTHETIC_IQ_CLUSTERS: IQPoint[] = Array.from({ length: 300 }, (_, index) => {
  const result = index % 2;
  const center = result ? 1 : -1;
  const angle = (index * 2.399963) % (2 * Math.PI);
  const radius = .23 * Math.sqrt(((index * 41) % 149) / 149);
  return {
    i: .19 * center + radius * Math.cos(angle),
    q: .083 * center + .68 * radius * Math.sin(angle),
    result,
  };
});

export const SYNTHETIC_BLOCH_TRAJECTORY: [number, number, number][] = samples(80, 0, 1).map(time => {
  const decay = Math.exp(-time * 1.9);
  const polar = time * Math.PI * 2.5;
  const azimuth = time * Math.PI / 2;
  return [
    decay * Math.sin(polar) * Math.cos(azimuth),
    decay * Math.sin(polar) * Math.sin(azimuth),
    1 - decay + decay * Math.cos(polar),
  ];
});

export interface HeatmapSnapshot {
  data: number[][];
  xLabel: string;
  yLabel: string;
  xValues: number[];
  yValues: number[];
}

const resonance = SYNTHETIC_QUBIT_PARAMS[0].frequency_ghz;
const frequencies = samples(30, resonance - .08, resonance + .08);
const amplitudes = samples(25, 0, .5);
export const SYNTHETIC_HEATMAP_DATA: HeatmapSnapshot = {
  xValues: frequencies,
  yValues: amplitudes,
  xLabel: "Frequency (GHz)",
  yLabel: "Amplitude",
  data: amplitudes.map(amplitude => frequencies.map(frequency =>
    Math.sin(amplitude * 5 * Math.PI) ** 2 / (1 + ((frequency - resonance) / .017) ** 2),
  )),
};
