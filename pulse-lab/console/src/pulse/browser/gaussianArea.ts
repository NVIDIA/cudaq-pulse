// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Pulse SDK uses sigma = duration / 4 and the integral of the
// unnormalized Gaussian over the finite pulse window.
const areaFraction = 0.5981440066613041;
const leakageCrossing = 41.94477260351414;
export const maxSolvedCycles = 2 ** 22;
const maxAutomaticMeasuredCycles = 2 ** 14;
const maxResponsePoints = 256;
const prefixBlock = 128;

type Fields = Record<string, unknown>;

function object(value: unknown): Fields | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Fields : undefined;
}

type ResponsePoint = readonly [amplitude: number, rateRadPerNs: number];

export function validateRabiResponseCurve(value: unknown): ReadonlyArray<ResponsePoint> {
  if (!Array.isArray(value) || value.length < 2 || value.length > maxResponsePoints) {
    throw new Error(`A measured Rabi response needs 2 to ${maxResponsePoints} amplitude and rate pairs.`);
  }
  const curve: ResponsePoint[] = [];
  for (const point of value) {
    if (!Array.isArray(point) || point.length !== 2 || [point[0], point[1]].some(
      number => typeof number !== "number" || !Number.isFinite(number) || number < 0 || number > 1e18,
    )) {
      throw new Error("Each measured Rabi point needs a finite nonnegative amplitude and rate within 10¹⁸.");
    }
    const [amplitude, rate] = point as [number, number];
    const previous = curve[curve.length - 1];
    if (!previous && (amplitude !== 0 || rate !== 0)) throw new Error("A measured Rabi response must start at [0, 0].");
    if (previous && (amplitude <= previous[0] || rate < previous[1])) {
      throw new Error("Measured Rabi amplitudes must increase strictly and rates must not decrease.");
    }
    curve.push([amplitude, rate]);
  }
  return curve;
}

export function linearAreaDrives(profile: unknown): Fields {
  const qudits = object(profile)?.qudits;
  const drives: Fields = {};
  if (Array.isArray(qudits)) {
    for (const item of qudits) {
      const qudit = object(item);
      const drive = object(qudit?.drive);
      if (qudit && typeof qudit.index === "number" && Number.isSafeInteger(qudit.index) && qudit.index >= 0 &&
          (drive?.kind === "drive" || drive?.kind === "microwave") && typeof drive.amplitude_scale_rad_per_ns === "number") {
        drives[qudit.index] = { rate_rad_per_ns: drive.amplitude_scale_rad_per_ns, anharmonicity_hz: qudit.anharmonicity_hz };
      }
    }
  }
  return drives;
}

function gaussianAreaBounds(row: Fields, calibration: Fields | undefined, clockGHz: number) {
  let minimum = 1;
  let cap: unknown;
  const mode = row.mode ?? "duration";
  if (mode === "duration") {
    const duration = row.duration_ns;
    if (typeof duration !== "number" || !Number.isFinite(duration)) {
      throw new Error("A fixed-area Gaussian needs a duration known while compiling.");
    }
    const cycles = duration * clockGHz;
    minimum = Math.round(cycles);
    if (minimum < 1 || !Number.isSafeInteger(minimum) || Math.abs(cycles - minimum) > 1e-9) {
      throw new Error("A fixed-area Gaussian needs a positive whole-cycle duration.");
    }
  } else if (mode === "ceiling") {
    cap = row.peak_ceiling;
    if (cap === undefined) throw new Error("Choose a peak amplitude ceiling.");
  } else if (mode === "automatic") {
    const alpha = calibration?.anharmonicity_hz;
    cap = calibration?.peak_amplitude;
    if (alpha != null && (typeof alpha !== "number" || !Number.isFinite(alpha))) {
      throw new Error("Calibrated anharmonicity must be finite.");
    }
    if (typeof alpha === "number" && alpha !== 0) {
      const detuning = 2 * Math.PI * Math.abs(alpha) * 1e-9;
      minimum = Math.max(1, Math.ceil(leakageCrossing / detuning * clockGHz - 1e-9));
    } else if (cap == null) {
      throw new Error("Automatic Gaussian length needs calibrated anharmonicity or a controller amplitude limit.");
    }
  } else throw new Error("Choose a Gaussian area solve mode.");
  if (mode !== "duration" && minimum > maxSolvedCycles) {
    throw new Error("The rotation needs more than 4,194,304 controller cycles.");
  }
  if (cap != null && (typeof cap !== "number" || !Number.isFinite(cap) || cap <= 0)) {
    throw new Error("The peak amplitude ceiling must be finite and positive.");
  }
  return { mode, minimum, cap: cap == null ? undefined : cap as number };
}

type MeasuredAreaPlan = {
  kind: "measured";
  minimum: number;
  maximum: number;
  fixed: boolean;
  peakLimit: number;
  curve: ReadonlyArray<ResponsePoint>;
};

export function gaussianAreaPlan(row: Fields, drive: unknown, clockGHz: number) {
  const calibration = object(drive);
  if (calibration && Object.prototype.hasOwnProperty.call(calibration, "response_curve")) {
    const curve = validateRabiResponseCurve(calibration.response_curve);
    const { mode, minimum, cap } = gaussianAreaBounds(row, calibration, clockGHz);
    const maximum = mode === "automatic" ? maxAutomaticMeasuredCycles : maxSolvedCycles;
    if (mode !== "duration" && cap === undefined) {
      throw new Error("Automatic measured Gaussian area needs a calibrated peak amplitude limit.");
    }
    const measuredMax = curve[curve.length - 1][0];
    if (cap !== undefined && cap > measuredMax) {
      throw new Error("The peak amplitude ceiling exceeds the measured Rabi response range.");
    }
    if (minimum > maximum) throw new Error(`Measured Gaussian area supports at most ${maximum.toLocaleString("en-US")} controller cycles in this mode.`);
    return { kind: "measured", curve, minimum, maximum, fixed: mode === "duration",
      peakLimit: cap ?? measuredMax } satisfies MeasuredAreaPlan;
  }
  const rate = calibration?.rate_rad_per_ns;
  if (typeof rate !== "number" || !Number.isFinite(rate) || rate === 0) {
    throw new Error("Attach a system profile with an explicit linear Rabi rate for this default drive.");
  }
  const perCycle = rate * areaFraction / clockGHz;
  if (!Number.isFinite(1 / perCycle)) throw new Error("The calibrated Gaussian area coefficient must be finite and nonzero.");
  const { minimum, cap } = gaussianAreaBounds(row, calibration, clockGHz);
  if (cap === undefined) return { kind: "linear" as const, minimum, perCycle };
  const responseLimit = Math.abs(perCycle) * cap;
  if (!Number.isFinite(1 / responseLimit)) throw new Error("The calibrated rotation per cycle must be finite and nonzero.");
  return { kind: "linear" as const, minimum, perCycle, cap, responseLimit };
}

class SampledGaussian {
  private readonly count: number;
  private readonly prefix: Float64Array;

  constructor(cycles: number) {
    this.count = 4 * cycles;
    const blocks = Math.floor(this.count / prefixBlock);
    this.prefix = new Float64Array(blocks + 1);
    let correction = 0;
    for (let index = 0; index < blocks; index += 1) {
      const first = index * prefixBlock;
      const block = this.samples(first, first + prefixBlock) - correction;
      const previous = this.prefix[index];
      this.prefix[index + 1] = previous + block;
      correction = (this.prefix[index + 1] - previous) - block;
    }
  }

  private envelope(index: number): number {
    const distance = 1 - (index + 0.5) / this.count;
    return Math.exp(-2 * distance * distance);
  }

  private samples(first: number, last: number): number {
    let total = 0;
    for (let index = first; index < last; index += 1) total += this.envelope(index);
    return total;
  }

  private sum(first: number, last: number): number {
    const left = Math.ceil(first / prefixBlock), right = Math.floor(last / prefixBlock);
    if (left >= right) return this.samples(first, last);
    return this.samples(first, left * prefixBlock) + (this.prefix[right] - this.prefix[left])
      + this.samples(right * prefixBlock, last);
  }

  private boundary(peak: number, amplitude: number, first: number): number {
    if (amplitude >= peak) return this.count;
    let last = this.count;
    while (first < last) {
      const middle = Math.floor((first + last) / 2);
      if (peak * this.envelope(middle) < amplitude) first = middle + 1;
      else last = middle;
    }
    return first;
  }

  rotation(peak: number, curve: ReadonlyArray<ResponsePoint>, clock: number): number {
    let first = 0, total = 0;
    // Eight midpoints per cycle. Symmetry folds them to one ascending half-lobe.
    // On each linear response segment, only the sample count and sum are needed.
    for (let index = 1; index < curve.length && first < this.count; index += 1) {
      const [left, lowRate] = curve[index - 1];
      const [right, highRate] = curve[index];
      const last = this.boundary(peak, right, first);
      const count = last - first;
      if (count) {
        const mean = peak * (this.sum(first, last) / count);
        const fraction = Math.max(0, Math.min(1, (mean - left) / (right - left)));
        total += count * (lowRate + fraction * (highRate - lowRate));
      }
      first = last;
    }
    return total / (4 * clock);
  }
}

function measuredCycles(plan: MeasuredAreaPlan, need: number, rotation: (cycles: number) => number): number {
  const { minimum, maximum } = plan;
  if (plan.fixed || rotation(minimum) >= need) return minimum;

  // The scaled shape supplies a useful length estimate. Only the exact sampled
  // rotations below decide which integer cycle count fits.
  const probe = Math.min(maximum, Math.max(1024, minimum));
  const measured = rotation(probe);
  const guess = Math.min(maximum, Math.max(minimum + 1, Math.ceil(need / measured * probe)));
  let lo = minimum, hi = maximum + 1;
  if (rotation(guess) >= need) {
    hi = guess;
    for (let stride = 1; hi - lo > 1; stride *= 2) {
      const test = Math.max(lo + 1, guess - stride);
      if (rotation(test) >= need) hi = test;
      else { lo = test; break; }
    }
  } else {
    lo = guess;
    for (let stride = 1; lo < maximum; stride *= 2) {
      const test = Math.min(maximum, guess + stride);
      if (rotation(test) >= need) { hi = test; break; }
      lo = test;
    }
  }
  if (hi > maximum) {
    throw new Error(`The measured Rabi response cannot make this rotation in up to ${maximum.toLocaleString("en-US")} controller cycles.`);
  }
  while (hi - lo > 1) {
    const middle = Math.floor((lo + hi) / 2);
    if (rotation(middle) >= need) hi = middle;
    else lo = middle;
  }
  return hi;
}

export function solveMeasuredGaussianArea(plan: MeasuredAreaPlan, angle: number, clock: number) {
  const need = Math.abs(angle);
  const rotations = new Map<number, number>();
  let lastCycles = 0;
  let sampled: SampledGaussian | undefined;
  const shape = (cycles: number) => {
    if (!sampled || cycles !== lastCycles) {
      sampled = new SampledGaussian(cycles);
      lastCycles = cycles;
    }
    return sampled;
  };
  const rotation = (cycles: number) => {
    let result = rotations.get(cycles);
    if (result === undefined) {
      result = shape(cycles).rotation(plan.peakLimit, plan.curve, clock);
      rotations.set(cycles, result);
    }
    return result;
  };
  if (need === 0) return { cycles: plan.minimum, amplitude: angle };
  const cycles = measuredCycles(plan, need, rotation);
  if (rotation(cycles) < need) {
    throw new Error("The requested rotation exceeds the measured Rabi response for this Gaussian duration.");
  }
  const waveform = shape(cycles);
  let lo = 0, hi = plan.peakLimit;
  for (let step = 0; step < 200; step += 1) {
    const middle = (lo + hi) / 2;
    if (waveform.rotation(middle, plan.curve, clock) < need) lo = middle;
    else hi = middle;
    if (hi - lo <= 1e-15 * hi) break;
  }
  return { cycles, amplitude: Math.sign(angle) * ((lo + hi) / 2) };
}
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
