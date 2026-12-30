export type PulseShape = "gaussian" | "drag" | "constant" | "cosine" | "flattop" | "sech" | "hermite" | "slepian" | "blackman" | "sinc" | "erf" | "softSquare";
export type WindowFunction = "none" | "hann" | "hamming" | "blackman" | "kaiser";

export interface PulseParams {
  shape: PulseShape;
  duration: number;
  amplitude: number;
  sigma: number;
  beta: number;
  frequency: number;
  phase: number;
  riseTime: number;
  window: WindowFunction;
  flatFraction: number;
}

export interface CharacterizationMetrics {
  peakAmplitude: number;
  pulseArea: number;
  bandwidth3dB: number;
  riseTime: number;
  fallTime: number;
  leakageEstimate: number;
  effectiveDuration: number;
}

export interface FidelityResult {
  qubit: number;
  gateFidelity: number;
  leakage: number;
  phaseError: number;
}

// Generate baseband envelope (no carrier)
export function generateEnvelope(params: PulseParams): { i: number[]; q: number[] } {
  const { shape, duration, amplitude, sigma, beta, riseTime, flatFraction } = params;
  const i: number[] = [];
  const q: number[] = [];
  const center = (duration - 1) / 2;
  const effectiveSigma = Math.max(1, sigma);
  const safeRise = Math.max(1, Math.min(riseTime, Math.floor(duration / 3)));

  for (let t = 0; t < duration; t++) {
    let envI = 0;
    let envQ = 0;

    switch (shape) {
      case "gaussian": {
        const gauss = Math.exp(-((t - center) ** 2) / (2 * effectiveSigma ** 2));
        envI = gauss * amplitude;
        envQ = 0;
        break;
      }
      case "drag": {
        const gauss = Math.exp(-((t - center) ** 2) / (2 * effectiveSigma ** 2));
        const deriv = gauss * (-(t - center) / (effectiveSigma ** 2));
        envI = gauss * amplitude;
        envQ = beta * deriv * amplitude;
        break;
      }
      case "constant": {
        envI = amplitude;
        envQ = 0;
        break;
      }
      case "cosine": {
        // Raised cosine: starts and ends at zero
        const x = t / (duration - 1);
        envI = amplitude * (1 - Math.cos(2 * Math.PI * x)) / 2;
        envQ = 0;
        break;
      }
      case "flattop": {
        // Flat top with cosine ramps
        const flatDuration = Math.floor(duration * flatFraction);
        const rampDuration = Math.floor((duration - flatDuration) / 2);

        if (t < rampDuration) {
          // Rising edge
          envI = amplitude * (1 - Math.cos(Math.PI * t / rampDuration)) / 2;
        } else if (t >= duration - rampDuration) {
          // Falling edge
          const tFall = t - (duration - rampDuration);
          envI = amplitude * (1 + Math.cos(Math.PI * tFall / rampDuration)) / 2;
        } else {
          // Flat region
          envI = amplitude;
        }
        envQ = 0;
        break;
      }
      case "sech": {
        // Hyperbolic secant pulse
        const x = (t - center) / effectiveSigma;
        envI = amplitude / Math.cosh(x);
        envQ = 0;
        break;
      }
      case "hermite": {
        // Hermite-Gaussian pulse (first order)
        const x = (t - center) / effectiveSigma;
        const gauss = Math.exp(-(x ** 2) / 2);
        envI = amplitude * gauss;
        envQ = amplitude * x * gauss * beta * 0.3;
        break;
      }
      case "slepian": {
        // Slepian / DPSS approximation - bandwidth-limited optimal pulse
        // Using a 0th-order approximation with given bandwidth parameter
        const bw = Math.max(0.01, flatFraction); // Use flatFraction as bandwidth param
        const x = (t - center) / (duration / 2);
        if (Math.abs(x) < 0.001) {
          envI = amplitude; // Limit at center
        } else {
          // Sinc-like with tapering
          const sincArg = bw * Math.PI * (t - center);
          const sincVal = sincArg !== 0 ? Math.sin(sincArg) / sincArg : 1;
          // Apply Kaiser window for sidelobe suppression
          const kaiserAlpha = 4;
          const kaiserArg = 1 - x * x;
          const kaiser = kaiserArg > 0 ? Math.exp(kaiserAlpha * Math.sqrt(kaiserArg)) / Math.exp(kaiserAlpha) : 0;
          envI = amplitude * sincVal * kaiser;
        }
        envQ = 0;
        break;
      }
      case "blackman": {
        // Blackman pulse shape (good sidelobe suppression)
        const x = t / (duration - 1);
        const a0 = 0.42, a1 = 0.5, a2 = 0.08;
        envI = amplitude * (a0 - a1 * Math.cos(2 * Math.PI * x) + a2 * Math.cos(4 * Math.PI * x));
        envQ = 0;
        break;
      }
      case "sinc": {
        // Sinc pulse (bandwidth-limited)
        const x = (t - center) / effectiveSigma;
        if (Math.abs(x) < 0.001) {
          envI = amplitude;
        } else {
          envI = amplitude * Math.sin(Math.PI * x) / (Math.PI * x);
        }
        // Apply Gaussian windowing to taper edges
        const windowed = Math.exp(-((t - center) ** 2) / (2 * (duration / 3) ** 2));
        envI *= windowed;
        envQ = 0;
        break;
      }
      case "erf": {
        // Error function pulse (smooth transitions)
        const steepness = 2 / safeRise;
        const riseCenter = safeRise;
        const fallCenter = duration - safeRise;

        const riseVal = 0.5 * (1 + erf(steepness * (t - riseCenter)));
        const fallVal = 0.5 * (1 - erf(steepness * (t - fallCenter)));
        envI = amplitude * riseVal * fallVal * 2;
        envQ = 0;
        break;
      }
      case "softSquare": {
        // Soft square pulse with Gaussian edges
        const riseVal = 0.5 * (1 + Math.tanh((t - safeRise) / (safeRise / 4)));
        const fallVal = 0.5 * (1 - Math.tanh((t - (duration - safeRise)) / (safeRise / 4)));
        envI = amplitude * riseVal * fallVal * 1.15; // Normalize peak
        envQ = 0;
        break;
      }
    }

    // Simple error function approximation
    function erf(x: number): number {
      const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
      const a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
      const sign = x < 0 ? -1 : 1;
      x = Math.abs(x);
      const t = 1.0 / (1.0 + p * x);
      const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
      return sign * y;
    }

    i.push(envI);
    q.push(envQ);
  }

  return { i, q };
}

// Apply window function
export function applyWindow(data: number[], windowType: WindowFunction): number[] {
  if (windowType === "none") return [...data];
  const n = data.length;
  return data.map((val, i) => {
    let w = 1;
    const x = i / (n - 1);
    switch (windowType) {
      case "hann":
        w = 0.5 * (1 - Math.cos(2 * Math.PI * x));
        break;
      case "hamming":
        w = 0.54 - 0.46 * Math.cos(2 * Math.PI * x);
        break;
      case "blackman":
        w = 0.42 - 0.5 * Math.cos(2 * Math.PI * x) + 0.08 * Math.cos(4 * Math.PI * x);
        break;
      case "kaiser": {
        const alpha = 3;
        const y = 2 * x - 1;
        w = Math.exp(alpha * Math.sqrt(Math.max(0, 1 - y * y))) / Math.exp(alpha);
        break;
      }
    }
    return val * w;
  });
}

// Calculate metrics
export function calculateMetrics(i: number[], q: number[], sampleRateGHz: number): CharacterizationMetrics {
  const magnitude = i.map((v, idx) => Math.sqrt(v * v + q[idx] * q[idx]));
  const peakAmplitude = Math.max(...magnitude);
  const pulseArea = magnitude.reduce((sum, v) => sum + v, 0) / sampleRateGHz;

  const threshold10 = peakAmplitude * 0.1;
  const threshold90 = peakAmplitude * 0.9;
  const threshold50 = peakAmplitude * 0.5;

  let riseStart = 0, riseEnd = 0, fallStart = 0, fallEnd = magnitude.length - 1;
  let fwhmStart = 0, fwhmEnd = magnitude.length - 1;

  for (let j = 0; j < magnitude.length; j++) {
    if (magnitude[j] >= threshold10 && riseStart === 0) riseStart = j;
    if (magnitude[j] >= threshold90 && riseEnd === 0) riseEnd = j;
    if (magnitude[j] >= threshold50 && fwhmStart === 0) fwhmStart = j;
  }
  for (let j = magnitude.length - 1; j >= 0; j--) {
    if (magnitude[j] >= threshold10 && fallEnd === magnitude.length - 1) fallEnd = j;
    if (magnitude[j] >= threshold90 && fallStart === 0) fallStart = j;
    if (magnitude[j] >= threshold50 && fwhmEnd === magnitude.length - 1) fwhmEnd = j;
  }

  const riseTime = (riseEnd - riseStart) / sampleRateGHz;
  const fallTime = (fallEnd - fallStart) / sampleRateGHz;
  const effectiveDuration = (fwhmEnd - fwhmStart) / sampleRateGHz;
  const bandwidth3dB = effectiveDuration > 0 ? 440 / effectiveDuration : 0; // Approximate time-bandwidth product

  const anharmonicity = 300;
  const leakageEstimate = Math.min(0.1, Math.pow(bandwidth3dB / anharmonicity, 2) * 0.5);

  return { peakAmplitude, pulseArea, bandwidth3dB, riseTime, fallTime, leakageEstimate, effectiveDuration };
}

export function simulateFidelity(params: PulseParams, qubit: number): FidelityResult {
  const baselineFidelity = 0.999;
  const leakagePenalty = params.shape === "drag" || params.shape === "hermite" ? 0.0001 : 0.0015;
  const durationPenalty = params.duration > 200 ? 0.0005 : 0;
  const ampNoise = (Math.random() - 0.5) * 0.002;

  const gateFidelity = Math.max(0.9, baselineFidelity - leakagePenalty - durationPenalty + ampNoise);
  const leakage = leakagePenalty * (1 + Math.random() * 0.3);
  const phaseError = Math.abs(params.phase) * 0.00005 + Math.random() * 0.0005;

  return { qubit, gateFidelity, leakage, phaseError };
}
