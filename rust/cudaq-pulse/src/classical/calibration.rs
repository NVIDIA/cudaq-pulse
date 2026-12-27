// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Posterior updates, shot settings, and outcome probabilities for calibration.

use std::{
    f64::consts::{FRAC_PI_2, PI, TAU},
    fmt,
};

#[cfg(feature = "macros")]
use crate::controller::OpCounts;
use crate::{ErrorKind, formatting::PythonFloat};
#[cfg(feature = "macros")]
use cudaq_pulse_macros::operation_profile;

mod search;
pub use search::{GoldenSection, NelderMead, SearchError, golden_section_step, nelder_mead_step};

/// An invalid prior for a calibration update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CalibrationError {
    /// The gamma shape and rate must be positive.
    GammaPrior {
        /// Prior shape.
        alpha: f64,
        /// Prior rate in nanoseconds.
        beta: f64,
    },
    /// The prior standard deviation must be positive.
    GaussianPrior {
        /// Prior standard deviation in Hertz.
        sigma_hz: f64,
    },
}

impl CalibrationError {
    /// Return the frontend diagnostic category for an invalid prior.
    pub const fn kind(&self) -> ErrorKind {
        ErrorKind::InvalidValue
    }
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GammaPrior { alpha, beta } => {
                write!(
                    f,
                    "alpha and beta must be positive, got {}, {}",
                    PythonFloat(*alpha),
                    PythonFloat(*beta),
                )
            }
            Self::GaussianPrior { sigma_hz } => {
                write!(
                    f,
                    "sigma_hz must be positive, got {}",
                    PythonFloat(*sigma_hz)
                )
            }
        }
    }
}

impl std::error::Error for CalibrationError {}

/// Update a gamma prior over the inverse T1 after an ideal readout.
#[doc = include_str!("../python_links/classical/calibration/t1_update.md")]
pub fn t1_update(
    alpha: f64,
    beta: f64,
    survived: bool,
    wait_ns: f64,
) -> Result<(f64, f64), CalibrationError> {
    if alpha <= 0.0 || beta <= 0.0 {
        return Err(CalibrationError::GammaPrior { alpha, beta });
    }
    let wait = if wait_ns < 0.0 { 0.0 } else { wait_ns };
    let grown = beta + wait;
    if survived {
        return Ok((alpha, grown));
    }
    if wait == 0.0 {
        return Ok((alpha, beta));
    }
    let survival = (beta / grown).powf(alpha);
    if survival >= 1.0 {
        return Ok((alpha, beta));
    }
    let mean = (alpha / beta - survival * alpha / grown) / (1.0 - survival);
    let second = (alpha * (alpha + 1.0) / beta.powf(2.0)
        - survival * alpha * (alpha + 1.0) / grown.powf(2.0))
        / (1.0 - survival);
    let variance = second - mean * mean;
    if variance > 0.0 {
        Ok((mean * mean / variance, mean / variance))
    } else {
        Ok((alpha + 1.0, beta))
    }
}

/// Return the next T1 wait in nanoseconds for a rate in nanoseconds.
#[doc = include_str!("../python_links/classical/calibration/t1_wait.md")]
pub fn t1_wait(alpha: f64, beta: f64, scale: f64) -> f64 {
    scale * beta / alpha
}

/// Update a Gaussian detuning prior after one ideal Ramsey shot.
#[doc = include_str!("../python_links/classical/calibration/frequency_update.md")]
pub fn frequency_update(
    mean_hz: f64,
    sigma_hz: f64,
    excited: bool,
    wait_ns: f64,
    phase: f64,
) -> Result<(f64, f64), CalibrationError> {
    if sigma_hz <= 0.0 {
        return Err(CalibrationError::GaussianPrior { sigma_hz });
    }
    let k = TAU * wait_ns * 1e-9;
    if k == 0.0 {
        return Ok((mean_hz, sigma_hz));
    }
    let mean = k * mean_hz;
    let spread = (k * sigma_hz).powf(2.0);
    let sign = if excited { -1.0 } else { 1.0 };
    let damp = (-spread / 2.0).exp();
    let cosine = (mean + phase).cos() * damp;
    let sine = (mean + phase).sin() * damp;
    let first = mean * cosine - spread * sine;
    let second = (mean * mean - spread * spread + spread) * cosine - 2.0 * mean * spread * sine;
    let norm = 0.5 * (1.0 + sign * cosine);
    if norm <= 1e-300 || norm.is_nan() {
        return Ok((mean_hz, sigma_hz));
    }
    let after = 0.5 * (mean + sign * first) / norm;
    let after_squared = 0.5 * (mean * mean + spread + sign * second) / norm;
    let variance = after_squared - after * after;
    if after.is_finite() && variance.is_finite() && variance > 0.0 {
        Ok((after / k, variance.sqrt() / k))
    } else {
        Ok((mean_hz, sigma_hz))
    }
}

/// Return the next Ramsey wait in nanoseconds and phase in radians.
#[doc = include_str!("../python_links/classical/calibration/ramsey_setting.md")]
pub fn ramsey_setting(
    mean_hz: f64,
    sigma_hz: f64,
    scale: f64,
    max_wait_ns: Option<f64>,
) -> (f64, f64) {
    let wait_ns = scale * 1e9 / sigma_hz;
    let wait_ns = match max_wait_ns {
        Some(limit) if limit < wait_ns => limit,
        _ => wait_ns,
    };
    let phase = (-TAU * mean_hz * wait_ns * 1e-9 + FRAC_PI_2).rem_euclid(TAU);
    (wait_ns, phase)
}

/// Probability of survival after free decay. Zero T1 denotes no decay.
#[doc = include_str!("../python_links/classical/calibration/survival_probability.md")]
pub fn survival_probability(wait_ns: f64, t1_us: f64) -> f64 {
    let t1_ns = t1_us * 1e3;
    if t1_ns > 0.0 {
        (-wait_ns / t1_ns).exp()
    } else {
        1.0
    }
}

/// Probability of an excited outcome in an ideal Ramsey shot.
#[doc = include_str!("../python_links/classical/calibration/ramsey_probability.md")]
pub fn ramsey_probability(wait_ns: f64, phase: f64, detuning_hz: f64) -> f64 {
    0.5 * (1.0 - (TAU * detuning_hz * wait_ns * 1e-9 + phase).cos())
}

/// Excited-state population after a resonant Rabi rotation.
#[doc = include_str!("../python_links/classical/calibration/rabi_probability.md")]
pub fn rabi_probability(angle: f64, amplitude_scale: f64) -> f64 {
    (amplitude_scale * angle / 2.0).sin().powf(2.0)
}

/// Estimate an exponential decay constant from three equally spaced samples.
/// Returns infinity when the points do not describe a decay.
#[doc = include_str!("../python_links/classical/calibration/three_point_decay.md")]
pub fn three_point_decay(p0: f64, p1: f64, p2: f64, spacing_ns: f64) -> f64 {
    let ratio = (p1 - p2) / (p0 - p1);
    if 0.0 < ratio && ratio < 1.0 {
        -spacing_ns / ratio.ln()
    } else {
        f64::INFINITY
    }
}

/// Infer a fringe phase error from three sampled phases in radians.
#[doc = include_str!("../python_links/classical/calibration/three_point_phase.md")]
pub fn three_point_phase(p_minus: f64, p_zero: f64, p_plus: f64, theta: f64, delta: f64) -> f64 {
    let difference = p_plus - p_minus;
    let curvature = p_plus + p_minus - 2.0 * p_zero;
    let angle = (difference * (1.0 - delta.cos())).atan2(curvature * delta.sin());
    let error = angle - theta;
    (error + PI).rem_euclid(TAU) - PI
}

/// Update a gamma inverse-T1 prior with a readout confusion model.
#[doc = include_str!("../python_links/classical/calibration/adaptive_t1_update.md")]
#[cfg_attr(feature = "macros", operation_profile(count_adaptive_t1_update))]
pub fn adaptive_t1_update(
    shape: f64,
    rate: f64,
    excited: bool,
    wait_ns: f64,
    error_1to0: f64,
    error_0to1: f64,
) -> (f64, f64) {
    if !(wait_ns > 0.0 && wait_ns.is_finite() && rate > 0.0 && shape > 0.0) {
        return (shape, rate);
    }
    let (after_decay, still_excited) = if excited {
        (error_0to1, 1.0 - error_1to0)
    } else {
        (1.0 - error_0to1, error_1to0)
    };
    if after_decay <= 0.0 || after_decay.is_nan() {
        return if still_excited > 0.0 {
            (shape, rate + wait_ns)
        } else {
            (shape, rate)
        };
    }
    let ratio = wait_ns / rate;
    if !ratio.is_finite() {
        return (shape, rate);
    }
    let grown = 1.0 + ratio;
    let exponent = if grown == 1.0 {
        -shape * ratio
    } else {
        -shape * grown.ln() * ratio / (grown - 1.0)
    };
    let survival = exponent.exp();
    let decay = if survival == 1.0 {
        -exponent
    } else if survival > 0.5 {
        (1.0 - survival) * exponent / survival.ln()
    } else {
        1.0 - survival
    };
    let norm = after_decay * decay + still_excited * survival;
    if norm <= 0.0 || norm.is_nan() {
        return if still_excited == 0.0 {
            (shape + 1.0, rate)
        } else {
            (shape, rate)
        };
    }
    let r = 1.0 / grown;
    let s = ratio * r;
    let first = after_decay * (s + r * decay) + still_excited * survival * r;
    let second = after_decay * (s * (r + r + s) + r * r * decay) + still_excited * survival * r * r;
    if first <= 0.0 || first.is_nan() {
        return (shape, rate);
    }
    let scale = first / norm;
    let inverse = 1.0 / (shape * scale);
    let spread = (shape + 1.0) * (second / first) * inverse - 1.0;
    let spread = if spread < 1e-12 { 1e-12 } else { spread };
    let after = 1.0 / spread;
    (after, after * rate * inverse)
}

/// Set the next adaptive T1 wait from a prior and a dimensionless scale.
#[doc = include_str!("../python_links/classical/calibration/adaptive_t1_wait.md")]
#[cfg_attr(feature = "macros", operation_profile(count_adaptive_t1_wait))]
pub fn adaptive_t1_wait(shape: f64, rate: f64, scale: f64) -> f64 {
    scale * rate / shape
}

#[cfg_attr(feature = "macros", operation_profile(count_bound_wait))]
fn bound_wait(wait: f64, minimum: f64, maximum: f64) -> f64 {
    if wait < minimum {
        minimum
    } else if wait > maximum {
        maximum
    } else {
        wait
    }
}

/// Inputs to one adaptive T1 update and the next wait setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveT1Step {
    /// Shape parameter of the gamma prior over the decay rate `1/T1`.
    pub shape: f64,
    /// Rate parameter of the gamma prior, in nanoseconds.
    pub rate: f64,
    /// Whether the readout reported the excited state.
    pub excited: bool,
    /// Time between the excitation pulse and readout, in nanoseconds.
    pub wait_ns: f64,
    /// Probability of reading a true excited state as the ground state.
    pub error_1to0: f64,
    /// Probability of reading a true ground state as the excited state.
    pub error_0to1: f64,
}

impl AdaptiveT1Step {
    /// Update the shape and rate and return them with the bounded next wait.
    pub fn evaluate(self, scale: f64, [minimum, maximum]: [f64; 2]) -> [f64; 3] {
        assert!(minimum <= maximum, "invalid adaptive T1 wait bounds");
        let (shape, rate) = adaptive_t1_update(
            self.shape,
            self.rate,
            self.excited,
            self.wait_ns,
            self.error_1to0,
            self.error_0to1,
        );
        let wait = adaptive_t1_wait(shape, rate, scale);
        [shape, rate, bound_wait(wait, minimum, maximum)]
    }

    /// Evaluate one input and count the arithmetic and branches it executes.
    /// The counts describe this path through the Rust source.
    #[cfg(feature = "macros")]
    pub fn measure(self, scale: f64, [minimum, maximum]: [f64; 2]) -> ([f64; 3], OpCounts) {
        assert!(minimum <= maximum, "invalid adaptive T1 wait bounds");
        let mut operations = OpCounts::default();
        let (shape, rate) = count_adaptive_t1_update(
            self.shape,
            self.rate,
            self.excited,
            self.wait_ns,
            self.error_1to0,
            self.error_0to1,
            &mut operations,
        );
        let wait = count_adaptive_t1_wait(shape, rate, scale, &mut operations);
        let bounded = count_bound_wait(wait, minimum, maximum, &mut operations);
        ([shape, rate, bounded], operations)
    }
}

/// Update the detuning prior for a binary-search shot with signed outcome.
#[doc = include_str!("../python_links/classical/calibration/binary_search_update.md")]
pub fn binary_search_update(
    mean_hz: f64,
    sigma_hz: f64,
    outcome: i8,
    wait_ns: f64,
    offset: f64,
    contrast: f64,
    coherence_ns: f64,
) -> (f64, f64) {
    let outcome = f64::from(outcome);
    let t = wait_ns * 1e-9;
    let variance = sigma_hz * sigma_hz;
    let damp = (-wait_ns / coherence_ns - 2.0 * PI * PI * variance * t * t).exp();
    let norm = 1.0 + outcome * offset;
    let mean = mean_hz + TAU * outcome * contrast * variance * t * damp / norm;
    let shrink = TAU * contrast * variance * t * damp / norm;
    let variance = variance - shrink * shrink;
    let variance = if variance < 1.0 { 1.0 } else { variance };
    (mean, variance.sqrt())
}

/// Return the next binary-search wait in nanoseconds.
#[doc = include_str!("../python_links/classical/calibration/binary_search_wait.md")]
pub fn binary_search_wait(sigma_hz: f64, coherence_ns: f64) -> f64 {
    let variance = sigma_hz * sigma_hz;
    let inverse_t = 1e9 / coherence_ns;
    let root = (16.0 * PI * PI * variance + inverse_t * inverse_t).sqrt();
    2e9 / (root + inverse_t)
}

/// Return the Ramsey phase for a binary-search shot in radians.
#[doc = include_str!("../python_links/classical/calibration/binary_search_phase.md")]
pub fn binary_search_phase(mean_hz: f64, wait_ns: f64) -> f64 {
    (FRAC_PI_2 - TAU * mean_hz * wait_ns * 1e-9).rem_euclid(TAU)
}

/// Count the set bits in a decoded readout field.
#[doc = include_str!("../python_links/classical/calibration/count_ones.md")]
pub fn count_ones(bits: &[u8]) -> usize {
    bits.iter().map(|&bit| usize::from(bit)).sum()
}

/// Estimate an exponential decay time from measurements separated by `spacing_ns`
/// and three times that spacing. Return the estimate, its standard deviation,
/// and whether the measurements allowed an estimate.
#[doc = include_str!("../python_links/classical/calibration/decay_time.md")]
pub fn decay_time(
    p0: f64,
    p1: f64,
    p3: f64,
    spacing_ns: f64,
    shots_count: usize,
) -> (f64, f64, bool) {
    let d1 = p1 - p0;
    let d3 = p3 - p0;
    if d1 == 0.0 || shots_count == 0 {
        return (0.0, 0.0, false);
    }
    let ratio = d3 / d1;
    if !(1.0 < ratio && ratio < 3.0 - 1e-9) {
        return (0.0, 0.0, false);
    }
    let root = (ratio - 0.75).sqrt();
    let x = root - 0.5;
    let log_x = x.ln();
    let estimate = -spacing_ns / log_x;
    let inv = d1.recip();
    let dc0 = (p3 - p1) * inv * inv;
    let dc1 = -d3 * inv * inv;
    let dc3 = inv;
    let variance =
        (dc0 * dc0 * p0 * (1.0 - p0) + dc1 * dc1 * p1 * (1.0 - p1) + dc3 * dc3 * p3 * (1.0 - p3))
            / shots_count as f64;
    let slope = spacing_ns / (x * log_x * log_x) * 0.5 / root;
    (estimate, slope.abs() * variance.sqrt(), true)
}

/// Estimate the phase and its binomial standard deviation from three fringe
/// measurements offset by minus π/2, zero, and plus π/2.
#[doc = include_str!("../python_links/classical/calibration/sparse_phase.md")]
pub fn sparse_phase(p_minus: f64, p_zero: f64, p_plus: f64, shots_count: usize) -> (f64, f64) {
    let y = p_minus - p_plus;
    let x = 2.0 * p_zero - p_minus - p_plus;
    let theta = y.atan2(x);
    let r2 = x * x + y * y;
    if r2 == 0.0 || shots_count == 0 {
        return (theta, PI);
    }
    let count = shots_count as f64;
    let v_minus = p_minus * (1.0 - p_minus) / count;
    let v_zero = p_zero * (1.0 - p_zero) / count;
    let v_plus = p_plus * (1.0 - p_plus) / count;
    let from_minus = x + y;
    let from_plus = y - x;
    let variance =
        (from_minus * from_minus * v_minus + from_plus * from_plus * v_plus + 4.0 * y * y * v_zero)
            / (r2 * r2);
    (theta, variance.sqrt())
}

/// Correct a pulse's amplitude from the sparse phase of an odd-π pulse train.
#[doc = include_str!("../python_links/classical/calibration/pi_train_amplitude.md")]
pub fn pi_train_amplitude(amplitude: f64, theta: f64, turns: usize) -> f64 {
    let target = turns as f64 * PI;
    amplitude * target / (target + theta)
}

/// Convert a sparse phase estimated about `mean_hz` to a Ramsey detuning.
#[doc = include_str!("../python_links/classical/calibration/ramsey_detuning.md")]
pub fn ramsey_detuning(mean_hz: f64, theta: f64, wait_ns: f64) -> f64 {
    let mut error = theta - PI;
    if error <= -PI {
        error += TAU;
    }
    mean_hz + error / (TAU * wait_ns * 1e-9)
}
