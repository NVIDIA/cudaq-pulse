// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded drift histories for qudit frequencies and T1.

use std::fmt;

use blake2::{Blake2b, Digest, digest::consts::U16};

use crate::Time;

mod numpy_rng;
mod ziggurat;

use numpy_rng::Generator;

const GRID: u64 = 1;
const BRIDGE: u64 = 2;
const SWITCHES: u64 = 3;
const POSITIONS: u64 = 5;
const SPLIT: u64 = 6;
const BLOCK: u64 = 256;
const COARSE: i32 = 20;
const DEPTH: u64 = 44;
const WINDOWS: u64 = 1024;
const LEVELS: u32 = 3;
const TOP_WINDOWS: u64 = WINDOWS.pow(LEVELS);

/// The qudit field that names a drift history in the Python seed convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuditParameter {
    /// Qudit frequency in Hz.
    FrequencyHz,
    /// Qudit T1 in microseconds.
    T1Us,
}

/// An invalid parameter or age for a drift history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DriftError(&'static str);

impl fmt::Display for DriftError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(self.0)
    }
}

impl std::error::Error for DriftError {}

fn key(seed: u128, qudit: i64, parameter: QuditParameter) -> [u64; 2] {
    let field = match parameter {
        QuditParameter::FrequencyHz => "frequency_hz",
        QuditParameter::T1Us => "t1_us",
    };
    // Python's repr of (seed, (qudit, field)), with exactly these ASCII fields.
    let named = format!("({seed}, ({qudit}, '{field}'))");
    let digest = Blake2b::<U16>::digest(named.as_bytes());
    [
        u64::from_le_bytes(digest[..8].try_into().unwrap()),
        u64::from_le_bytes(digest[8..].try_into().unwrap()),
    ]
}

fn positive_seconds(time: Time) -> Result<f64, DriftError> {
    let seconds = time.as_nanoseconds() / 1e9;
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err(DriftError(
            "a drift time constant must be positive and finite",
        ))
    }
}

fn read_age(calibrated: f64, age: &Time) -> Result<f64, DriftError> {
    let seconds = age.as_nanoseconds() / 1e9;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(DriftError("the drift age must be finite and nonnegative"));
    }
    if !calibrated.is_finite() {
        return Err(DriftError("the calibrated drift value must be finite"));
    }
    Ok(seconds)
}

fn interval(seconds: f64, step: f64) -> Result<u64, DriftError> {
    // Python's float floor division recovers the quotient from the remainder.
    let quotient = (seconds - seconds % step) / step;
    let rounded = quotient.round();
    if rounded >= 0.0 && rounded < u64::MAX as f64 {
        Ok(rounded as u64)
    } else {
        Err(DriftError("the drift age is outside this history's range"))
    }
}

/// A history that alternates between the calibrated value and a fraction of it.
#[doc = include_str!("../python_links/system/drift/Telegraph.md")]
#[derive(Clone, Copy, Debug)]
pub struct Telegraph {
    key: [u64; 2],
    dwell: f64,
    low_fraction: f64,
}

impl Telegraph {
    /// Create a history with exponentially distributed dwell times of mean `dwell`.
    pub fn seeded(
        seed: u128,
        qudit: i64,
        parameter: QuditParameter,
        low_fraction: f64,
        dwell: Time,
    ) -> Result<Self, DriftError> {
        if !(low_fraction > 0.0 && low_fraction <= 1.0) {
            return Err(DriftError("the telegraph low fraction must be in (0, 1]"));
        }
        Ok(Self {
            key: key(seed, qudit, parameter),
            dwell: positive_seconds(dwell)?,
            low_fraction,
        })
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        if seconds == 0.0 || self.low_fraction == 1.0 {
            return Ok(calibrated);
        }
        let window = interval(seconds, self.dwell)?;
        let top = window / TOP_WINDOWS;
        let mut remaining = window % TOP_WINDOWS;
        let mut parity = (0..top).fold(0, |parity, node| parity ^ (self.top(node) & 1));
        let mut count = self.top(top);
        let mut node = top;
        for level in 0..LEVELS {
            let span = WINDOWS.pow(LEVELS - level - 1);
            let child = remaining / span;
            remaining %= span;
            let (before_child, child_count) = self.child(u64::from(level), node, count, child);
            parity ^= before_child & 1;
            count = child_count;
            node = node * WINDOWS + child;
        }
        let fraction = seconds / self.dwell - window as f64;
        let mut positions = Generator::new(self.key, POSITIONS, window, 0);
        for _ in 0..count {
            parity ^= u64::from(positions.uniform() < fraction);
        }
        Ok(if parity == 0 {
            calibrated
        } else {
            calibrated * self.low_fraction
        })
    }

    fn top(&self, node: u64) -> u64 {
        Generator::new(self.key, SWITCHES, node, 0).poisson_window(TOP_WINDOWS as f64)
    }

    fn child(&self, level: u64, node: u64, count: u64, index: u64) -> (u64, u64) {
        // An equal-weight multinomial is a chain of conditional binomials.
        // Draw only up to the requested child, since deeper nodes use their own counters.
        let mut rng = Generator::new(self.key, SPLIT, level, node);
        let mut remaining = count;
        for i in 0..index {
            remaining -= rng.binomial(remaining, 1.0 / (WINDOWS - i) as f64);
        }
        let child = if index == WINDOWS - 1 {
            remaining
        } else {
            rng.binomial(remaining, 1.0 / (WINDOWS - index) as f64)
        };
        (count - remaining, child)
    }
}

/// A mean-reverting Gaussian offset that starts at zero at calibration.
#[doc = include_str!("../python_links/system/drift/OrnsteinUhlenbeck.md")]
#[derive(Clone, Copy, Debug)]
pub struct OrnsteinUhlenbeck {
    key: [u64; 2],
    scale: f64,
    theta: f64,
    step: f64,
}

impl OrnsteinUhlenbeck {
    /// Create a history with asymptotic standard deviation `sigma`.
    pub fn seeded(
        seed: u128,
        qudit: i64,
        parameter: QuditParameter,
        sigma: f64,
        correlation_time: Time,
    ) -> Result<Self, DriftError> {
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(DriftError(
                "the drift standard deviation must be finite and nonnegative",
            ));
        }
        let tau = positive_seconds(correlation_time)?;
        let theta = 1.0 / tau;
        let step = (tau / 64.0) * 2.0_f64.powi(COARSE);
        let scale = sigma * (2.0 / tau).sqrt();
        if !step.is_finite() || step == 0.0 || !theta.is_finite() || !scale.is_finite() {
            return Err(DriftError(
                "the drift correlation time is outside the supported range",
            ));
        }
        Ok(Self {
            key: key(seed, qudit, parameter),
            scale,
            theta,
            step,
        })
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        if seconds == 0.0 || self.scale == 0.0 {
            return Ok(calibrated);
        }
        let k = interval(seconds, self.step)?;
        let (mut a, mut b) = (k as f64 * self.step, (k + 1) as f64 * self.step);
        let (mut xa, mut xb) = (self.grid(k), self.grid(k + 1));
        let mut index = 0;
        for level in 0..DEPTH {
            if seconds == a {
                return Ok(self.apply(calibrated, xa));
            }
            let middle = (a + b) / 2.0;
            if middle <= a || middle >= b {
                break;
            }
            let z = Generator::new(self.key, BRIDGE, k, (level << 56) | index).normal();
            let r1 = (-self.theta * (middle - a)).exp();
            let r = r1 * r1;
            let weight = 1.0 - r1 * r1;
            let divisor = 1.0 - r * r;
            let mean = r1 * weight * (xa + xb) / divisor;
            let variance = weight * weight / divisor / (2.0 * self.theta);
            let xm = mean + variance.sqrt() * z;
            if seconds < middle {
                (b, xb, index) = (middle, xm, 2 * index);
            } else {
                (a, xa, index) = (middle, xm, 2 * index + 1);
            }
        }
        let value = if b > a {
            xa + (seconds - a) / (b - a) * (xb - xa)
        } else {
            xa
        };
        Ok(self.apply(calibrated, value))
    }

    fn grid(&self, index: u64) -> f64 {
        if index == 0 {
            return 0.0;
        }
        // Python's coarse step is 16,384 correlation times. The previous grid value
        // has zero weight at f64 precision, so only this block's counter is needed.
        let sample = index - 1;
        let mut rng = Generator::new(self.key, GRID, sample / BLOCK, 0);
        for _ in 0..sample % BLOCK {
            rng.normal();
        }
        (1.0 / (2.0 * self.theta)).sqrt() * rng.normal()
    }

    fn apply(&self, calibrated: f64, value: f64) -> f64 {
        calibrated + self.scale * value
    }
}
