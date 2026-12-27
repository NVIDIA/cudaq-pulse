// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded drift histories for calibrated system parameters.

use std::fmt;

use blake2::{Blake2b, Digest, digest::consts::U16};

use crate::Time;

mod display;
mod numpy_rng;
mod snapshot;
mod walk;
mod ziggurat;

use numpy_rng::Generator;
pub use snapshot::{Drift, DriftLaw, DriftedSystem, ParameterDrift};
pub use walk::{ConstantRate, LogWalk, RandomWalk};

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
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum QuditParameter {
    /// Qudit frequency in Hz.
    FrequencyHz,
    /// Qudit T1 in microseconds.
    T1Us,
    /// Ramsey dephasing time in microseconds.
    T2StarUs,
    /// Echo dephasing time in microseconds.
    T2EchoUs,
    /// Anharmonicity in Hz.
    AnharmonicityHz,
    /// Thermal excited-level population.
    ThermalPopulation,
}

impl QuditParameter {
    fn field(self) -> &'static str {
        match self {
            Self::FrequencyHz => "frequency_hz",
            Self::T1Us => "t1_us",
            Self::T2StarUs => "t2_star_us",
            Self::T2EchoUs => "t2_echo_us",
            Self::AnharmonicityHz => "anharmonicity_hz",
            Self::ThermalPopulation => "thermal_population",
        }
    }
}

/// The field of a dispersive readout that names a drift history.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReadoutParameter {
    /// Resonator frequency in Hz.
    FrequencyHz,
    /// Dispersive shift in Hz.
    DispersiveShiftHz,
    /// Resonator linewidth in Hz.
    LinewidthHz,
    /// Measurement efficiency.
    Efficiency,
    /// Propagation delay in nanoseconds.
    DelayNs,
    /// Receiver phase in radians.
    PhaseRad,
    /// Receiver loss in dB.
    LossDb,
    /// Steady-state photons at unit drive amplitude.
    PhotonsAtUnitAmplitude,
    /// Resonator depletion time in nanoseconds.
    DepletionNs,
}

impl ReadoutParameter {
    fn field(self) -> &'static str {
        match self {
            Self::FrequencyHz => "frequency_hz",
            Self::DispersiveShiftHz => "dispersive_shift_hz",
            Self::LinewidthHz => "linewidth_hz",
            Self::Efficiency => "efficiency",
            Self::DelayNs => "delay_ns",
            Self::PhaseRad => "phase_rad",
            Self::LossDb => "loss_db",
            Self::PhotonsAtUnitAmplitude => "photons_at_unit_amplitude",
            Self::DepletionNs => "depletion_ns",
        }
    }
}

/// A calibrated parameter that names an independent, reproducible drift history.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DriftParameter {
    /// A qudit field.
    Qudit(i64, QuditParameter),
    /// Microwave drive amplitude scale of a qudit.
    DriveAmplitudeScale(i64),
    /// A field of a qudit's readout receiver.
    Readout(i64, ReadoutParameter),
    /// Power gain of an amplifier, indexed by qudit and stage.
    AmplifierGain(i64, usize),
    /// Input noise temperature of an amplifier, indexed by qudit and stage.
    AmplifierNoiseTemperature(i64, usize),
    /// Coupling strength in Hz. Give the pair in its calibrated order.
    CouplingStrength([i64; 2]),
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

fn key(seed: u128, parameter: DriftParameter) -> [u64; 2] {
    // Match Python's repr of the argument pair that identifies each history.
    let named = match parameter {
        DriftParameter::Qudit(qudit, field) => {
            let field = field.field();
            format!("({seed}, ({qudit}, '{field}'))")
        }
        DriftParameter::DriveAmplitudeScale(qudit) => {
            format!("({seed}, ({qudit}, 'drive', 'amplitude_scale_rad_per_ns'))")
        }
        DriftParameter::Readout(qudit, field) => {
            let field = field.field();
            format!("({seed}, ({qudit}, 'readout', '{field}'))")
        }
        DriftParameter::AmplifierGain(qudit, stage) => {
            format!("({seed}, ({qudit}, 'readout', 'amplifiers', {stage}, 'gain_db'))")
        }
        DriftParameter::AmplifierNoiseTemperature(qudit, stage) => {
            format!("({seed}, ({qudit}, 'readout', 'amplifiers', {stage}, 'noise_temperature_k'))")
        }
        DriftParameter::CouplingStrength([a, b]) => {
            format!("({seed}, (({a}, {b}), 'strength_hz'))")
        }
    };
    let digest = Blake2b::<U16>::digest(named.as_bytes());
    [
        u64::from_le_bytes(digest[..8].try_into().unwrap()),
        u64::from_le_bytes(digest[8..].try_into().unwrap()),
    ]
}

fn positive_seconds(time: &Time) -> Result<f64, DriftError> {
    let seconds = time.as_nanoseconds() / 1e9;
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err(DriftError(
            "a drift time constant must be positive and finite",
        ))
    }
}

fn validate_sigma(sigma: f64) -> Result<(), DriftError> {
    if sigma.is_finite() && sigma >= 0.0 {
        Ok(())
    } else {
        Err(DriftError(
            "the drift standard deviation must be finite and nonnegative",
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
#[derive(Clone, Debug)]
pub struct Telegraph {
    key: [u64; 2],
    dwell: f64,
    dwell_time: Time,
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
        Self::seeded_for(
            seed,
            DriftParameter::Qudit(qudit, parameter),
            low_fraction,
            dwell,
        )
    }

    /// Create a history for a qudit, drive, readout, amplifier or coupling parameter.
    pub fn seeded_for(
        seed: u128,
        parameter: DriftParameter,
        low_fraction: f64,
        dwell: Time,
    ) -> Result<Self, DriftError> {
        if !(low_fraction > 0.0 && low_fraction <= 1.0) {
            return Err(DriftError("the telegraph low fraction must be in (0, 1]"));
        }
        Ok(Self {
            key: key(seed, parameter),
            dwell: positive_seconds(&dwell)?,
            dwell_time: dwell,
            low_fraction,
        })
    }

    /// Fraction of the calibrated value in the low state.
    #[doc = include_str!("../python_links/system/drift/Telegraph/low_fraction.md")]
    pub fn low_fraction(&self) -> f64 {
        self.low_fraction
    }

    /// Mean time spent in either state.
    #[doc = include_str!("../python_links/system/drift/Telegraph/dwell_time.md")]
    pub fn dwell_time(&self) -> &Time {
        &self.dwell_time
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
#[derive(Clone, Debug)]
pub struct OrnsteinUhlenbeck {
    key: [u64; 2],
    sigma: f64,
    correlation_time: Time,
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
        Self::seeded_for(
            seed,
            DriftParameter::Qudit(qudit, parameter),
            sigma,
            correlation_time,
        )
    }

    /// Create a history for a qudit, drive, readout, amplifier or coupling parameter.
    pub fn seeded_for(
        seed: u128,
        parameter: DriftParameter,
        sigma: f64,
        correlation_time: Time,
    ) -> Result<Self, DriftError> {
        validate_sigma(sigma)?;
        let tau = positive_seconds(&correlation_time)?;
        let theta = 1.0 / tau;
        let step = (tau / 64.0) * 2.0_f64.powi(COARSE);
        let scale = sigma * (2.0 / tau).sqrt();
        if !step.is_finite() || step == 0.0 || !theta.is_finite() || !scale.is_finite() {
            return Err(DriftError(
                "the drift correlation time is outside the supported range",
            ));
        }
        Ok(Self {
            key: key(seed, parameter),
            sigma,
            correlation_time,
            scale,
            theta,
            step,
        })
    }

    /// Standard deviation reached after a long time.
    #[doc = include_str!("../python_links/system/drift/OrnsteinUhlenbeck/sigma.md")]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Correlation time of the mean-reverting process.
    #[doc = include_str!("../python_links/system/drift/OrnsteinUhlenbeck/correlation_time.md")]
    pub fn correlation_time(&self) -> &Time {
        &self.correlation_time
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        if seconds == 0.0 || self.scale == 0.0 {
            return Ok(calibrated);
        }
        let k = interval(seconds, self.step)?;
        let value = bridge(
            self.key,
            k,
            seconds,
            self.step,
            [self.grid(k), self.grid(k + 1)],
            self.theta,
        );
        Ok(calibrated + self.scale * value)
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
}

fn bridge(
    key: [u64; 2],
    k: u64,
    age: f64,
    step: f64,
    [mut xa, mut xb]: [f64; 2],
    theta: f64,
) -> f64 {
    let (mut a, mut b) = (k as f64 * step, (k + 1) as f64 * step);
    let mut index = 0;
    for level in 0..DEPTH {
        if age == a {
            return xa;
        }
        let middle = (a + b) / 2.0;
        if middle <= a || middle >= b {
            break;
        }
        let z = Generator::new(key, BRIDGE, k, (level << 56) | index).normal();
        let (mean, variance) = if theta == 0.0 {
            ((xa + xb) / 2.0, (b - a) / 4.0)
        } else {
            let r1 = (-theta * (middle - a)).exp();
            let r = r1 * r1;
            let weight = 1.0 - r1 * r1;
            let divisor = 1.0 - r * r;
            (
                r1 * weight * (xa + xb) / divisor,
                weight * weight / divisor / (2.0 * theta),
            )
        };
        let xm = mean + variance.sqrt() * z;
        if age < middle {
            (b, xb, index) = (middle, xm, 2 * index);
        } else {
            (a, xa, index) = (middle, xm, 2 * index + 1);
        }
    }
    if b > a {
        xa + (age - a) / (b - a) * (xb - xa)
    } else {
        xa
    }
}
