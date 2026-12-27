// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{finite_nonnegative, numeric};

/// A cable with a propagation delay and a nonnegative insertion loss.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/electronics/Cable.md")]
pub struct Cable {
    /// End-to-end propagation delay, in nanoseconds.
    pub delay_ns: f64,
    /// Nonnegative insertion loss, in decibels.
    pub loss_db: f64,
    /// Optional lower and upper passband frequencies, in Hz.
    pub band_hz: Option<[f64; 2]>,
}

/// An attenuator with a nonnegative insertion loss.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/electronics/Attenuator.md")]
pub struct Attenuator {
    /// Nonnegative attenuation, in decibels.
    pub db: f64,
    /// Optional lower and upper passband frequencies, in Hz.
    pub band_hz: Option<[f64; 2]>,
}

/// An amplifier with a signed gain and a propagation delay.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/electronics/Amplifier.md")]
pub struct Amplifier {
    /// Signed gain, in decibels.
    pub gain_db: f64,
    /// Delay through the amplifier, in nanoseconds.
    pub delay_ns: f64,
    /// Optional lower and upper passband frequencies, in Hz.
    pub band_hz: Option<[f64; 2]>,
}

/// A stage of a wired analog signal path.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/electronics/Stage.md")]
pub enum Stage {
    /// A cable that contributes delay and insertion loss.
    Cable(Cable),
    /// An attenuator that contributes insertion loss.
    Attenuator(Attenuator),
    /// An amplifier that contributes signed gain and delay.
    Amplifier(Amplifier),
    /// A stage described directly by its delay, gain, and passband.
    Custom {
        /// Delay through this stage, in nanoseconds.
        delay_ns: f64,
        /// Signed gain, in decibels.
        gain_db: f64,
        /// Optional lower and upper passband frequencies, in Hz.
        band_hz: Option<[f64; 2]>,
    },
}

impl Stage {
    /// Create a cable with a delay in nanoseconds and insertion loss in decibels.
    pub const fn cable(delay_ns: f64, loss_db: f64) -> Self {
        Self::Cable(Cable {
            delay_ns,
            loss_db,
            band_hz: None,
        })
    }

    /// Create an attenuator with the given insertion loss in decibels.
    pub const fn attenuator(db: f64) -> Self {
        Self::Attenuator(Attenuator { db, band_hz: None })
    }

    /// Create a zero-delay amplifier with the given signed gain in decibels.
    pub const fn amplifier(gain_db: f64) -> Self {
        Self::Amplifier(Amplifier {
            gain_db,
            delay_ns: 0.0,
            band_hz: None,
        })
    }

    #[doc = include_str!("../python_links/electronics/Stage/delay_ns.md")]
    pub const fn delay_ns(self) -> f64 {
        match self {
            Self::Cable(stage) => stage.delay_ns,
            Self::Attenuator(_) => 0.0,
            Self::Amplifier(stage) => stage.delay_ns,
            Self::Custom { delay_ns, .. } => delay_ns,
        }
    }

    #[doc = include_str!("../python_links/electronics/Stage/gain_db.md")]
    pub const fn gain_db(self) -> f64 {
        match self {
            Self::Cable(stage) => -stage.loss_db,
            Self::Attenuator(stage) => -stage.db,
            Self::Amplifier(stage) => stage.gain_db,
            Self::Custom { gain_db, .. } => gain_db,
        }
    }

    #[doc = include_str!("../python_links/electronics/Stage/band_hz.md")]
    pub const fn band_hz(self) -> Option<[f64; 2]> {
        match self {
            Self::Cable(stage) => stage.band_hz,
            Self::Attenuator(stage) => stage.band_hz,
            Self::Amplifier(stage) => stage.band_hz,
            Self::Custom { band_hz, .. } => band_hz,
        }
    }

    pub(super) fn valid(self) -> bool {
        finite_nonnegative(self.delay_ns())
            && self.gain_db().is_finite()
            && self
                .band_hz()
                .is_none_or(|[low, high]| finite_nonnegative(low) && high.is_finite() && high > low)
            && match self {
                Self::Cable(stage) => stage.loss_db >= 0.0,
                Self::Attenuator(stage) => stage.db >= 0.0,
                _ => true,
            }
    }

    pub(super) fn description(self) -> String {
        let kind = match self {
            Self::Cable(_) => "Cable",
            Self::Attenuator(_) => "Attenuator",
            Self::Amplifier(_) => "Amplifier",
            Self::Custom { .. } => "Stage",
        };
        format!("{kind} {}", numeric(self.delay_ns()))
    }
}

impl From<Cable> for Stage {
    fn from(value: Cable) -> Self {
        Self::Cable(value)
    }
}

impl From<Attenuator> for Stage {
    fn from(value: Attenuator) -> Self {
        Self::Attenuator(value)
    }
}

impl From<Amplifier> for Stage {
    fn from(value: Amplifier) -> Self {
        Self::Amplifier(value)
    }
}

/// Accumulate large and small stages independently of the path's physical order.
pub(super) fn sum_stages(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<_> = values.collect();
    values.sort_by(|a, b| a.abs().total_cmp(&b.abs()).then_with(|| a.total_cmp(b)));
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}
