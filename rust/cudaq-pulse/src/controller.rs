// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller configuration and resource reports.

pub(crate) mod file;

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

mod pulse_length;
pub(crate) use pulse_length::{MinimumPulseLimit, check_pulse_lengths, minimum_pulse_events};
pub use pulse_length::{MinimumPulseReport, MinimumPulseViolation, minimum_pulse_report};

pub(crate) fn acquisition_stop_dead_cycles(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let cycles = value.as_f64()?;
        (cycles >= 0.0 && cycles < u64::MAX as f64 && cycles.fract() == 0.0)
            .then_some(cycles as u64)
    })
}

/// How a controller handles its oscillators between pieces of a shot.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotTones {
    /// Keep running through the gap between programs.
    Continue,
    /// Reset the oscillator phase at the start of each program.
    Restart,
}

/// Where a shot may split into several programs.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramCut {
    /// Split a loop only at a round boundary.
    #[default]
    Round,
    /// Split at any point where every line is idle.
    Idle,
}

/// The settings a controller states for one shot. Times are in nanoseconds.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShotOptions {
    /// Time to arm and receive the next trigger.
    #[serde(skip_serializing_if = "is_zero")]
    pub overhead: f64,
    /// Transfer time per readout result.
    #[serde(skip_serializing_if = "is_zero")]
    pub result_transfer: f64,
    /// Period on which shots start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period: Option<f64>,
    /// Maximum programs allowed in a shot.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub programs_per_shot: Option<u64>,
    /// Time between consecutive programs in a shot.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub program_gap: Option<f64>,
    /// Oscillator behavior across a gap, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tones_across_programs: Option<ShotTones>,
    /// Whether an outcome remains available to the next program.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub outcomes_across_programs: bool,
    /// Where a break between programs is permitted.
    #[serde(skip_serializing_if = "is_round")]
    pub cut_at: ProgramCut,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

fn is_round(value: &ProgramCut) -> bool {
    *value == ProgramCut::Round
}

/// A controller's validated shot settings.
#[doc = include_str!("python_links/controller/Shot.md")]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shot(ShotOptions);

/// Refusal of a controller's shot settings.
#[derive(Debug)]
pub enum ShotError {
    /// A setting has an invalid value.
    InvalidValue {
        /// Name of the setting.
        field: &'static str,
        /// Constraint the value must satisfy.
        expected: &'static str,
    },
    /// A dictionary has an unknown field or the wrong value type.
    InvalidDictionary(serde_json::Error),
}

impl fmt::Display for ShotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValue { field, expected } => {
                write!(formatter, "Shot.{field} must be {expected}")
            }
            Self::InvalidDictionary(error) => write!(formatter, "invalid controller shot: {error}"),
        }
    }
}

impl std::error::Error for ShotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDictionary(error) => Some(error),
            Self::InvalidValue { .. } => None,
        }
    }
}

impl Shot {
    /// Validate a controller's shot settings.
    pub fn new(options: ShotOptions) -> Result<Self, ShotError> {
        for (field, value) in [
            ("overhead", Some(options.overhead)),
            ("result_transfer", Some(options.result_transfer)),
            ("program_gap", options.program_gap),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(ShotError::InvalidValue {
                    field,
                    expected: "a finite time, 0 or more",
                });
            }
        }
        if options
            .period
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(ShotError::InvalidValue {
                field: "period",
                expected: "a finite time greater than 0",
            });
        }
        if options.programs_per_shot == Some(0) {
            return Err(ShotError::InvalidValue {
                field: "programs_per_shot",
                expected: "an integer of at least 1",
            });
        }
        Ok(Self(options))
    }

    /// Read the shot dictionary stored in a quantum system file.
    pub fn from_dict(data: &Value) -> Result<Self, ShotError> {
        if !data.is_object() {
            return Err(ShotError::InvalidDictionary(serde::de::Error::custom(
                "expected a mapping",
            )));
        }
        Self::new(ShotOptions::deserialize(data).map_err(ShotError::InvalidDictionary)?)
    }

    /// Read the validated settings, including defaults.
    pub fn options(&self) -> &ShotOptions {
        &self.0
    }

    /// Write only the stated settings, with times in nanoseconds.
    #[doc = include_str!("python_links/controller/Shot/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        serde_json::to_value(&self.0).expect("validated shot settings are serializable")
    }
}
