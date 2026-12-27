// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde_json::{Value, json};

use super::{Problem, ProblemKind, SystemError};
use crate::formatting::PythonFloat;

/// A two-level neutral atom model with a van der Waals interaction.
#[doc = include_str!("../python_links/system/NeutralAtomModel.md")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutralAtomModel {
    c6_hz_um6: f64,
}

impl NeutralAtomModel {
    /// Use a positive, finite van der Waals coefficient in Hz μm⁶.
    pub fn new(c6_hz_um6: f64) -> Result<Self, SystemError> {
        positive(c6_hz_um6, "c6_hz_um6").map(|c6_hz_um6| Self { c6_hz_um6 })
    }

    #[doc = include_str!("../python_links/system/NeutralAtomModel/c6_hz_um6.md")]
    pub fn c6_hz_um6(self) -> f64 {
        self.c6_hz_um6
    }

    /// Interaction in Hz when two atoms at the given distance are excited.
    #[doc = include_str!("../python_links/system/NeutralAtomModel/interaction_hz.md")]
    pub fn interaction_hz(self, distance_um: f64) -> Result<f64, SystemError> {
        let distance = positive(distance_um, "distance_um")?;
        Ok(self.c6_hz_um6 / distance.powi(6))
    }

    /// Distance in micrometres where the interaction equals the Rabi rate.
    #[doc = include_str!("../python_links/system/NeutralAtomModel/blockade_radius_um.md")]
    pub fn blockade_radius_um(self, rabi_hz: f64) -> Result<f64, SystemError> {
        let rate = positive(rabi_hz, "rabi_hz")?;
        Ok((self.c6_hz_um6 / rate).powf(1.0 / 6.0))
    }
}

impl fmt::Display for NeutralAtomModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NeutralAtomModel(c6_hz_um6={})",
            PythonFloat(self.c6_hz_um6)
        )
    }
}

fn positive(value: f64, path: &str) -> Result<f64, SystemError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(path, "must be a positive finite number"))
    }
}

fn invalid(path: &str, message: &str) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        fix: None,
    }])
}

/// The probabilities of misclassifying an atom's level in a fluorescence image.
#[doc = include_str!("../python_links/system/FluorescenceReadout.md")]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluorescenceReadout {
    /// Probability of reporting level zero when the atom is at level one.
    #[doc = include_str!("../python_links/system/FluorescenceReadout/error_1to0.md")]
    pub error_1to0: f64,
    /// Probability of reporting level one when the atom is at level zero.
    #[doc = include_str!("../python_links/system/FluorescenceReadout/error_0to1.md")]
    pub error_0to1: f64,
}

impl FluorescenceReadout {
    /// Construct the readout model from two assignment-error probabilities.
    /// Both probabilities must be finite and in `[0, 1]`.
    pub fn new(error_1to0: f64, error_0to1: f64) -> Result<Self, SystemError> {
        for (path, probability) in [("error_1to0", error_1to0), ("error_0to1", error_0to1)] {
            if !(0.0..=1.0).contains(&probability) {
                return Err(invalid(path, "must be a finite probability in [0, 1]"));
            }
        }
        Ok(Self {
            error_1to0,
            error_0to1,
        })
    }

    pub(super) fn as_value(self) -> Value {
        json!({
            "kind": "fluorescence",
            "error_1to0": self.error_1to0,
            "error_0to1": self.error_0to1,
        })
    }
}

impl fmt::Display for FluorescenceReadout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FluorescenceReadout(")?;
        if self.error_1to0 != 0.0 {
            write!(f, "error_1to0={}", PythonFloat(self.error_1to0))?;
        }
        if self.error_0to1 != 0.0 {
            if self.error_1to0 != 0.0 {
                f.write_str(", ")?;
            }
            write!(f, "error_0to1={}", PythonFloat(self.error_0to1))?;
        }
        f.write_str(")")
    }
}
