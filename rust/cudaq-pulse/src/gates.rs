// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Calibrated gates and their published pulse data.

use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("python_links/gates/Gate.md")]
pub enum Gate {
    Cz,
    #[doc = include_str!("python_links/gates/Gate/Readout.md")]
    Readout,
    #[doc = include_str!("python_links/gates/Gate/S.md")]
    S,
    #[doc = include_str!("python_links/gates/Gate/T.md")]
    T,
    #[doc = include_str!("python_links/gates/Gate/X.md")]
    X,
    #[doc = include_str!("python_links/gates/Gate/X90.md")]
    X90,
    #[doc = include_str!("python_links/gates/Gate/Y.md")]
    Y,
    #[doc = include_str!("python_links/gates/Gate/Y90.md")]
    Y90,
    #[doc = include_str!("python_links/gates/Gate/Z.md")]
    Z,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct DragCalibration {
    pub duration_ns: f64,
    pub sigma_ns: f64,
    pub amplitude: f64,
    pub beta_ns: f64,
    pub phase_rad: f64,
    /// The unit complex rotation calculated by the target writer.
    pub phase_rotation: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct ReadoutCalibration {
    pub duration_ns: Option<f64>,
    pub amplitude: Option<f64>,
    pub sigma_ns: Option<f64>,
    pub integration_ns: Option<f64>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(tag = "shape", rename_all = "snake_case")]
#[non_exhaustive]
pub enum GateCalibration {
    Drag(DragCalibration),
    Readout(ReadoutCalibration),
    VirtualZ { phase_rad: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum DriveCalibration {
    Drag(DragCalibration),
    VirtualZ { phase_rad: f64 },
}

impl GateCalibration {
    pub(crate) fn valid_for(self, gate: Gate) -> bool {
        match (gate, self) {
            (Gate::X | Gate::X90 | Gate::Y | Gate::Y90, Self::Drag(pulse)) => {
                [
                    pulse.duration_ns,
                    pulse.sigma_ns,
                    pulse.amplitude,
                    pulse.beta_ns,
                    pulse.phase_rad,
                ]
                .into_iter()
                .all(f64::is_finite)
                    && pulse.duration_ns >= 0.0
                    && pulse.sigma_ns >= 0.0
                    && (pulse.phase_rad != 0.0) == pulse.phase_rotation.is_some()
                    && pulse
                        .phase_rotation
                        .is_none_or(|rotation| rotation.iter().all(|x| x.abs() <= 1.0))
            }
            (Gate::Readout, Self::Readout(pulse)) => {
                [pulse.duration_ns, pulse.sigma_ns, pulse.integration_ns]
                    .into_iter()
                    .flatten()
                    .all(|x| x.is_finite() && x >= 0.0)
                    && pulse.amplitude.is_none_or(f64::is_finite)
            }
            (Gate::Z | Gate::S | Gate::T, Self::VirtualZ { phase_rad }) => phase_rad.is_finite(),
            _ => false,
        }
    }
}
