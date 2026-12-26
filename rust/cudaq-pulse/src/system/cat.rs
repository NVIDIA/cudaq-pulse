// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::simulation::TwoPhotonCoupling;

use super::{Problem, ProblemKind, QuantumSystem, SystemError};

/// Whether the lossy buffer is modeled as a qudit or eliminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatBuffer {
    Modeled,
    Eliminated,
}

/// Parameters of a cat model with two-photon storage–buffer exchange.
#[doc = include_str!("../python_links/system/CatModel.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CatModel {
    pub(super) cats: BTreeMap<i64, i64>,
    pub(super) photons: BTreeMap<i64, f64>,
    pub(super) dense_up_to: usize,
    pub(super) buffer: CatBuffer,
}

impl CatModel {
    /// Storage carrier IDs mapped to their buffer carrier IDs.
    #[doc = include_str!("../python_links/system/CatModel/cats.md")]
    pub fn cats(&self) -> &BTreeMap<i64, i64> {
        &self.cats
    }

    /// Photon count in each storage's code states.
    #[doc = include_str!("../python_links/system/CatModel/photons.md")]
    pub fn photons(&self) -> &BTreeMap<i64, f64> {
        &self.photons
    }

    /// Amplitude of the coherent code states for the given storage.
    #[doc = include_str!("../python_links/system/CatModel/alpha.md")]
    pub fn alpha(&self, storage: i64) -> Option<f64> {
        self.photons.get(&storage).map(|photons| photons.sqrt())
    }

    /// Largest register dimension simulated by a density matrix.
    #[doc = include_str!("../python_links/system/CatModel/dense_up_to.md")]
    pub fn dense_up_to(&self) -> usize {
        self.dense_up_to
    }

    #[doc = include_str!("../python_links/system/CatModel/buffer.md")]
    pub fn buffer(&self) -> CatBuffer {
        self.buffer
    }

    pub(super) fn as_value(&self) -> Value {
        let photons = self
            .photons
            .values()
            .next()
            .copied()
            .filter(|first| self.photons.values().all(|value| value == first));
        json!({
            "kind": "cat",
            "cats": self.cats,
            "photons": photons.map_or_else(|| json!(self.photons), |value| json!(value)),
            "dense_up_to": self.dense_up_to,
            "buffer": match self.buffer {
                CatBuffer::Modeled => "modeled",
                CatBuffer::Eliminated => "eliminated",
            },
        })
    }
}

impl QuantumSystem {
    /// Read the static two-photon couplings for CPU simulation.
    /// External pump controls are supplied separately in the simulation options.
    pub fn static_cat_exchange(&self) -> Result<Vec<TwoPhotonCoupling>, SystemError> {
        let Some(cat) = self.model().cat() else {
            return Ok(Vec::new());
        };
        cat.cats()
            .iter()
            .map(|(&storage, &buffer)| {
                let strength_hz = self
                    .coupling(storage, buffer)
                    .and_then(|coupling| coupling.strength_hz)
                    .ok_or_else(|| {
                        SystemError::Definition(vec![Problem {
                            path: "couplings".into(),
                            kind: ProblemKind::Invalid,
                            message: format!(
                                "qudits {storage} and {buffer} have no measured exchange strength"
                            ),
                            fix: None,
                        }])
                    })?;
                Ok(TwoPhotonCoupling {
                    storage,
                    buffer,
                    strength_hz,
                    pump_hz_per_amplitude: 0.0,
                })
            })
            .collect()
    }
}
