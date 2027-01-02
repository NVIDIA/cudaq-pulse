// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Coupling, Frequency, QuantumSystem, target};
use crate::{Error, formatting::PythonString};

impl QuantumSystem {
    /// Attribution supplied with the system description.
    #[doc = include_str!("../python_links/system/QuantumSystem/attribution.md")]
    pub fn attribution(&self) -> &str {
        &self.attribution
    }

    /// The common convention for interpreting the carriers' frequencies.
    #[doc = include_str!("../python_links/system/QuantumSystem/frequency_frame.md")]
    pub fn frequency_frame(&self) -> &'static str {
        match self.qudits.values().next().map(|qudit| qudit.frequency) {
            Some(Frequency::Offset(_)) => "shared_reference",
            Some(Frequency::OwnCarrier) => "own_carrier",
            _ => "absolute",
        }
    }

    /// Anharmonicity in hertz by physical carrier ID.
    #[doc = include_str!("../python_links/system/QuantumSystem/anharmonicities.md")]
    pub fn anharmonicities(&self) -> BTreeMap<i64, Option<f64>> {
        self.qudits
            .iter()
            .map(|(&id, qudit)| (id, qudit.anharmonicity_hz))
            .collect()
    }

    /// Energy relaxation times by carrier. Values use the system file's
    /// scalar or per-transition representation in microseconds.
    #[doc = include_str!("../python_links/system/QuantumSystem/t1_times.md")]
    pub fn t1_times(&self) -> BTreeMap<i64, &Value> {
        self.qudits
            .iter()
            .map(|(&id, qudit)| (id, &qudit.t1_us))
            .collect()
    }

    /// Ramsey coherence times by carrier, in microseconds.
    #[doc = include_str!("../python_links/system/QuantumSystem/t2_times.md")]
    pub fn t2_times(&self) -> BTreeMap<i64, &Value> {
        self.qudits
            .iter()
            .map(|(&id, qudit)| (id, &qudit.t2_star_us))
            .collect()
    }

    /// Echo coherence times by carrier, in microseconds. Unknown values are JSON null.
    #[doc = include_str!("../python_links/system/QuantumSystem/t2_echo_times.md")]
    pub fn t2_echo_times(&self) -> BTreeMap<i64, &Value> {
        self.qudits
            .iter()
            .map(|(&id, qudit)| (id, &qudit.t2_echo_us))
            .collect()
    }

    /// Equilibrium excited-state populations by carrier.
    #[doc = include_str!("../python_links/system/QuantumSystem/thermal_populations.md")]
    pub fn thermal_populations(&self) -> BTreeMap<i64, f64> {
        self.qudits
            .iter()
            .map(|(&id, qudit)| (id, qudit.thermal_population))
            .collect()
    }

    /// Couplings in system-description order.
    #[doc = include_str!("../python_links/system/QuantumSystem/couplings.md")]
    pub fn couplings(&self) -> &[Coupling] {
        &self.couplings
    }

    /// The two carriers of each coupling, in system-description order.
    #[doc = include_str!("../python_links/system/QuantumSystem/coupling_map.md")]
    pub fn coupling_map(&self) -> Vec<[i64; 2]> {
        self.couplings
            .iter()
            .map(|coupling| coupling.qudits)
            .collect()
    }

    /// The connected carriers for each physical carrier, including isolates.
    #[doc = include_str!("../python_links/system/QuantumSystem/connectivity_graph.md")]
    pub fn connectivity_graph(&self) -> BTreeMap<i64, Vec<i64>> {
        let mut graph: BTreeMap<_, Vec<_>> =
            self.qudits.keys().map(|&id| (id, Vec::new())).collect();
        for coupling in &self.couplings {
            let [a, b] = coupling.qudits;
            graph.entry(a).or_default().push(b);
            graph.entry(b).or_default().push(a);
        }
        graph
    }

    /// Look up a coupling in either order, with a diagnostic for an absent pair.
    ///
    /// The same qudit twice is an invalid value, as in Python.
    pub fn require_coupling(&self, a: i64, b: i64) -> Result<&Coupling, Error> {
        let found = if a == b { None } else { self.coupling(a, b) };
        found.ok_or_else(|| {
            let mut partners: Vec<_> = self
                .couplings
                .iter()
                .filter_map(|coupling| {
                    let [first, second] = coupling.qudits;
                    if first == a {
                        Some(second)
                    } else if second == a {
                        Some(first)
                    } else {
                        None
                    }
                })
                .collect();
            partners.sort_unstable();
            let detail = if partners.is_empty() {
                format!("qudit {a} has no couplings")
            } else {
                let partners = partners
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("qudit {a} couples to {partners}")
            };
            if a == b {
                return Error::Diagnostic {
                    kind: crate::ErrorKind::InvalidValue,
                    message: format!(
                        "QuantumSystem.coupling takes two different qudits, got qudit {a} \
                         twice; {detail}"
                    ),
                    problems: Vec::new(),
                };
            }
            Error::NotFound(format!(
                "qudits {a} and {b} of {} are not coupled; {detail}",
                self.name
            ))
        })
    }

    /// Convert a pulse's drive amplitude into radians per nanosecond for a carrier.
    #[doc = include_str!("../python_links/system/QuantumSystem/drive_amplitude_scale.md")]
    pub fn drive_amplitude_scale(&self, qudit_index: i64) -> Result<f64, Error> {
        let qudit = self.qudit(qudit_index).ok_or_else(|| {
            Error::NotFound(format!(
                "qudit {qudit_index} is not in quantum system {}",
                PythonString(&self.name)
            ))
        })?;
        target::linear_drive_scale(qudit)
            .map(|scale| scale.unwrap_or(1.0))
            .map_err(|error| Error::InvalidSimulationInput(error.to_string()))
    }
}
