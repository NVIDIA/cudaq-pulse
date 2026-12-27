// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use serde_json::{Value, json};

use crate::simulation::{IqResonator, SystemReadoutCrosstalk};

use super::{Frequency, PhysicalQudit, QuantumSystem};

/// Frequency shift per photon, in Hz.
#[derive(Clone, Debug, PartialEq)]
pub enum ReadoutChi {
    /// The same shift for every level of the qudit being read.
    Constant(f64),
    /// A shift for each level of the qudit being read, starting at zero.
    /// Any higher level inherits the last value.
    ByLevel(Vec<f64>),
}

impl ReadoutChi {
    pub(crate) fn values(&self) -> &[f64] {
        match self {
            Self::Constant(value) => std::slice::from_ref(value),
            Self::ByLevel(values) => values,
        }
    }
}

/// One directed resonator shift declared in a quantum system file.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/system/ReadoutCrosstalk.md")]
pub struct ReadoutCrosstalk {
    /// Carrier ID of the qudit whose readout resonator causes the shift.
    #[doc = include_str!("../python_links/system/ReadoutCrosstalk/resonator_of.md")]
    pub resonator_of: i64,
    /// Carrier ID of the qudit that experiences the shift.
    #[doc = include_str!("../python_links/system/ReadoutCrosstalk/qudit.md")]
    pub qudit: i64,
    /// Shift in hertz per photon, either constant or indexed by the readout qudit's level.
    #[doc = include_str!("../python_links/system/ReadoutCrosstalk/chi_hz.md")]
    pub chi_hz: ReadoutChi,
}

impl ReadoutCrosstalk {
    pub(super) fn as_value(&self) -> Value {
        let chi = match &self.chi_hz {
            ReadoutChi::Constant(value) => json!(value),
            ReadoutChi::ByLevel(values) => json!(values),
        };
        json!({"resonator_of": self.resonator_of, "qudit": self.qudit, "chi_hz": chi})
    }
}

impl QuantumSystem {
    pub(super) fn simulation_readout_crosstalk(&self) -> Option<Arc<SystemReadoutCrosstalk>> {
        if self.readout_crosstalk.is_empty() {
            return None;
        }
        let mut resonators = BTreeMap::new();
        for entry in &self.readout_crosstalk {
            resonators
                .entry(entry.resonator_of)
                .or_insert_with(|| resonator(&self.qudits[&entry.resonator_of]));
        }
        Some(Arc::new(SystemReadoutCrosstalk {
            entries: self.readout_crosstalk.clone(),
            resonators,
        }))
    }
}

fn resonator(qudit: &PhysicalQudit) -> Result<(IqResonator, Option<f64>), &'static str> {
    let readout = qudit.readout.as_ref().ok_or("has no readout")?;
    let fields = readout.fields();
    let (dispersive_shift_hz, linewidth_hz) = match (
        fields.get("dispersive_shift_hz").and_then(Value::as_f64),
        fields.get("linewidth_hz").and_then(Value::as_f64),
    ) {
        (Some(shift), Some(width)) => (shift, width),
        (Some(_), None) => return Err("gives no linewidth_hz"),
        (None, Some(_)) => return Err("gives no dispersive_shift_hz"),
        (None, None) => return Err("gives no dispersive_shift_hz and no linewidth_hz"),
    };
    let photons_at_unit_amplitude = fields
        .get("photons_at_unit_amplitude")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| {
            let amplitude = qudit
                .gate("readout", [0, 1])
                .and_then(|pulse| pulse.fields().get("amplitude"))
                .and_then(Value::as_f64)
                .filter(|amplitude| *amplitude != 0.0)
                .unwrap_or(1.0);
            4.0 / amplitude.powi(2)
        });
    Ok((
        IqResonator {
            dispersive_shift_hz,
            linewidth_hz,
            photons_at_unit_amplitude,
            efficiency: 1.0,
        },
        readout.frequency.map(Frequency::compiler_hz),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resonator_parameters_match_python() {
        let source = serde_json::from_str(include_str!(
            "../../../../tests/parity/systems/readout-crosstalk.json"
        ))
        .unwrap();
        let system = QuantumSystem::from_dict(&source).unwrap();
        let reference: Value = serde_json::from_str(include_str!(
            "../../../../tests/parity/system_crosstalk.json"
        ))
        .unwrap();
        let expected: Vec<[f64; 6]> =
            serde_json::from_value(reference["resonators"].clone()).unwrap();
        for [index, shift, linewidth, frequency, has_frequency, photons] in expected {
            let (actual, fixed) = resonator(system.qudit(index as i64).unwrap()).unwrap();
            assert_eq!(actual.dispersive_shift_hz, shift);
            assert_eq!(actual.linewidth_hz, linewidth);
            assert_eq!(fixed, (has_frequency != 0.0).then_some(frequency));
            assert_eq!(actual.photons_at_unit_amplitude, photons);
        }
    }
}
