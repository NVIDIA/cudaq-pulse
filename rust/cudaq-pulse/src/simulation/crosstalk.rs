// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::Error;

use super::IqResonator;

/// Frequency shifts of a carrier caused by photons in another carrier's resonator.
#[derive(Clone, Copy, Debug)]
pub struct ReadoutCrosstalk<'a> {
    pub resonator_of: i64,
    pub shifted_qudit: i64,
    /// Shift in Hz per photon, by the level of the resonator's qudit.
    /// Levels past the last element use that element.
    pub chi_hz: &'a [f64],
    pub resonator: IqResonator,
    /// The midpoint frequency in Hz. Without one, use the readout tone.
    pub resonator_frequency_hz: Option<f64>,
}

pub(crate) fn readout_crosstalk_attributes(
    shifts: &[ReadoutCrosstalk<'_>],
) -> Result<String, Error> {
    let mut pairs = Vec::new();
    let mut chis = Vec::new();
    let mut resonators = BTreeMap::new();
    for shift in shifts {
        let count = i64::try_from(shift.chi_hz.len()).unwrap_or(-1);
        if shift.resonator_of < 0
            || shift.shifted_qudit < 0
            || count < 1
            || shift.chi_hz.iter().any(|chi| !chi.is_finite())
        {
            return Err(Error::InvalidSimulationInput(
                "invalid readout crosstalk shifts".into(),
            ));
        }
        let resonator = shift.resonator;
        let frequency = shift.resonator_frequency_hz.unwrap_or(0.0);
        if !resonator.dispersive_shift_hz.is_finite()
            || !resonator.linewidth_hz.is_finite()
            || resonator.linewidth_hz <= 0.0
            || !resonator.photons_at_unit_amplitude.is_finite()
            || resonator.photons_at_unit_amplitude < 0.0
            || !frequency.is_finite()
        {
            return Err(Error::InvalidSimulationInput(
                "invalid crosstalk resonator".into(),
            ));
        }
        let fields = [
            shift.resonator_of as f64,
            resonator.dispersive_shift_hz,
            resonator.linewidth_hz,
            frequency,
            f64::from(u8::from(shift.resonator_frequency_hz.is_some())),
            resonator.photons_at_unit_amplitude,
        ];
        if resonators
            .insert(shift.resonator_of, fields)
            .is_some_and(|previous| previous != fields)
        {
            return Err(Error::InvalidSimulationInput(
                "conflicting parameters for one crosstalk resonator".into(),
            ));
        }
        pairs.extend([shift.resonator_of, shift.shifted_qudit, count]);
        chis.extend_from_slice(shift.chi_hz);
    }
    fn array<T: std::fmt::Debug>(kind: &str, values: impl IntoIterator<Item = T>) -> String {
        let contents = values
            .into_iter()
            .map(|value| format!("{value:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        if contents.is_empty() {
            format!("array<{kind}>")
        } else {
            format!("array<{kind}: {contents}>")
        }
    }
    Ok(format!(
        "{{pulse.crosstalk_pairs = {}, pulse.crosstalk_chi_hz = {}, pulse.readout_resonators = {}}}",
        array("i64", pairs),
        array("f64", chis),
        array("f64", resonators.into_values().flatten())
    ))
}
