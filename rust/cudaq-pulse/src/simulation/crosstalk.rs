// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use crate::{Error, Module, SiteLineRole, SiteTree, system};

use super::IqResonator;

/// Frequency shifts of a carrier caused by photons in another carrier's resonator.
#[derive(Clone, Copy, Debug)]
pub struct ReadoutCrosstalk<'a> {
    /// Physical carrier ID that owns the readout resonator.
    pub resonator_of: i64,
    /// Physical carrier ID whose frequency shifts.
    pub shifted_qudit: i64,
    /// Shift in Hz per photon, by the level of the resonator's qudit.
    /// Levels past the last element use that element.
    pub chi_hz: &'a [f64],
    /// Resonator model used to derive photon population from the readout drive.
    pub resonator: IqResonator,
    /// The midpoint frequency in Hz. Without one, use the readout tone.
    pub resonator_frequency_hz: Option<f64>,
}

type Resonator = Result<(IqResonator, Option<f64>), &'static str>;

#[derive(Debug)]
pub(crate) struct SystemReadoutCrosstalk {
    pub(crate) entries: Vec<system::ReadoutCrosstalk>,
    pub(crate) resonators: BTreeMap<i64, Resonator>,
}

impl SystemReadoutCrosstalk {
    pub(crate) fn simulation_attributes(
        &self,
        module: &Module,
        modes: &[i64],
    ) -> Result<Option<String>, Error> {
        let mut tree = None;
        let active: BTreeSet<_> = if modes.is_empty() {
            let sites = module.site_tree()?;
            let carriers = sites.lines.iter().filter_map(|line| line.carrier).collect();
            tree = Some(sites);
            carriers
        } else {
            modes.iter().copied().collect()
        };
        let mut read_out = None;
        let mut shifts = Vec::new();
        for (entry, entry_data) in self.entries.iter().enumerate() {
            let resonator_of = entry_data.resonator_of;
            let qudit = entry_data.qudit;
            if !active.contains(&resonator_of) || !active.contains(&qudit) {
                continue;
            }
            let (resonator, resonator_frequency_hz) = match self.resonators[&resonator_of] {
                Ok(data) => data,
                Err(reason) => {
                    let carriers = match &read_out {
                        Some(carriers) => carriers,
                        None => {
                            let sites = match tree.as_ref() {
                                Some(sites) => sites,
                                None => tree.insert(module.site_tree()?),
                            };
                            read_out.insert(readout_carriers(sites))
                        }
                    };
                    if !carriers.contains(&resonator_of) {
                        continue;
                    }
                    return Err(Error::UnsupportedReadoutCrosstalk {
                        entry,
                        resonator_of,
                        qudit,
                        reason,
                    });
                }
            };
            shifts.push(ReadoutCrosstalk {
                resonator_of,
                shifted_qudit: qudit,
                chi_hz: entry_data.chi_hz.values(),
                resonator,
                resonator_frequency_hz,
            });
        }
        (!shifts.is_empty())
            .then(|| readout_crosstalk_attributes(&shifts))
            .transpose()
    }
}

fn readout_carriers(tree: &SiteTree) -> BTreeSet<i64> {
    let mut carriers = BTreeSet::new();
    for site in &tree.sites {
        let op = site
            .operation
            .strip_prefix("pulse.")
            .unwrap_or(&site.operation);
        if !matches!(op, "readout" | "probe") {
            continue;
        }
        match site.line.and_then(|line| tree.lines[line].carrier) {
            Some(carrier) => {
                carriers.insert(carrier);
            }
            None => carriers.extend(tree.lines.iter().filter_map(|line| {
                (line.role == SiteLineRole::Readout)
                    .then_some(line.carrier)
                    .flatten()
            })),
        }
    }
    carriers
}

pub(crate) fn readout_crosstalk_attributes(
    shifts: &[ReadoutCrosstalk<'_>],
) -> Result<String, Error> {
    let mut pairs = Vec::new();
    let mut chis = Vec::new();
    let mut resonators = BTreeMap::new();
    let mut resonator_order = Vec::new();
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
        match resonators.insert(shift.resonator_of, fields) {
            Some(previous) if previous != fields => {
                return Err(Error::InvalidSimulationInput(
                    "conflicting parameters for one crosstalk resonator".into(),
                ));
            }
            None => resonator_order.push(fields),
            Some(_) => {}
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
        array("f64", resonator_order.into_iter().flatten())
    ))
}
