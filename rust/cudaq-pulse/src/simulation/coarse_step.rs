// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use crate::{formatting::PythonGeneral, system::ResidualZZ};

const STEPS_PER_PERIOD: u32 = 20;
const MAX_HZ_NS: f64 = 1e9 / STEPS_PER_PERIOD as f64 * (1.0 + 1e-9);

/// An explicit simulation step is too coarse for the interactions it must resolve.
#[doc = include_str!("../python_links/simulation/CoarseStepWarning.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseStepWarning(String);

impl fmt::Display for CoarseStepWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl CoarseStepWarning {
    pub(super) fn neutral_atom(
        dt_ns: f64,
        clock_ghz: f64,
        modes: &[i64],
        terms: &[ResidualZZ],
    ) -> Option<Self> {
        let mut total_hz = 0.0;
        let mut strongest: Option<&ResidualZZ> = None;
        for term in terms {
            if term.levels != Some([1, 1]) || !term.qudits.iter().all(|id| modes.contains(id)) {
                continue;
            }
            let rate = term.rate_hz.abs();
            total_hz += rate;
            if strongest.is_none_or(|current| rate > current.rate_hz.abs()) {
                strongest = Some(term);
            }
        }
        if !total_hz.is_finite() || total_hz * dt_ns <= MAX_HZ_NS {
            return None;
        }
        let strongest = strongest?;
        let [first, second] = strongest.qudits;
        let step = PythonGeneral(dt_ns);
        let total_mhz = PythonGeneral(total_hz / 1e6);
        let strongest_mhz = PythonGeneral(strongest.rate_hz.abs() / 1e6);
        let steps_per_period = PythonGeneral(1e9 / (total_hz * dt_ns));
        let cycle_ns = clock_ghz.recip();
        let bound = 1e9 / STEPS_PER_PERIOD as f64 / total_hz;
        let suggestion = suggested_step(cycle_ns, bound).map_or_else(
            || "Leave dt_ns out.".to_owned(),
            |(dt_ns, steps)| {
                format!(
                    "Pass dt_ns={dt_ns} or less ({steps} steps per {} ns clock cycle keep pulse \
                     edges on the step grid), or leave dt_ns out.",
                    PythonGeneral(cycle_ns)
                )
            },
        );
        Some(Self(format!(
            "simulate(dt_ns={step}): the pair terms (C6 / r^6) of the simulated atoms add to \
             {total_mhz:.4} MHz, the frequency of every atom in its Rydberg level; the strongest, \
             atoms {first} and {second}, is {strongest_mhz:.4} MHz. So a step of {step} ns takes \
             {steps_per_period:.3} steps per period of their sum. A fixed-step integrator damps \
             and dephases what it resolves with fewer than {STEPS_PER_PERIOD} steps per period, \
             so the result may be wrong. {suggestion}"
        )))
    }
}

fn suggested_step(cycle_ns: f64, bound: f64) -> Option<(String, u64)> {
    let allowed = bound * (1.0 + 1e-9);
    let mut low = ((cycle_ns / bound - 1e-9).ceil() as u64).max(1);
    let printed = |count| format!("{:.3}", PythonGeneral(cycle_ns / count as f64));
    let fits = |step: &str| step.parse::<f64>().is_ok_and(|step| step <= allowed);
    let first = printed(low);
    if fits(&first) {
        return Some((first, low));
    }
    // The printed value can round above the bound. Find the first grid
    // division whose three-significant-digit spelling also fits.
    let mut high = low.checked_mul(2)?;
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(&printed(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }
    Some((printed(high), high))
}
