// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use serde_json::{Value, json};

use crate::Error;

type ReturnDelayProblem = (&'static str, &'static str);

fn delay_ns(value: &Value) -> Result<f64, ReturnDelayProblem> {
    value
        .as_f64()
        .filter(|ns| ns.is_finite() && *ns >= 0.0)
        .ok_or(("", "return_delay_ns must be a finite time, 0 or more"))
}

pub(crate) fn return_delays_ns(
    value: Option<&Value>,
    qudits: &[i64],
) -> Result<BTreeMap<i64, f64>, ReturnDelayProblem> {
    let mut delays: BTreeMap<_, _> = qudits.iter().map(|&qudit| (qudit, 0.0)).collect();
    match value {
        Some(Value::Object(values)) => {
            for (qudit, ns) in values {
                let qudit = qudit
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| (".return_delay_ns", "is keyed by qudits"))?;
                let delay = delays.get_mut(&qudit).ok_or((
                    "",
                    "return_delay_ns must be keyed by the qudits the line reaches",
                ))?;
                *delay = delay_ns(ns)?;
            }
        }
        Some(value) => {
            let ns = delay_ns(value)?;
            delays.values_mut().for_each(|delay| *delay = ns);
        }
        None => {}
    }
    Ok(delays)
}

pub(crate) fn return_delay_file_value(delays: &BTreeMap<i64, f64>) -> Option<Value> {
    let first = *delays.values().next()?;
    if delays.values().all(|&delay| delay == first) {
        return (first > 0.0).then(|| json!(first));
    }
    Some(json!(delays))
}

#[derive(Clone, Debug, Default)]
pub(crate) struct AcquisitionTiming {
    pub(crate) stop_dead_cycles: u64,
    round_trip_ns: Option<Arc<BTreeMap<i64, f64>>>,
}

impl AcquisitionTiming {
    pub(crate) fn new(stop_dead_cycles: u64, round_trip_ns: BTreeMap<i64, f64>) -> Self {
        Self {
            stop_dead_cycles,
            round_trip_ns: (!round_trip_ns.is_empty()).then(|| Arc::new(round_trip_ns)),
        }
    }

    pub(crate) fn stop_after(&self, window_end_cycles: i64) -> Result<i64, Error> {
        window_end_cycles
            .checked_add_unsigned(self.stop_dead_cycles)
            .map(|stopped| stopped.max(0))
            .ok_or_else(|| {
                Error::InvalidShotTiming("acquisition stop cycle count overflows".into())
            })
    }

    pub(crate) fn has_return(&self, qudit: i64) -> bool {
        self.round_trip_ns
            .as_ref()
            .is_some_and(|delays| delays.contains_key(&qudit))
    }

    pub(crate) fn shift_window_cycle(
        &self,
        cycles: i64,
        qudit: Option<i64>,
        clock_ghz: f64,
    ) -> Result<i64, Error> {
        cycles
            .checked_add(self.return_cycles(qudit, clock_ghz)?)
            .ok_or_else(|| {
                Error::InvalidShotTiming("returned acquisition cycle count overflows".into())
            })
    }

    pub(crate) fn detector_delays(
        &self,
        detectors: &[(i64, i64)],
        explicit: &[(i64, i64)],
        clock_ghz: f64,
    ) -> Result<Vec<(i64, i64)>, Error> {
        let mut delays = explicit.to_vec();
        for &(qudit, _) in detectors {
            if explicit.iter().any(|&(carrier, _)| carrier == qudit) {
                continue;
            }
            let shift = self.return_cycles(Some(qudit), clock_ghz)?;
            if shift > 0 {
                delays.push((qudit, shift));
            }
        }
        Ok(delays)
    }

    fn return_cycles(&self, qudit: Option<i64>, clock_ghz: f64) -> Result<i64, Error> {
        let Some(ns) = self
            .round_trip_ns
            .as_ref()
            .and_then(|delays| delays.get(&qudit?))
        else {
            return Ok(0);
        };
        let cycles = (ns * clock_ghz - 1e-9).ceil().max(0.0);
        if cycles >= i64::MAX as f64 {
            return Err(Error::InvalidShotTiming(
                "detector return cycle count overflows".into(),
            ));
        }
        Ok(cycles as i64)
    }
}
