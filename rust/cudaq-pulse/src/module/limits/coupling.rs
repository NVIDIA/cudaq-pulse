// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, ptr};

use cudaq_pulse_sys as sys;
use serde_json::Value;

use super::{
    ControllerLimitReport, Module, c_string, empty_limit_result, ratio, read_limit_result,
};
use crate::{Error, Target};

#[derive(Debug)]
struct LineVoltage {
    qudits: Vec<i64>,
    amplitude_per_volt: f64,
    max_volts: f64,
    max_volts_per_ns: f64,
    sample_rate: [i64; 2],
    clock_ratio: [i64; 2],
    controller: Option<String>,
}

#[derive(Debug)]
pub(super) struct CouplingVoltage(Vec<LineVoltage>);

fn voltage_bound(value: &Value) -> f64 {
    if value.is_null() {
        f64::INFINITY
    } else {
        value.as_f64().unwrap_or(f64::NAN)
    }
}

impl CouplingVoltage {
    pub(super) fn for_target(target: &Target, controllers: &[Value]) -> Option<Self> {
        let lines = target
            .export_coupling_lines()
            .iter()
            .filter_map(|line| {
                let limits = &line["limits"];
                let max_volts = voltage_bound(&limits["max_volts"]);
                let max_volts_per_ns = voltage_bound(&limits["max_volts_per_ns"]);
                if max_volts == f64::INFINITY && max_volts_per_ns == f64::INFINITY {
                    return None;
                }
                let owner = if controllers.len() == 1 {
                    Some(0)
                } else {
                    line["controller"]
                        .as_u64()
                        .and_then(|index| usize::try_from(index).ok())
                };
                let controller = owner.and_then(|index| controllers.get(index));
                if controllers.len() > 1 && controller.is_none() {
                    return None;
                }
                let clock =
                    controller.map_or(&Value::Null, |controller| &controller["clock_ratio"]);
                let inherited_rate =
                    controller.map_or(&Value::Null, |controller| &controller["sample_rate"]);
                let sample_rate = if !line["sample_rate"].is_null() {
                    &line["sample_rate"]
                } else if !inherited_rate.is_null() {
                    inherited_rate
                } else {
                    clock
                };
                let qudits = line["qudits"]
                    .as_array()
                    .and_then(|values| values.iter().map(Value::as_i64).collect())
                    .unwrap_or_default();
                Some(LineVoltage {
                    qudits,
                    amplitude_per_volt: limits["amplitude_per_volt"].as_f64().unwrap_or(f64::NAN),
                    max_volts,
                    max_volts_per_ns,
                    sample_rate: ratio(sample_rate).unwrap_or([0, 0]),
                    clock_ratio: ratio(clock).unwrap_or([0, 0]),
                    controller: owner.filter(|_| controllers.len() > 1).map(|index| {
                        controllers[index]["name"]
                            .as_str()
                            .map_or_else(|| format!("controllers[{index}]"), str::to_owned)
                    }),
                })
            })
            .collect::<Vec<_>>();
        (!lines.is_empty()).then_some(Self(lines))
    }

    pub(super) fn check(&self, module: &Module) -> Result<ControllerLimitReport, Error> {
        let names = self
            .0
            .iter()
            .map(|line| {
                line.controller
                    .as_deref()
                    .map(|name| c_string(name, "coupling controller name"))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let lines = self
            .0
            .iter()
            .zip(&names)
            .map(|(line, name)| sys::cqp_coupling_voltage_line {
                qudits: sys::cqp_span_i64 {
                    data: line.qudits.as_ptr(),
                    size: line.qudits.len(),
                },
                amplitude_per_volt: line.amplitude_per_volt,
                max_volts: line.max_volts,
                max_volts_per_ns: line.max_volts_per_ns,
                samples_num: line.sample_rate[0],
                samples_den: line.sample_rate[1],
                clock_num: line.clock_ratio[0],
                clock_den: line.clock_ratio[1],
                controller: name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
            })
            .collect::<Vec<_>>();
        let input = sys::cqp_coupling_voltage_limits {
            size: mem::size_of::<sys::cqp_coupling_voltage_limits>(),
            lines: lines.as_ptr(),
            line_count: lines.len(),
        };
        let mut out = empty_limit_result();
        // SAFETY: The module, input and all borrowed arrays and strings are
        // live for the call. The output is writable with its size set.
        let status = unsafe {
            sys::cqp_module_check_coupling_voltage(module.raw.as_ptr(), &input, &mut out)
        };
        read_limit_result(out, status)
    }
}
