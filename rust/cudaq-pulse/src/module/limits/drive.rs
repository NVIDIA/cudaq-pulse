// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, ffi::CString, mem, ptr};

use cudaq_pulse_sys as sys;
use serde_json::Value;

use super::{
    ControllerLimitReport, Module, c_string, empty_limit_result, ratio, read_limit_result,
};
use crate::Error;

pub(super) fn diagnostic_line(message: &str) -> Result<usize, Error> {
    // Both ABI checks name the logical line before the drive's start.
    let line = message
        .rsplit_once("): the drive at ")
        .and_then(|(label, _)| {
            if let Some(unnamed) = label.strip_prefix("line ") {
                unnamed
                    .split_once(" (drive of qudit ")
                    .map(|(line, _)| line)
            } else {
                label.rsplit_once(" (line ").map(|(_, line)| line)
            }
        })
        .and_then(|line| line.parse().ok());
    line.ok_or(Error::InvalidNativeOutput {
        operation: "order drive limit diagnostics",
        reason: "diagnostic is missing its logical drive line",
    })
}

#[derive(Debug)]
struct DriveLineBound {
    qudit: i64,
    place: i64,
    output: i64,
    maximum: f64,
    line_override: bool,
    name: Option<String>,
    reference_hz: Option<f64>,
}

#[derive(Debug)]
struct DriveBounds {
    maximum: f64,
    lines: Vec<DriveLineBound>,
}

fn stated_bound(value: &Value) -> Option<f64> {
    match value {
        Value::Null => None,
        Value::String(text) if text == "inf" => Some(f64::INFINITY),
        // Let the native checker diagnose invalid values alongside its other
        // input validation.
        _ => Some(value.as_f64().unwrap_or(f64::NAN)),
    }
}

impl DriveBounds {
    fn is_configured(controller: &Value, key: &str) -> bool {
        let limits = &controller["limits"];
        !limits[key].is_null()
            || limits["drive_lines"]
                .as_array()
                .is_some_and(|lines| lines.iter().any(|line| !line[key].is_null()))
    }

    fn for_controller(
        controller: &Value,
        key: &str,
        places: &mut BTreeMap<i64, i64>,
    ) -> Option<Self> {
        let limits = &controller["limits"];
        let default = stated_bound(&limits[key]);
        let drive_lines = limits["drive_lines"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let has_readout_lines = limits["readout_lines"]
            .as_array()
            .is_some_and(|lines| !lines.is_empty());
        let maximum = if drive_lines.is_empty() && !has_readout_lines {
            default.unwrap_or(f64::INFINITY)
        } else {
            f64::INFINITY
        };

        let mut lines = Vec::new();
        for (output, line) in drive_lines.iter().enumerate() {
            let carriers: Vec<_> = match line["qudits"].as_array() {
                Some(carriers) => carriers.iter().filter_map(Value::as_i64).collect(),
                None => line
                    .as_i64()
                    .or_else(|| line["qudit"].as_i64())
                    .into_iter()
                    .collect(),
            };
            let output = if carriers.len() > 1 {
                output as i64
            } else {
                -1
            };
            let own = stated_bound(&line[key]);
            for qudit in carriers {
                let place = places.entry(qudit).or_default();
                if let Some(bound) = own.or(default).filter(|&bound| bound != f64::INFINITY) {
                    lines.push(DriveLineBound {
                        qudit,
                        place: *place,
                        output,
                        maximum: bound,
                        line_override: own.is_some(),
                        name: line["name"].as_str().map(str::to_owned),
                        reference_hz: line["frequency_hz"].as_f64(),
                    });
                }
                *place += 1;
            }
        }
        if maximum == f64::INFINITY && lines.is_empty() {
            return None;
        }
        Some(Self { maximum, lines })
    }

    fn names(&self) -> Result<Vec<Option<CString>>, Error> {
        self.lines
            .iter()
            .map(|line| {
                line.name
                    .as_deref()
                    .map(|name| c_string(name, "drive line name"))
                    .transpose()
            })
            .collect()
    }
}

#[derive(Debug)]
pub(super) struct ControllerSlew {
    bounds: DriveBounds,
    sample_rate_ghz: f64,
    samples_per_cycle: [i64; 2],
}

impl ControllerSlew {
    const KEY: &str = "max_slew_per_ns";

    pub(super) fn is_configured(controller: &Value) -> bool {
        DriveBounds::is_configured(controller, Self::KEY)
    }

    pub(super) fn for_controller(
        controller: &Value,
        clock_ghz: f64,
        places: &mut BTreeMap<i64, i64>,
    ) -> Option<Self> {
        let limits = &controller["limits"];
        Some(Self {
            bounds: DriveBounds::for_controller(controller, Self::KEY, places)?,
            sample_rate_ghz: limits["sample_rate_ghz"]
                .as_f64()
                .or_else(|| limits["clock_ghz"].as_f64())
                .unwrap_or(clock_ghz),
            samples_per_cycle: ratio(&controller["sample_rate"]).unwrap_or([0, 0]),
        })
    }

    pub(super) fn check(&self, module: &Module) -> Result<ControllerLimitReport, Error> {
        let names = self.bounds.names()?;
        let lines = self
            .bounds
            .lines
            .iter()
            .zip(&names)
            .map(|(line, name)| sys::cqp_drive_slew_line {
                qudit: line.qudit,
                place: line.place,
                output: line.output,
                max_slew_per_ns: line.maximum,
                name: name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
                line_override: u8::from(line.line_override),
            })
            .collect::<Vec<_>>();
        let input = sys::cqp_drive_slew_limits {
            size: mem::size_of::<sys::cqp_drive_slew_limits>(),
            samples_num: self.samples_per_cycle[0],
            samples_den: self.samples_per_cycle[1],
            sample_rate_ghz: self.sample_rate_ghz,
            max_slew_per_ns: self.bounds.maximum,
            lines: lines.as_ptr(),
            line_count: lines.len(),
        };
        let mut out = empty_limit_result();
        // SAFETY: The module, input and all borrowed arrays and C strings
        // are live for the call. The output is writable with its size set.
        let status =
            unsafe { sys::cqp_module_check_drive_slew(module.raw.as_ptr(), &input, &mut out) };
        read_limit_result(out, status)
    }
}

#[derive(Debug)]
pub(super) struct ControllerFrequencyOffset(DriveBounds);

impl ControllerFrequencyOffset {
    const KEY: &str = "max_frequency_offset_hz";

    pub(super) fn is_configured(controller: &Value) -> bool {
        DriveBounds::is_configured(controller, Self::KEY)
    }

    pub(super) fn for_controller(
        controller: &Value,
        places: &mut BTreeMap<i64, i64>,
    ) -> Option<Self> {
        Some(Self(DriveBounds::for_controller(
            controller,
            Self::KEY,
            places,
        )?))
    }

    pub(super) fn check(
        &self,
        module: &Module,
        references_hz: &[f64],
    ) -> Result<ControllerLimitReport, Error> {
        let names = self.0.names()?;
        let lines = self
            .0
            .lines
            .iter()
            .zip(&names)
            .map(|(line, name)| sys::cqp_drive_frequency_offset_line {
                qudit: line.qudit,
                place: line.place,
                max_frequency_offset_hz: line.maximum,
                reference_hz: line.reference_hz.unwrap_or(f64::NAN),
                name: name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
                line_override: u8::from(line.line_override),
            })
            .collect::<Vec<_>>();
        let input = sys::cqp_drive_frequency_offset_limits {
            size: mem::size_of::<sys::cqp_drive_frequency_offset_limits>(),
            max_frequency_offset_hz: self.0.maximum,
            reference_hz_by_qudit: sys::cqp_span_f64 {
                data: references_hz.as_ptr(),
                size: references_hz.len(),
            },
            lines: lines.as_ptr(),
            line_count: lines.len(),
        };
        let mut out = empty_limit_result();
        // SAFETY: The module, input and all borrowed arrays and C strings
        // are live for the call. The output is writable with its size set.
        let status = unsafe {
            sys::cqp_module_check_drive_frequency_offset(module.raw.as_ptr(), &input, &mut out)
        };
        read_limit_result(out, status)
    }
}
