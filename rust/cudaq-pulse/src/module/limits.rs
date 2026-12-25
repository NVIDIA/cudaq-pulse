// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, mem, ptr, str};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, c_string, check_status, string_pointers};
use crate::{Error, Target};

/// Limits of a controller, in program cycles unless otherwise specified.
#[derive(Clone, Copy, Debug)]
pub struct ControllerLimits<'a> {
    pub issue_cycles: i64,
    pub gap_cycles: i64,
    /// Ratio of controller waveform samples to program cycles.
    pub samples_per_cycle: [i64; 2],
    pub sample_granule: i64,
    pub waveform_samples: Option<i64>,
    pub max_frequencies_per_line: Option<i64>,
    pub max_events: Option<i64>,
    pub detector_recovery_cycles: i64,
    pub feedback_latency_cycles: i64,
    pub shared_waveform_memory: bool,
    pub supports_scaling: bool,
    pub synthesizes_hold: bool,
    pub supports_answer_timeouts: bool,
    /// Resolve mixed loop periods before reporting results.
    pub resolve: bool,
    /// Physical carrier and detector ID pairs.
    pub detectors: &'a [(i64, i64)],
    /// Physical carrier and extra detector latency pairs.
    pub detector_delays: &'a [(i64, i64)],
    pub synthesized_shapes: &'a [&'a str],
    pub timeout_functions: &'a [&'a str],
}

impl Default for ControllerLimits<'_> {
    fn default() -> Self {
        Self {
            issue_cycles: 1,
            gap_cycles: 1,
            samples_per_cycle: [1, 1],
            sample_granule: 1,
            waveform_samples: None,
            max_frequencies_per_line: None,
            max_events: None,
            detector_recovery_cycles: 0,
            feedback_latency_cycles: 0,
            shared_waveform_memory: false,
            supports_scaling: true,
            synthesizes_hold: false,
            supports_answer_timeouts: true,
            resolve: true,
            detectors: &[],
            detector_delays: &[],
            synthesized_shapes: &[],
            timeout_functions: &[],
        }
    }
}

/// Diagnostics from checking a scheduled program against a controller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ControllerLimitReport {
    pub violations: Vec<String>,
    pub unresolved: Vec<String>,
    pub needs_summary: bool,
}

#[derive(Debug)]
struct PulseMemory {
    max_pulses: i64,
    clock_ratio: [i64; 2],
    runs_loops: bool,
}

#[derive(Debug)]
struct TargetControllerMemory {
    name: String,
    waveform_and_tones: Option<ControllerLimits<'static>>,
    pulse_memory: Option<PulseMemory>,
}

#[derive(Debug)]
pub(crate) struct TargetMemoryLimits {
    controllers: Vec<TargetControllerMemory>,
    owners: BTreeMap<(bool, i64), usize>,
}

fn ratio(row: &serde_json::Value) -> Option<[i64; 2]> {
    match row.as_array() {
        Some(ratio) => Some([ratio.first()?.as_i64()?, ratio.get(1)?.as_i64()?]),
        None => Some([1, 1]),
    }
}

impl TargetMemoryLimits {
    pub(crate) fn for_target(target: &Target) -> Option<Self> {
        let control = target.export_control_system();
        let controllers = control["controllers"]
            .as_array()?
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let limits = &row["limits"];
                let waveform_samples = limits["waveform_memory_samples"].as_i64();
                let max_frequencies_per_line = limits["max_frequencies_per_line"].as_i64();
                let waveform_and_tones =
                    if waveform_samples.is_some() || max_frequencies_per_line.is_some() {
                        ratio(&row["sample_rate"]).map(|samples_per_cycle| ControllerLimits {
                            samples_per_cycle,
                            waveform_samples,
                            max_frequencies_per_line,
                            shared_waveform_memory: limits["waveform_memory"] == "shared",
                            ..ControllerLimits::default()
                        })
                    } else {
                        None
                    };
                let pulse_memory = limits["max_pulses"].as_i64().and_then(|max_pulses| {
                    Some(PulseMemory {
                        max_pulses,
                        clock_ratio: ratio(&row["clock_ratio"])?,
                        runs_loops: limits["supports"]
                            .as_array()
                            .is_none_or(|caps| caps.iter().any(|cap| cap == "loop")),
                    })
                });
                let name = row["name"]
                    .as_str()
                    .map_or_else(|| format!("controllers[{index}]"), str::to_owned);
                TargetControllerMemory {
                    name,
                    waveform_and_tones,
                    pulse_memory,
                }
            })
            .collect::<Vec<_>>();
        if controllers
            .iter()
            .all(|row| row.waveform_and_tones.is_none() && row.pulse_memory.is_none())
        {
            return None;
        }

        let owners = control["line_owners"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| {
                let readout = match row["role"].as_str()? {
                    "drive" => false,
                    "readout" => true,
                    _ => return None,
                };
                let carrier = row["qudit"].as_i64()?;
                let owner = usize::try_from(row["controller"].as_i64()?).ok()?;
                Some(((readout, carrier), owner))
            })
            .collect();
        Some(Self {
            controllers,
            owners,
        })
    }

    fn waveform_owner(&self, module: &Module) -> Result<Option<usize>, Error> {
        if self.controllers.len() == 1 {
            return Ok(Some(0));
        }
        // The waveform and oscillator check takes one controller's limits.
        let mut owner = None;
        for line in module.timing()?.lines {
            let readout = match line.role.as_str() {
                "drive" => false,
                "readout" => true,
                _ => return Ok(None),
            };
            let Some(line_owner) = line.qudit.and_then(|id| self.owners.get(&(readout, id))) else {
                return Ok(None);
            };
            if owner.is_some_and(|owner| owner != *line_owner) {
                return Ok(None);
            }
            owner = Some(*line_owner);
        }
        Ok(owner)
    }

    pub(crate) fn check(&self, module: &Module) -> Result<(), Error> {
        let waveform_owner = if self
            .controllers
            .iter()
            .any(|row| row.waveform_and_tones.is_some())
        {
            self.waveform_owner(module)?
        } else {
            None
        };
        let mut violations = Vec::new();
        for (index, controller) in self.controllers.iter().enumerate() {
            let prefix = |message| format!("{}: {message}", controller.name);
            if let Some(limit) = &controller.pulse_memory {
                let lines = self
                    .owners
                    .iter()
                    .filter(|&(_, &owner)| self.controllers.len() > 1 && owner == index)
                    .map(|(&(readout, qudit), _)| sys::cqp_pulse_memory_line {
                        qudit,
                        readout: u8::from(readout),
                    })
                    .collect::<Vec<_>>();
                if self.controllers.len() == 1 || !lines.is_empty() {
                    violations.extend(
                        module
                            .check_pulse_memory(limit, &lines)?
                            .violations
                            .into_iter()
                            .map(prefix),
                    );
                }
            }
            if Some(index) == waveform_owner
                && let Some(limits) = &controller.waveform_and_tones
            {
                violations.extend(
                    module
                        .check_controller(limits)?
                        .violations
                        .into_iter()
                        .map(prefix),
                );
            }
        }
        if violations.is_empty() {
            Ok(())
        } else {
            Err(Error::ControllerLimit { violations })
        }
    }
}

fn detector_values(entries: &[(i64, i64)]) -> Vec<sys::cqp_qudit_limit> {
    entries
        .iter()
        .map(|&(qudit, value)| sys::cqp_qudit_limit { qudit, value })
        .collect()
}

impl Module {
    /// Check the scheduled module against the given controller's limits.
    pub fn check_controller(
        &self,
        limits: &ControllerLimits<'_>,
    ) -> Result<ControllerLimitReport, Error> {
        let detectors = detector_values(limits.detectors);
        let delays = detector_values(limits.detector_delays);
        let shapes = limits
            .synthesized_shapes
            .iter()
            .map(|shape| c_string(shape, "shape"))
            .collect::<Result<Vec<_>, _>>()?;
        let timeouts = limits
            .timeout_functions
            .iter()
            .map(|name| c_string(name, "timeout function"))
            .collect::<Result<Vec<_>, _>>()?;
        let shapes = string_pointers(&shapes);
        let timeouts = string_pointers(&timeouts);
        let shared = u32::from(limits.shared_waveform_memory) * sys::CQP_LIMIT_SHARED_MEMORY;
        let scaling = u32::from(!limits.supports_scaling) * sys::CQP_LIMIT_NO_SCALING;
        let hold = u32::from(limits.synthesizes_hold) * sys::CQP_LIMIT_SYNTHESIZES_HOLD;
        let timeout =
            u32::from(!limits.supports_answer_timeouts) * sys::CQP_LIMIT_NO_ANSWER_TIMEOUTS;
        let resolve = u32::from(limits.resolve) * sys::CQP_LIMIT_RESOLVE;
        let raw = sys::cqp_controller_limits {
            size: mem::size_of::<sys::cqp_controller_limits>(),
            issue_cycles: limits.issue_cycles,
            gap_cycles: limits.gap_cycles,
            samples_num: limits.samples_per_cycle[0],
            samples_den: limits.samples_per_cycle[1],
            granule: limits.sample_granule,
            waveform_samples: limits.waveform_samples.unwrap_or(-1),
            max_frequencies_per_line: limits.max_frequencies_per_line.unwrap_or(-1),
            max_events: limits.max_events.unwrap_or(-1),
            detector_recovery_cycles: limits.detector_recovery_cycles,
            feedback_latency_cycles: limits.feedback_latency_cycles,
            flags: shared | scaling | hold | timeout | resolve,
            detectors: detectors.as_ptr(),
            detector_count: detectors.len(),
            detector_late: delays.as_ptr(),
            detector_late_count: delays.len(),
            synthesized: shapes.as_ptr(),
            synthesized_count: shapes.len(),
            timeout_functions: timeouts.as_ptr(),
            timeout_function_count: timeouts.len(),
        };
        let mut out = empty_limit_result();
        // SAFETY: The handle, input record and every borrowed pointer stay
        // live through the call. `out` is writable with its size set.
        let status = unsafe { sys::cqp_module_controller_check(self.raw.as_ptr(), &raw, &mut out) };
        read_limit_result(out, status)
    }

    fn check_pulse_memory(
        &self,
        limit: &PulseMemory,
        lines: &[sys::cqp_pulse_memory_line],
    ) -> Result<ControllerLimitReport, Error> {
        let input = sys::cqp_pulse_memory_limits {
            size: mem::size_of::<sys::cqp_pulse_memory_limits>(),
            max_pulses: limit.max_pulses,
            clock_num: limit.clock_ratio[0],
            clock_den: limit.clock_ratio[1],
            runs_loops: u8::from(limit.runs_loops),
            lines: if lines.is_empty() {
                ptr::null()
            } else {
                lines.as_ptr()
            },
            line_count: lines.len(),
        };
        let mut out = empty_limit_result();
        // SAFETY: The module, input and borrowed lines are live for the
        // call. The output is writable with its size set.
        let status =
            unsafe { sys::cqp_module_check_pulse_memory(self.raw.as_ptr(), &input, &mut out) };
        read_limit_result(out, status)
    }
}

fn empty_limit_result() -> sys::cqp_controller_limit_result {
    sys::cqp_controller_limit_result {
        size: mem::size_of::<sys::cqp_controller_limit_result>(),
        violation_count: 0,
        unresolved_count: 0,
        needs_summary: 0,
        messages: sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        },
    }
}

fn read_limit_result(
    out: sys::cqp_controller_limit_result,
    status: sys::cqp_status,
) -> Result<ControllerLimitReport, Error> {
    let buffer = Buffer(out.messages);
    check_status(status)?;
    let invalid = |reason| Error::InvalidNativeOutput {
        operation: "check controller limits",
        reason,
    };
    let text = str::from_utf8(buffer.bytes()?).map_err(|_| invalid("diagnostics are not UTF-8"))?;
    if !text.is_empty() && !text.ends_with('\0') {
        return Err(invalid("unterminated diagnostic"));
    }
    let mut messages = text
        .split_terminator('\0')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if out.violation_count.checked_add(out.unresolved_count) != Some(messages.len()) {
        return Err(invalid("diagnostic count does not match the buffer"));
    }
    let unresolved = messages.split_off(out.violation_count);
    Ok(ControllerLimitReport {
        violations: messages,
        unresolved,
        needs_summary: out.needs_summary != 0,
    })
}
