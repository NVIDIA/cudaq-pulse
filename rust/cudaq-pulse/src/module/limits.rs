// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, mem, ptr, str};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, c_string, check_status, string_pointers};
use crate::{
    Error, Target,
    controller::{
        MinimumPulseLimit, WaveformMemoryScope, acquisition::AcquisitionTiming,
        check_pulse_lengths, minimum_pulse_events,
    },
};

mod coupling;
mod drive;
use coupling::CouplingVoltage;
use drive::{ControllerFrequencyOffset, ControllerSlew, diagnostic_line};

/// Limits of a controller, in program cycles unless otherwise specified.
#[derive(Clone, Copy, Debug)]
pub struct ControllerLimits<'a> {
    /// The permitted start-to-start distance for consecutive pulses on a line
    /// when their separation is below `gap_cycles`.
    pub issue_cycles: i64,
    /// Minimum start-to-start distance outside the exact `issue_cycles` case.
    pub gap_cycles: i64,
    /// Ratio of controller waveform samples to program cycles.
    pub samples_per_cycle: [i64; 2],
    /// Waveform memory allocation unit in samples.
    pub sample_granule: i64,
    /// Maximum stored waveform samples per memory bank. `None` leaves it unbounded.
    pub waveform_samples: Option<i64>,
    /// Maximum distinct tone frequencies on each line, if limited.
    pub max_frequencies_per_line: Option<i64>,
    /// Maximum scheduled pulse occurrences, counting loop repetitions, if limited.
    pub max_events: Option<i64>,
    /// Maximum envelope magnitude on a drive or readout line.
    pub max_amplitude: Option<f64>,
    /// Minimum recovery time between acquisition windows on the same detector.
    pub detector_recovery_cycles: i64,
    /// Delay from the end of a readout or acquisition window to a dependent pulse.
    pub feedback_latency_cycles: i64,
    /// Whether all lines draw from a single waveform memory bank.
    pub shared_waveform_memory: bool,
    /// Whether one stored waveform shape can be reused at different amplitudes.
    pub supports_scaling: bool,
    /// Whether the controller synthesizes constant holds without waveform memory.
    pub synthesizes_hold: bool,
    /// Whether the controller can stop waiting for a classical answer at a timeout.
    pub supports_answer_timeouts: bool,
    /// Resolve mixed loop periods before reporting results.
    pub resolve: bool,
    /// Physical carrier and detector ID pairs.
    pub detectors: &'a [(i64, i64)],
    /// Physical carrier and extra detector latency pairs.
    pub detector_delays: &'a [(i64, i64)],
    /// Names of waveform shapes that the controller can synthesize without storage.
    pub synthesized_shapes: &'a [&'a str],
    /// Functions whose answer waits are treated as having timeouts.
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
            max_amplitude: None,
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

impl ControllerLimits<'_> {
    /// Which lines share the configured waveform memory limit.
    pub const fn waveform_memory_scope(&self) -> WaveformMemoryScope {
        if self.shared_waveform_memory {
            WaveformMemoryScope::Shared
        } else {
            WaveformMemoryScope::PerLine
        }
    }

    /// Apply a typed waveform memory scope to these controller limits.
    pub fn with_waveform_memory_scope(mut self, scope: WaveformMemoryScope) -> Self {
        self.shared_waveform_memory = scope == WaveformMemoryScope::Shared;
        self
    }
}

/// Diagnostics from checking a scheduled program against a controller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ControllerLimitReport {
    /// Limits that the schedule is known to exceed.
    pub violations: Vec<String>,
    /// Limits whose outcome depends on unresolved schedule values.
    pub unresolved: Vec<String>,
    /// Whether a loop with different line periods requires a summarizing walk.
    pub needs_summary: bool,
}

#[derive(Debug)]
struct PulseMemory {
    max_pulses: i64,
    clock_ratio: [i64; 2],
    runs_loops: bool,
}

#[derive(Debug)]
struct TargetControllerChecks {
    name: String,
    waveform_and_tones: Option<ControllerLimits<'static>>,
    pulse_memory: Option<PulseMemory>,
    min_pulse_cycles: Option<u64>,
    clock_ratio: [i64; 2],
    slew: Option<ControllerSlew>,
    frequency_offset: Option<ControllerFrequencyOffset>,
    detectors: Vec<(i64, i64)>,
    detector_recovery_cycles: i64,
}

#[derive(Debug)]
pub(crate) struct TargetControllerLimits {
    controllers: Vec<TargetControllerChecks>,
    owners: BTreeMap<(bool, i64), usize>,
    drive_frequencies_hz: Vec<f64>,
    coupling_voltage: Option<CouplingVoltage>,
    acquisition_timing: AcquisitionTiming,
    clock_ghz: f64,
}

fn ratio(row: &serde_json::Value) -> Option<[i64; 2]> {
    match row.as_array() {
        Some(ratio) => Some([ratio.first()?.as_i64()?, ratio.get(1)?.as_i64()?]),
        None => Some([1, 1]),
    }
}

impl TargetControllerLimits {
    pub(crate) fn for_target(target: &Target) -> Option<Self> {
        let control = target.export_control_system();
        let mut slew_line_places = BTreeMap::new();
        let mut frequency_line_places = BTreeMap::new();
        let controllers = control["controllers"].as_array()?;
        let coupling_voltage = CouplingVoltage::for_target(target, controllers);
        let has_slew = controllers.iter().any(ControllerSlew::is_configured);
        let has_frequency_offset = controllers
            .iter()
            .any(ControllerFrequencyOffset::is_configured);
        let controllers = controllers
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let limits = &row["limits"];
                let waveform_samples = limits["waveform_memory_samples"].as_i64();
                let max_frequencies_per_line = limits["max_frequencies_per_line"].as_i64();
                let max_amplitude = limits["max_amplitude"].as_f64();
                let waveform_and_tones = if waveform_samples.is_some()
                    || max_frequencies_per_line.is_some()
                    || max_amplitude.is_some()
                {
                    ratio(&row["sample_rate"]).map(|samples_per_cycle| {
                        let scope = WaveformMemoryScope::from_value(&limits["waveform_memory"])
                            .unwrap_or_default();
                        ControllerLimits {
                            samples_per_cycle,
                            waveform_samples,
                            max_frequencies_per_line,
                            max_amplitude,
                            ..ControllerLimits::default()
                        }
                        .with_waveform_memory_scope(scope)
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
                let min_pulse_cycles = limits["min_pulse_cycles"]
                    .as_u64()
                    .filter(|&cycles| cycles != 0);
                let name = row["name"]
                    .as_str()
                    .map_or_else(|| format!("controllers[{index}]"), str::to_owned);
                let clock_ratio = ratio(&row["clock_ratio"]).unwrap_or([1, 1]);
                // The native detector check measures time in program cycles.
                let detectors = if clock_ratio == [1, 1] {
                    let assigned = limits["detectors"]
                        .as_object()
                        .into_iter()
                        .flatten()
                        .filter_map(|(qudit, detector)| {
                            Some((qudit.parse().ok()?, detector.as_i64()?))
                        })
                        .collect::<Vec<_>>();
                    if assigned
                        .iter()
                        .any(|&(qudit, _)| target.acquisition_timing.has_return(qudit))
                    {
                        assigned
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                TargetControllerChecks {
                    name,
                    detectors,
                    detector_recovery_cycles: limits["detector_recovery_cycles"]
                        .as_i64()
                        .unwrap_or(0),
                    waveform_and_tones,
                    pulse_memory,
                    min_pulse_cycles,
                    clock_ratio,
                    slew: has_slew
                        .then(|| {
                            ControllerSlew::for_controller(
                                row,
                                target.clock_ghz(),
                                &mut slew_line_places,
                            )
                        })
                        .flatten(),
                    frequency_offset: has_frequency_offset
                        .then(|| {
                            ControllerFrequencyOffset::for_controller(
                                row,
                                &mut frequency_line_places,
                            )
                        })
                        .flatten(),
                }
            })
            .collect::<Vec<_>>();
        if coupling_voltage.is_none()
            && controllers.iter().all(|row| {
                row.waveform_and_tones.is_none()
                    && row.pulse_memory.is_none()
                    && row.min_pulse_cycles.is_none()
                    && row.slew.is_none()
                    && row.frequency_offset.is_none()
                    && row.detectors.is_empty()
            })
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
            coupling_voltage,
            acquisition_timing: target.acquisition_timing.clone(),
            clock_ghz: target.clock_ghz(),
            drive_frequencies_hz: if has_frequency_offset {
                target.qudit_frequencies_hz().to_vec()
            } else {
                Vec::new()
            },
        })
    }

    pub(crate) fn check(&self, module: &Module) -> Result<(), Error> {
        let mut violations = Vec::new();
        let single = self.controllers.len() == 1;
        for (index, controller) in self.controllers.iter().enumerate() {
            if !controller.detectors.is_empty() {
                let delays = self.acquisition_timing.detector_delays(
                    &controller.detectors,
                    &[],
                    self.clock_ghz,
                )?;
                let limits = ControllerLimits {
                    detectors: &controller.detectors,
                    detector_recovery_cycles: controller.detector_recovery_cycles,
                    detector_delays: &delays,
                    ..ControllerLimits::default()
                };
                violations.extend(module.check_controller(&limits)?.violations);
            }
            if controller.pulse_memory.is_none() && controller.waveform_and_tones.is_none() {
                continue;
            }
            let lines = self
                .owners
                .iter()
                .filter(|&(_, &owner)| !single && owner == index)
                .map(|(&(readout, qudit), _)| sys::cqp_pulse_memory_line {
                    qudit,
                    readout: u8::from(readout),
                })
                .collect::<Vec<_>>();
            if lines.is_empty() && !single {
                continue;
            }
            let prefix = |message| format!("{}: {message}", controller.name);
            if let Some(limit) = &controller.pulse_memory {
                violations.extend(
                    module
                        .check_pulse_memory(limit, &lines)?
                        .violations
                        .into_iter()
                        .map(prefix),
                );
            }
            if let Some(limits) = &controller.waveform_and_tones {
                violations.extend(
                    module
                        .controller_check(limits, Some(&lines))?
                        .violations
                        .into_iter()
                        .map(prefix),
                );
            }
        }
        let mut drive_violations = Vec::new();
        for controller in &self.controllers {
            let prefix = |message| {
                if single {
                    message
                } else {
                    format!("{}: {message}", controller.name)
                }
            };
            let mut messages = Vec::new();
            if let Some(slew) = &controller.slew {
                messages = slew.check(module)?.violations;
            }
            if let Some(offset) = &controller.frequency_offset {
                messages.extend(offset.check(module, &self.drive_frequencies_hz)?.violations);
            }
            for message in messages {
                drive_violations.push((diagnostic_line(&message)?, prefix(message)));
            }
        }
        drive_violations.sort_by_key(|(line, _)| *line);
        violations.extend(drive_violations.into_iter().map(|(_, message)| message));
        if let Some(coupling) = &self.coupling_voltage {
            violations.extend(coupling.check(module)?.violations);
        }
        if self
            .controllers
            .iter()
            .any(|controller| controller.min_pulse_cycles.is_some())
        {
            const DIAGNOSTIC_LIMIT: usize = 64;
            let events = minimum_pulse_events(module)?;
            let minimum_pulses =
                check_pulse_lengths(&events, DIAGNOSTIC_LIMIT, |readout, qudit| {
                    let index = if single {
                        0
                    } else {
                        *self.owners.get(&(readout, qudit))?
                    };
                    let controller = self.controllers.get(index)?;
                    Some(MinimumPulseLimit {
                        cycles: controller.min_pulse_cycles?,
                        clock_ratio: controller.clock_ratio,
                        controller: (!single).then_some(controller.name.as_str()),
                    })
                })?;
            if minimum_pulses.violation_count > DIAGNOSTIC_LIMIT as u64 {
                return Err(Error::SummarizedControllerLimit {
                    violations,
                    minimum_pulses,
                });
            }
            violations.extend(minimum_pulses.diagnostics);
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
        self.controller_check(limits, None)
    }

    fn controller_check(
        &self,
        limits: &ControllerLimits<'_>,
        memory_lines: Option<&[sys::cqp_pulse_memory_line]>,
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
        let shared = u32::from(limits.waveform_memory_scope() == WaveformMemoryScope::Shared)
            * sys::CQP_LIMIT_SHARED_MEMORY;
        let scaling = u32::from(!limits.supports_scaling) * sys::CQP_LIMIT_NO_SCALING;
        let hold = u32::from(limits.synthesizes_hold) * sys::CQP_LIMIT_SYNTHESIZES_HOLD;
        let timeout =
            u32::from(!limits.supports_answer_timeouts) * sys::CQP_LIMIT_NO_ANSWER_TIMEOUTS;
        let resolve = u32::from(limits.resolve) * sys::CQP_LIMIT_RESOLVE;
        let memory_only = u32::from(memory_lines.is_some()) * sys::CQP_LIMIT_MEMORY_ONLY;
        let amplitude = u32::from(limits.max_amplitude.is_some()) * sys::CQP_LIMIT_MAX_AMPLITUDE;
        let memory_lines = memory_lines.unwrap_or_default();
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
            flags: shared | scaling | hold | timeout | resolve | memory_only | amplitude,
            detectors: detectors.as_ptr(),
            detector_count: detectors.len(),
            detector_late: delays.as_ptr(),
            detector_late_count: delays.len(),
            synthesized: shapes.as_ptr(),
            synthesized_count: shapes.len(),
            timeout_functions: timeouts.as_ptr(),
            timeout_function_count: timeouts.len(),
            memory_lines: memory_lines.as_ptr(),
            memory_line_count: memory_lines.len(),
            max_amplitude: limits.max_amplitude.unwrap_or_default(),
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
