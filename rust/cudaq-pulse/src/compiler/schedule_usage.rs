// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use serde_json::Value;

use super::{Scheduled, check_schedule};
use crate::{
    Detail, Error, ErrorKind, LineRole, Pulse, PulseKind, SiteKind, SiteLineRole,
    export::shape_key, module::TargetControllerLimits,
};

/// Resource usage on a concrete, fixed, flat drive and readout schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatScheduleUsage {
    /// Duration of the placed schedule in program clock cycles.
    pub duration_cycles: i64,
    /// Program clock frequency in GHz.
    pub clock_ghz: f64,
    /// Number of pulses in the schedule.
    pub pulses: usize,
    /// Simultaneous drive use and the target's drive limit.
    pub drive: LaneUsage,
    /// Simultaneous readout use and the target's readout limit.
    pub readout: LaneUsage,
    /// Lines in physical qudit and role order, with their original indices.
    pub lines: Vec<LineUsage>,
    /// Diagnostics from the controller checks, which can cap verbose output.
    pub controller_violations: Vec<String>,
    controller_violation_count: u64,
}

impl FlatScheduleUsage {
    /// Number of native controller diagnostics and exceeded lane limits.
    pub fn violation_count(&self) -> u64 {
        self.controller_violation_count
            + u64::from(self.drive.first_violation_cycle.is_some())
            + u64::from(self.readout.first_violation_cycle.is_some())
    }
}

/// Simultaneous use against the lane limit explicitly declared in the target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaneUsage {
    /// Peak number of simultaneous pulses for this role.
    pub peak: i64,
    /// Declared concurrency limit, when specified.
    pub most: Option<i64>,
    /// First cycle that exceeds the declared limit, before line delays.
    pub first_violation_cycle: Option<i64>,
}

/// Usage of one drive or readout line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LineUsage {
    /// Line index in the scheduled module.
    pub line: usize,
    /// Drive or readout role.
    pub role: LineRole,
    /// Physical carrier ID served by the line.
    pub qudit: i64,
    /// Owner's index in target controller order, when resolved.
    pub controller: Option<usize>,
    /// Number of pulses on the line.
    pub pulses: usize,
    /// Sum of pulse durations in program cycles.
    pub busy_cycles: i64,
    /// Schedule duration minus summed pulse durations, in program cycles.
    pub idle_cycles: i64,
    /// Number of distinct pulse frequencies on the line.
    pub tones: usize,
    /// Sample storage used by distinct waveform shapes and lengths.
    pub waveform_samples: u64,
}

const UNSUPPORTED: Error = Error::UnsupportedControllerReport(
    "flat schedule usage requires fixed drive and readout timing without loops, branches, or calls",
);

const OVERFLOW: Error =
    Error::UnsupportedControllerReport("the flat schedule usage counts exceed the supported range");

impl Scheduled {
    /// Measure the placed schedule and check its declared controller and lane limits.
    ///
    /// To inspect a placement that controller checks would refuse, compile with
    /// `CompileOptions::check_program_limits` disabled before lowering.
    pub fn flat_usage(&self) -> Result<FlatScheduleUsage, Error> {
        let sites = self.module.site_tree()?;
        if sites
            .sites
            .iter()
            .any(|site| site.variable || !matches!(site.kind, SiteKind::Timed | SiteKind::Sync(_)))
            || sites
                .lines
                .iter()
                .any(|line| !matches!(line.role, SiteLineRole::Drive | SiteLineRole::Readout))
        {
            return Err(UNSUPPORTED);
        }
        let timing = self.timing()?;
        if !timing.exact() || !timing.reserved.is_empty() {
            return Err(UNSUPPORTED);
        }

        let detail = self.detail()?;
        let duration_cycles = self.duration_cycles()?;
        let target = self.target();
        let control = target.export_control_system();
        let mut pulses_by_line = vec![Vec::new(); detail.lines.len()];
        for pulse in &detail.pulses {
            if pulse.kind == PulseKind::Probe {
                return Err(UNSUPPORTED);
            }
            let line = pulse.line.ok_or(UNSUPPORTED)?;
            pulses_by_line[line].push(pulse);
        }

        let mut lines = Vec::with_capacity(detail.lines.len());
        let mut drive_edges = Vec::new();
        let mut readout_edges = Vec::new();
        for (line, pulses) in pulses_by_line.iter().enumerate() {
            let entry = &detail.lines[line];
            let qudit = entry.qudit.ok_or(UNSUPPORTED)?;
            let (role, edges) = match entry.role.as_str() {
                "drive" => (LineRole::Drive, &mut drive_edges),
                "readout" => (LineRole::Readout, &mut readout_edges),
                _ => return Err(UNSUPPORTED),
            };
            let controller = line_controller(control, &entry.role, qudit);
            let [num, den] = controller.map_or([1, 1], |owner| {
                let rate = &control["controllers"][owner]["samples_per_controller_cycle"];
                [rate[0].as_u64().unwrap_or(1), rate[1].as_u64().unwrap_or(1)]
            });
            let delay = target
                .native_control()
                .line_delay_cycles(role == LineRole::Readout, qudit);
            let mut busy_cycles = 0_i64;
            for pulse in pulses {
                let start = pulse.start_cycles.ok_or(UNSUPPORTED)?;
                let length = pulse.duration_cycles.ok_or(UNSUPPORTED)?;
                let start = start.checked_sub(delay).ok_or(OVERFLOW)?;
                let end = start.checked_add(length).ok_or(OVERFLOW)?;
                busy_cycles = busy_cycles.checked_add(length).ok_or(OVERFLOW)?;
                if end > start {
                    edges.extend([(start, 1), (end, -1)]);
                }
            }
            let tones: BTreeSet<_> = pulses
                .iter()
                .filter_map(|pulse| pulse.frequency_hz)
                .map(|hz| if hz == 0.0 { 0 } else { hz.to_bits() })
                .collect();
            lines.push(LineUsage {
                line,
                role,
                qudit,
                controller,
                pulses: pulses.len(),
                busy_cycles,
                idle_cycles: duration_cycles.checked_sub(busy_cycles).ok_or(OVERFLOW)?,
                tones: tones.len(),
                waveform_samples: waveform_samples(&detail, pulses, num, den)?,
            });
        }
        lines.sort_by_key(|row| (row.qudit, row.role));
        let limits = TargetControllerLimits::for_target(target);
        let (controller_violations, controller_violation_count) =
            match check_schedule(&self.module, self.schedule.readout_latency, limits.as_ref()) {
                Ok(()) => (Vec::new(), 0),
                Err(Error::ControllerLimit { violations }) => {
                    let count = violations.len() as u64;
                    (violations, count)
                }
                Err(Error::SummarizedControllerLimit {
                    mut violations,
                    minimum_pulses,
                }) => {
                    let count = violations.len() as u64 + minimum_pulses.violation_count;
                    violations.extend(minimum_pulses.diagnostics);
                    (violations, count)
                }
                Err(error) if error.kind() == ErrorKind::ControllerLimit => {
                    (vec![error.to_string()], 1)
                }
                Err(error) => return Err(error),
            };
        Ok(FlatScheduleUsage {
            duration_cycles,
            clock_ghz: detail.clock_ghz,
            pulses: detail.pulses.len(),
            drive: lane_usage(drive_edges, control["max_concurrent_drives"].as_i64()),
            readout: lane_usage(readout_edges, control["max_concurrent_readouts"].as_i64()),
            lines,
            controller_violations,
            controller_violation_count,
        })
    }
}

fn line_controller(control: &Value, role: &str, qudit: i64) -> Option<usize> {
    let controllers = control["controllers"].as_array()?;
    if controllers.len() == 1 {
        return Some(0);
    }
    let row = control["line_owners"]
        .as_array()?
        .iter()
        .find(|row| row["qudit"].as_i64() == Some(qudit) && row["role"].as_str() == Some(role))?;
    usize::try_from(row["controller"].as_u64()?)
        .ok()
        .filter(|&index| index < controllers.len())
}

fn lane_usage(mut edges: Vec<(i64, i64)>, most: Option<i64>) -> LaneUsage {
    edges.sort_unstable();
    let mut lane = LaneUsage {
        peak: 0,
        most,
        first_violation_cycle: None,
    };
    let mut active = 0;
    // Sum all changes at a cycle so a finished pulse releases its lane
    // before any pulse starting on that cycle contributes to the peak.
    for endpoints in edges.chunk_by(|a, b| a.0 == b.0) {
        active += endpoints.iter().map(|&(_, delta)| delta).sum::<i64>();
        lane.peak = lane.peak.max(active);
        if most.is_some_and(|bound| active > bound) {
            lane.first_violation_cycle.get_or_insert(endpoints[0].0);
        }
    }
    lane
}

fn waveform_samples(detail: &Detail, pulses: &[&Pulse], num: u64, den: u64) -> Result<u64, Error> {
    let mut shapes = Vec::new();
    let mut total = 0_u64;
    for pulse in pulses {
        let length = pulse.duration_cycles.ok_or(UNSUPPORTED)?;
        if let Some(shape) = shape_key(pulse.waveform.and_then(|index| detail.waveform(index))) {
            let entry = (shape, length);
            if shapes.contains(&entry) {
                continue;
            }
            shapes.push(entry);
        }
        let length = u64::try_from(length).map_err(|_| UNSUPPORTED)?;
        if den == 0 {
            return Err(UNSUPPORTED);
        }
        let samples = (u128::from(length) * u128::from(num)).div_ceil(u128::from(den));
        let samples = u64::try_from(samples).map_err(|_| OVERFLOW)?;
        total = total.checked_add(samples).ok_or(OVERFLOW)?;
    }
    Ok(total)
}
