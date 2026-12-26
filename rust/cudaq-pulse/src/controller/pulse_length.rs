// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::{Error, Event, EventKind, Scheduled};

/// Drive and readout pulses shorter than a controller's minimum duration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MinimumPulseReport {
    /// Number of violations, counting each execution of a rolled loop.
    pub violation_count: u64,
    /// One entry per offending schedule line, ordered by line number.
    pub exceeded: Vec<MinimumPulseViolation>,
    /// A bounded prefix of the diagnostics in schedule traversal order.
    pub diagnostics: Vec<String>,
}

/// The minimum-pulse violations on one schedule line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MinimumPulseViolation {
    pub line: i64,
    pub count: u64,
    pub shortest_cycles: u64,
    pub minimum_cycles: u64,
    pub first_cycle: i64,
}

/// Count drives and readout pulses shorter than `minimum_cycles`.
///
/// Both the bound and the returned times use program cycles. The report reads
/// retained loops once for the counts and emits up to `diagnostic_limit`
/// individual diagnostics. Pass zero to request only the counts. The schedule
/// must have concrete pulse timing and constant loop trips. Pulse definitions
/// must be inlined before checking.
///
/// # Errors
///
/// Returns an error when the schedule timing cannot be read or represented.
pub fn minimum_pulse_report(
    scheduled: &Scheduled,
    minimum_cycles: u64,
    diagnostic_limit: usize,
) -> Result<MinimumPulseReport, Error> {
    let mut report = MinimumPulseReport {
        violation_count: 0,
        exceeded: Vec::new(),
        diagnostics: Vec::new(),
    };
    if minimum_cycles == 0 {
        return Ok(report);
    }
    let events = scheduled.events(-1)?;
    let mut check = LengthCheck {
        events: events.root_events(),
        minimum_cycles,
        exceeded: BTreeMap::new(),
    };
    let violations = check.collect(0, check.events.len(), Some(1))?;
    for violation in check.exceeded.into_values() {
        report.violation_count = add_count(report.violation_count, violation.count)?;
        report.exceeded.push(violation);
    }
    if diagnostic_limit != 0 {
        write_samples(
            &violations,
            &mut Vec::new(),
            diagnostic_limit,
            &mut report.diagnostics,
        )?;
    }
    Ok(report)
}

struct LengthCheck<'a> {
    events: &'a [Event],
    minimum_cycles: u64,
    exceeded: BTreeMap<i64, MinimumPulseViolation>,
}

struct ShortPulse<'a> {
    kind: &'a str,
    line: i64,
    qudit: i64,
    cycle: i64,
    length: u64,
    minimum: u64,
    shifts: &'a [Option<i64>],
}

enum Violations<'a> {
    Pulse(ShortPulse<'a>),
    Loop {
        trips: i64,
        body: Vec<Violations<'a>>,
    },
}

fn add_count(left: u64, right: u64) -> Result<u64, Error> {
    left.checked_add(right)
        .ok_or(Error::UnsupportedControllerReport(
            "violation count exceeds the supported range",
        ))
}

impl<'a> LengthCheck<'a> {
    fn collect(
        &mut self,
        mut index: usize,
        end: usize,
        count: Option<u64>,
    ) -> Result<Vec<Violations<'a>>, Error> {
        let mut violations = Vec::new();
        while index < end {
            let event = &self.events[index];
            if event.subtree_end > end {
                return Err(Error::InvalidNativeOutput {
                    operation: "read minimum-pulse report",
                    reason: "loop body extends outside its enclosing schedule",
                });
            }
            match &event.kind {
                EventKind::Loop { trips } => {
                    if *trips <= 0 {
                        return Err(Error::UnsupportedControllerReport(
                            "minimum-pulse report requires a known loop trip count",
                        ));
                    }
                    let repeated = count.and_then(|count| count.checked_mul(*trips as u64));
                    let trips = *trips;
                    let body = self.collect(index + 1, event.subtree_end, repeated)?;
                    if !body.is_empty() {
                        violations.push(Violations::Loop { trips, body });
                    }
                }
                EventKind::Call { .. } => {
                    return Err(Error::UnsupportedControllerReport(
                        "minimum-pulse report requires inlined pulse definitions",
                    ));
                }
                EventKind::Timed {
                    kind,
                    line,
                    qudit,
                    duration_cycles,
                } if matches!(kind.as_str(), "drive" | "readout") => {
                    let length = duration_cycles
                        .and_then(|cycles| u64::try_from(cycles).ok())
                        .ok_or(Error::UnsupportedControllerReport(
                            "minimum-pulse report requires a concrete duration",
                        ))?;
                    if length < self.minimum_cycles {
                        let (Some(qudit), Some(cycle)) = (qudit, event.start_cycles) else {
                            return Err(Error::UnsupportedControllerReport(
                                "minimum-pulse report requires a bound qudit and concrete start",
                            ));
                        };
                        let row = self.exceeded.entry(*line).or_insert(MinimumPulseViolation {
                            line: *line,
                            count: 0,
                            shortest_cycles: length,
                            minimum_cycles: self.minimum_cycles,
                            first_cycle: cycle,
                        });
                        let count = count.ok_or(Error::UnsupportedControllerReport(
                            "violation count exceeds the supported range",
                        ))?;
                        row.count = add_count(row.count, count)?;
                        row.shortest_cycles = row.shortest_cycles.min(length);
                        row.first_cycle = row.first_cycle.min(cycle);
                        violations.push(Violations::Pulse(ShortPulse {
                            kind,
                            line: *line,
                            qudit: *qudit,
                            cycle,
                            length,
                            minimum: self.minimum_cycles,
                            shifts: &event.shifts,
                        }));
                    }
                }
                EventKind::Timed { .. } => {}
            }
            index = event.subtree_end;
        }
        Ok(violations)
    }
}

fn write_samples(
    violations: &[Violations<'_>],
    rounds: &mut Vec<i64>,
    limit: usize,
    output: &mut Vec<String>,
) -> Result<(), Error> {
    for violation in violations {
        if output.len() == limit {
            break;
        }
        match violation {
            Violations::Pulse(pulse) => {
                let at = pulse.at_rounds(rounds)?;
                let ShortPulse {
                    kind,
                    line,
                    qudit,
                    length,
                    minimum,
                    ..
                } = pulse;
                output.push(format!(
                    "line {line} ({kind} of qudit {qudit}): the {kind} at {at} lasts {length} \
                     cycles; the controller plays none shorter than {minimum} \
                     (Controller.min_pulse_cycles)"
                ));
            }
            Violations::Loop { trips, body } => {
                for round in 0..*trips {
                    if output.len() == limit {
                        break;
                    }
                    rounds.push(round);
                    write_samples(body, rounds, limit, output)?;
                    rounds.pop();
                }
            }
        }
    }
    Ok(())
}

impl ShortPulse<'_> {
    fn at_rounds(&self, rounds: &[i64]) -> Result<i64, Error> {
        if rounds.len() != self.shifts.len() {
            return Err(Error::InvalidNativeOutput {
                operation: "read minimum-pulse report",
                reason: "invalid loop shift count",
            });
        }
        let mut at = self.cycle;
        for (&round, &shift) in rounds.iter().zip(self.shifts) {
            if round == 0 {
                continue;
            }
            at = shift
                .and_then(|shift| shift.checked_mul(round))
                .and_then(|shift| at.checked_add(shift))
                .ok_or(Error::UnsupportedControllerReport(
                    "minimum-pulse report requires concrete loop shifts",
                ))?;
        }
        Ok(at)
    }
}
