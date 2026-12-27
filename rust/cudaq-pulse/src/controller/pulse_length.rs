// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::{Error, Event, EventKind, EventLayout, EventTable, Module, ReadOptions, Scheduled};

/// Drive and readout pulses shorter than a controller's minimum duration.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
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
    /// The controller for an automatic check with more than one controller.
    pub controller: Option<String>,
    /// Line index in the schedule.
    pub line: i64,
    /// Number of violating pulse executions on this line.
    pub count: u64,
    /// Shortest violating pulse duration in the clock used by the check.
    pub shortest_cycles: u64,
    /// Required minimum duration in the clock used by the check.
    pub minimum_cycles: u64,
    /// Earliest violation start in the clock used by the check.
    pub first_cycle: i64,
}

/// Count drives and readout pulses shorter than `minimum_cycles`.
///
/// Both the bound and the returned times use program cycles. The report reads
/// retained loops once for the counts and emits up to `diagnostic_limit`
/// individual diagnostics. Pass zero to request only the counts. The schedule
/// must have concrete pulse timing and constant loop trips. Placed pulse
/// definitions are expanded on a copy for the check.
///
/// # Errors
///
/// Returns an error when the schedule timing cannot be read or represented.
pub fn minimum_pulse_report(
    scheduled: &Scheduled,
    minimum_cycles: u64,
    diagnostic_limit: usize,
) -> Result<MinimumPulseReport, Error> {
    if minimum_cycles == 0 {
        return Ok(MinimumPulseReport::default());
    }
    check_pulse_lengths(
        &scheduled.minimum_pulse_events()?,
        diagnostic_limit,
        |_, _| {
            Some(MinimumPulseLimit {
                cycles: minimum_cycles,
                clock_ratio: [1, 1],
                controller: None,
            })
        },
    )
}

/// Copy just the drive and readout timing, expanding calls without changing
/// the scheduled module that the caller will use.
pub(crate) fn minimum_pulse_events(module: &Module) -> Result<EventTable, Error> {
    let projected = module.without_coupling_lines()?;
    let events = projected.as_ref().unwrap_or(module).events(-1)?;
    if events.layout != EventLayout::Calls {
        return Ok(events);
    }
    let expanded = match projected {
        Some(copy) => copy,
        None => Module::read(&module.serialize()?, &ReadOptions::default())?,
    };
    expanded.run_passes(&["pulse-expand-calls"])?;
    expanded.events(-1)
}

#[derive(Clone, Copy)]
pub(crate) struct MinimumPulseLimit<'a> {
    pub cycles: u64,
    pub clock_ratio: [i64; 2],
    pub controller: Option<&'a str>,
}

pub(crate) fn check_pulse_lengths<'a>(
    events: &EventTable,
    diagnostic_limit: usize,
    limit: impl Fn(bool, i64) -> Option<MinimumPulseLimit<'a>>,
) -> Result<MinimumPulseReport, Error> {
    let mut report = MinimumPulseReport::default();
    let mut check = LengthCheck {
        events: events.root_events(),
        limit: &limit,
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

struct LengthCheck<'a, 'controller> {
    events: &'a [Event],
    limit: &'a dyn Fn(bool, i64) -> Option<MinimumPulseLimit<'controller>>,
    exceeded: BTreeMap<i64, MinimumPulseViolation>,
}

struct ShortPulse<'a> {
    kind: &'a str,
    line: i64,
    qudit: i64,
    cycle: i64,
    length: u64,
    minimum: u64,
    controller: Option<String>,
    clock_ratio: [i64; 2],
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

impl<'a> LengthCheck<'a, '_> {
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
                    let qudit = qudit.ok_or(Error::UnsupportedControllerReport(
                        "minimum-pulse report requires a bound qudit",
                    ))?;
                    if let Some(limit) = (self.limit)(kind == "readout", qudit) {
                        let duration =
                            duration_cycles.ok_or(Error::UnsupportedControllerReport(
                                "minimum-pulse report requires a concrete duration",
                            ))?;
                        let length = u64::try_from(own_cycles(duration, limit.clock_ratio)?)
                            .map_err(|_| Error::InvalidNativeOutput {
                                operation: "read minimum-pulse report",
                                reason: "negative pulse duration",
                            })?;
                        if length < limit.cycles {
                            let cycle =
                                event
                                    .start_cycles
                                    .ok_or(Error::UnsupportedControllerReport(
                                        "minimum-pulse report requires a concrete start",
                                    ))?;
                            let first_cycle = own_cycles(cycle, limit.clock_ratio)?;
                            let row = self.exceeded.entry(*line).or_insert_with(|| {
                                MinimumPulseViolation {
                                    controller: limit.controller.map(str::to_owned),
                                    line: *line,
                                    count: 0,
                                    shortest_cycles: length,
                                    minimum_cycles: limit.cycles,
                                    first_cycle,
                                }
                            });
                            let count = count.ok_or(Error::UnsupportedControllerReport(
                                "violation count exceeds the supported range",
                            ))?;
                            row.count = add_count(row.count, count)?;
                            row.shortest_cycles = row.shortest_cycles.min(length);
                            row.first_cycle = row.first_cycle.min(first_cycle);
                            violations.push(Violations::Pulse(ShortPulse {
                                kind,
                                line: *line,
                                qudit,
                                cycle,
                                length,
                                minimum: limit.cycles,
                                controller: limit.controller.map(str::to_owned),
                                clock_ratio: limit.clock_ratio,
                                shifts: &event.shifts,
                            }));
                        }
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
                let prefix = pulse
                    .controller
                    .as_ref()
                    .map_or_else(String::new, |controller| format!("{controller}: "));
                output.push(format!(
                    "{prefix}line {line} ({kind} of qudit {qudit}): the {kind} at {at} lasts {length} \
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
        own_cycles(at, self.clock_ratio)
    }
}

fn own_cycles(cycles: i64, [numerator, denominator]: [i64; 2]) -> Result<i64, Error> {
    if numerator <= 0 || denominator <= 0 {
        return Err(Error::UnsupportedControllerReport(
            "minimum-pulse report requires a positive controller clock ratio",
        ));
    }
    let product = i128::from(cycles) * i128::from(numerator);
    let denominator = i128::from(denominator);
    let rounded =
        product.div_euclid(denominator) + i128::from(product.rem_euclid(denominator) != 0);
    i64::try_from(rounded).map_err(|_| {
        Error::UnsupportedControllerReport("controller cycle overflows the supported range")
    })
}
