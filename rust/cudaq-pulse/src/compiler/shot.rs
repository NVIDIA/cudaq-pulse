// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use serde_json::Value;

use super::Scheduled;
use crate::{
    Error, EventKind, EventTable, Time, TimingBreak,
    controller::Shot,
    simulation::SystemReadout,
    system::QuantumSystem,
    target::{SimulationCarrierDefaults, SimulationInteractions, SimulationTransitionDecay},
    units::{limit_denominator, time_from_exact_nanoseconds, time_from_program_cycles},
};

/// Reset requested between successive shots.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ShotReset {
    /// The program performs its own reset.
    #[default]
    None,
    /// Give the device a fixed time to reset.
    Wait(Time),
    /// Wait for every used qudit's excited population to come within this
    /// fraction of its thermal population, starting fully excited.
    Relax {
        /// Allowed fraction of the initial excess excited population.
        residual: f64,
    },
}

/// Timing options for one shot of a concrete program.
#[derive(Clone, Debug, Default)]
pub struct ShotTimingOptions<'a> {
    /// Reset policy applied between shots.
    pub reset: ShotReset,
    /// Supply policies in target controller order. By default the policies
    /// come from the system used to construct the target.
    pub controller_shots: Option<&'a [Option<Shot>]>,
    /// Starts of already chosen program pieces, in cycles of the whole program.
    /// The first start is zero. The default uses one program.
    pub program_starts: Option<&'a [i64]>,
}

/// Exact parts of a bounded shot, including any rounding to a controller period.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShotTiming {
    /// Latest program or acquisition end, including the acquisition stop tail
    /// and any gaps between programs.
    pub program: Time,
    /// Reset requested by the caller.
    pub reset: Time,
    /// Resonator depletion time that extends beyond the requested reset.
    pub depletion: Time,
    /// Overhead of the controller that takes the longest to finish.
    pub overhead: Time,
    /// Result transfer time of the same controller.
    pub transfer: Time,
    /// Number of readout and acquisition results across the measured branches.
    pub readouts: u64,
    /// Common controller shot period, when declared.
    pub period: Option<Time>,
    /// Shot duration including placement, reset, and controller timing.
    pub total: Time,
}

#[derive(Clone, Debug)]
struct RelaxationQudit {
    label: String,
    t1_us: f64,
    simulation: SimulationCarrierDefaults,
    transition_decay: Option<SimulationTransitionDecay>,
    readout: Option<SystemReadout>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ShotHardware {
    shots: Vec<Option<Shot>>,
    owners: BTreeMap<i64, usize>,
    depletion_ns: Vec<f64>,
    relaxation: BTreeMap<i64, RelaxationQudit>,
    pub(crate) simulation_interactions: Option<SimulationInteractions>,
}

impl ShotHardware {
    pub(super) fn controller_shot(&self, index: usize) -> Option<&Shot> {
        self.shots.get(index)?.as_ref()
    }

    pub(crate) fn from_target(control: &Value, depletion_ns: &[f64]) -> Option<Self> {
        let count = control["controllers"].as_array().map_or(0, Vec::len);
        if count == 0 && depletion_ns.is_empty() {
            return None;
        }
        let owners = control["line_owners"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|row| row["role"].as_str() == Some("readout"))
            .filter_map(|row| {
                let index = usize::try_from(row["controller"].as_u64()?).ok()?;
                Some((row["qudit"].as_i64()?, index))
            })
            .collect();
        Some(Self {
            shots: vec![None; count],
            owners,
            depletion_ns: depletion_ns.to_vec(),
            relaxation: BTreeMap::new(),
            simulation_interactions: None,
        })
    }

    pub(crate) fn set_system(&mut self, system: &QuantumSystem) {
        for (index, shot) in self.shots.iter_mut().enumerate() {
            *shot = system.controller_shot(index);
        }
        self.simulation_interactions = Some(system.simulation_interactions());
        self.relaxation = system
            .qudits()
            .iter()
            .map(|(&index, qudit)| {
                let t1_us = qudit.t1_us.as_f64().unwrap_or_else(|| {
                    qudit
                        .t1_us
                        .as_object()
                        .into_iter()
                        .flat_map(|rates| rates.values())
                        .filter_map(Value::as_f64)
                        .fold(0.0, f64::max)
                });
                (
                    index,
                    RelaxationQudit {
                        label: qudit.label.clone(),
                        t1_us,
                        simulation: SimulationCarrierDefaults {
                            levels: system.model().levels_of(index),
                            thermal_population: qudit.thermal_population,
                            t1_ns: qudit.t1_us.as_f64().map(|time| time * 1.0e3),
                            t2_ns: qudit.t2_star_us.as_f64().map(|time| time * 1.0e3),
                            t2_echo_ns: qudit.t2_echo_us.as_f64().map(|time| time * 1.0e3),
                            bare_frequency_hz: qudit.frequency.compiler_hz(),
                            anharmonicity_hz: qudit.anharmonicity_hz.unwrap_or_default(),
                        },
                        transition_decay: (qudit.t1_us.is_object() || qudit.t2_star_us.is_object())
                            .then(|| SimulationTransitionDecay {
                                t1: qudit.t1_us.clone(),
                                ramsey: qudit.t2_star_us.clone(),
                                echo: qudit.t2_echo_us.clone(),
                            }),
                        readout: SystemReadout::from_qudit(qudit),
                    },
                )
            })
            .collect();
    }

    pub(crate) fn simulation_defaults(&self, carrier: i64) -> Option<SimulationCarrierDefaults> {
        Some(self.relaxation.get(&carrier)?.simulation)
    }

    pub(crate) fn simulation_transition_decay(
        &self,
        carrier: i64,
    ) -> Option<&SimulationTransitionDecay> {
        self.relaxation.get(&carrier)?.transition_decay.as_ref()
    }

    pub(crate) fn has_relaxation(&self) -> bool {
        !self.relaxation.is_empty()
    }

    pub(crate) fn simulation_readout(&self, carrier: i64) -> Option<&SystemReadout> {
        self.relaxation.get(&carrier)?.readout.as_ref()
    }

    fn reset_time(&self, reset: &ShotReset, qudits: BTreeSet<i64>) -> Result<BigRational, Error> {
        match reset {
            ShotReset::None => Ok(BigRational::zero()),
            ShotReset::Wait(time) => {
                let ns = time.exact_ns();
                if ns.is_negative() {
                    return Err(invalid("reset must be a finite time, 0 or more"));
                }
                Ok(ns)
            }
            ShotReset::Relax { residual } => {
                if !(0.0 < *residual && *residual < 1.0) {
                    return Err(invalid("relaxation residual must be between 0 and 1"));
                }
                let mut longest = 0.0_f64;
                for qudit in qudits {
                    let relaxation = self.relaxation.get(&qudit);
                    let Some(model) = relaxation.filter(|value| value.t1_us > 0.0) else {
                        let label = relaxation
                            .map(|value| value.label.as_str())
                            .filter(|label| !label.is_empty());
                        let name = label.map_or_else(|| format!("qudit {qudit}"), str::to_owned);
                        return Err(invalid(format!("{name} has no T1 for a relaxation reset")));
                    };
                    let excited = 1.0 - model.simulation.thermal_population;
                    if excited > *residual {
                        longest = longest.max(model.t1_us * 1e3 * (excited / residual).ln());
                    }
                }
                float_time(longest)
            }
        }
    }

    fn depletion(&self, qudit: Option<i64>) -> f64 {
        qudit
            .and_then(|qudit| usize::try_from(qudit).ok())
            .and_then(|qudit| self.depletion_ns.get(qudit))
            .copied()
            .unwrap_or(0.0)
    }
}

impl Scheduled {
    /// Time of one bounded shot, with the requested reset and controller policy.
    #[doc = include_str!("../python_links/Scheduled/shot_duration.md")]
    pub fn shot_duration(&self, options: &ShotTimingOptions<'_>) -> Result<Time, Error> {
        self.shot_timing(options).map(|timing| timing.total)
    }

    /// Report the program, reset, depletion, result handling and common period
    /// of a shot. Retained loops are counted without expanding their rounds.
    pub fn shot_timing(&self, options: &ShotTimingOptions<'_>) -> Result<ShotTiming, Error> {
        let fallback = ShotHardware::default();
        let hardware = self.target().shot_hardware.as_deref().unwrap_or(&fallback);
        let shots = options.controller_shots.unwrap_or(&hardware.shots);
        if shots.len() != hardware.shots.len() {
            return Err(invalid(
                "shot settings must match the target's controller count",
            ));
        }
        let timing = self.timing()?;
        let scheduled_end = self.duration_cycles()?;
        let gaps = match (options.program_starts, self.split_gap_ns()) {
            (None, Some(gap)) if options.controller_shots.is_none() => {
                float_time(gap)? * BigInt::from(self.program_starts().len() - 1)
            }
            (None, Some(_)) => program_gaps(Some(self.program_starts()), scheduled_end, shots)?,
            (starts, _) => program_gaps(starts, scheduled_end, shots)?,
        };
        let Some(latest) = timing.latest_end_from_scheduled_cycles(scheduled_end)? else {
            let point = timing
                .breaks
                .iter()
                .find(|point| point.max_duration_cycles.is_none());
            let where_ = point.and_then(|point| point.site).map_or_else(
                || "an unbounded wait".into(),
                |site| format!("an unbounded wait at kernel site {site}"),
            );
            return Err(invalid(format!(
                "the program has no latest end, so no longest shot ({where_})"
            )));
        };
        let events = self.events(-1)?;
        let readouts = readouts(&events, !timing.breaks.is_empty())?;
        let mut counts = BTreeMap::new();
        for (&(qudit, _), &count) in &readouts.counts {
            add_count(&mut counts, qudit, count)?;
        }
        let mut end = latest;
        if readouts.has_probe {
            for window in self.acquisition_windows()? {
                let stop = self
                    .target()
                    .acquisition_timing
                    .stop_after(window.latest_end_cycles()?)?;
                end = end.max(stop);
                let trips = count_rounds(window.rounds.iter().map(|round| round.trips))?;
                add_count(&mut counts, window.qudit, trips)?;
            }
        }
        let mut qudits = BTreeSet::new();
        if matches!(options.reset, ShotReset::Relax { .. }) {
            qudits.extend(
                events
                    .qudits_by_line
                    .iter()
                    .copied()
                    .filter(|qudit| *qudit >= 0),
            );
            qudits.extend(self.shot_qudits.as_deref().into_iter().flatten().copied());
        }
        let reset = hardware.reset_time(&options.reset, qudits)?;
        // A cycle is the period #pulse.control_system writes: 5/12 ns at 2.4 GHz.
        let per_cycle = time_from_program_cycles(1, self.clock_ghz)
            .map_err(|error| invalid(error.to_string()))?
            .exact_ns();
        let program = &per_cycle * BigInt::from(end);
        let mut depletion = BigRational::zero();
        for readout in &readouts.ops {
            let ns = hardware.depletion(readout.qudit);
            if ns > 0.0 {
                let end = readout.end_with_waits(&readouts.waits, &timing.breaks)?;
                depletion =
                    depletion.max(&per_cycle * BigInt::from(end) + float_time(ns)? - &program);
            }
        }
        let program = program + gaps;
        let count = combine_counts(counts.values().copied())?;
        let (overhead, transfer) = completion(shots, &counts, &hardware.owners, count)?;
        let periods = shots
            .iter()
            .flatten()
            .filter_map(|shot| shot.options().period)
            .collect::<Vec<_>>();
        let period = common_period(&periods, self.clock_ghz, &per_cycle)?;
        let mut total = &program + reset.clone().max(depletion.clone()) + &overhead + &transfer;
        if let Some(period) = &period {
            total = (&total / period).ceil() * period;
        }
        Ok(ShotTiming {
            program: time(program)?,
            reset: time(reset.clone())?,
            depletion: time((depletion - reset).max(BigRational::zero()))?,
            overhead: time(overhead)?,
            transfer: time(transfer)?,
            readouts: count,
            period: period.map(time).transpose()?,
            total: time(total)?,
        })
    }
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidShotTiming(reason.into())
}

fn float_time(value: f64) -> Result<BigRational, Error> {
    BigRational::from_float(value).ok_or_else(|| invalid("shot timing is not finite"))
}

fn time(ns: BigRational) -> Result<Time, Error> {
    time_from_exact_nanoseconds(ns).map_err(|error| invalid(error.to_string()))
}

fn count_rounds(rounds: impl IntoIterator<Item = i64>) -> Result<u64, Error> {
    rounds.into_iter().try_fold(1_u64, |count, trips| {
        u64::try_from(trips)
            .ok()
            .and_then(|trips| count.checked_mul(trips))
            .ok_or_else(|| invalid("shot result count overflows"))
    })
}

fn add_count<K: Ord>(counts: &mut BTreeMap<K, u64>, key: K, count: u64) -> Result<(), Error> {
    let accumulated = counts.entry(key).or_default();
    *accumulated = accumulated
        .checked_add(count)
        .ok_or_else(|| invalid("shot result count overflows"))?;
    Ok(())
}

fn combine_counts(counts: impl IntoIterator<Item = u64>) -> Result<u64, Error> {
    counts.into_iter().try_fold(0_u64, |sum, count| {
        sum.checked_add(count)
            .ok_or_else(|| invalid("shot result count overflows"))
    })
}

fn completion(
    shots: &[Option<Shot>],
    counts: &BTreeMap<Option<i64>, u64>,
    owners: &BTreeMap<i64, usize>,
    total_count: u64,
) -> Result<(BigRational, BigRational), Error> {
    let mut longest = (BigRational::zero(), BigRational::zero());
    for (index, shot) in shots.iter().enumerate() {
        let Some(shot) = shot else { continue };
        let count = if shots.len() == 1 {
            total_count
        } else {
            combine_counts(counts.iter().filter_map(|(&qudit, &count)| {
                (owners.get(&qudit?) == Some(&index)).then_some(count)
            }))?
        };
        let overhead = float_time(shot.options().overhead)?;
        let transfer = float_time(shot.options().result_transfer)? * BigInt::from(count);
        if &overhead + &transfer > &longest.0 + &longest.1 {
            longest = (overhead, transfer);
        }
    }
    Ok(longest)
}

fn program_gaps(
    starts: Option<&[i64]>,
    scheduled_end: i64,
    shots: &[Option<Shot>],
) -> Result<BigRational, Error> {
    let Some(starts) = starts else {
        return Ok(BigRational::zero());
    };
    if starts.first() != Some(&0)
        || starts
            .windows(2)
            .any(|pair| pair[0] >= pair[1] || pair[1] >= scheduled_end)
    {
        return Err(invalid(
            "program starts must begin at zero and increase within the schedule",
        ));
    }
    if starts.len() == 1 {
        return Ok(BigRational::zero());
    }
    let gap = shots
        .iter()
        .flatten()
        .filter_map(|shot| shot.options().program_gap)
        .reduce(f64::max)
        .ok_or_else(|| invalid("a split shot needs the controller's program gap"))?;
    Ok(float_time(gap)? * BigInt::from(starts.len() - 1))
}

fn common_period(
    periods: &[f64],
    clock_ghz: f64,
    per_cycle: &BigRational,
) -> Result<Option<BigRational>, Error> {
    let Some(first) = periods.first() else {
        return Ok(None);
    };
    if periods.iter().all(|period| period == first) {
        // The period as written: 4.8 ns, not the float a little below it.
        return Time::from_nanoseconds(*first)
            .map(|period| Some(period.exact_ns()))
            .map_err(|error| invalid(error.to_string()));
    }
    let clock = limit_denominator(float_time(clock_ghz)?, 1_000_000);
    let mut common_cycles = BigRational::zero();
    for &period in periods {
        let cycles = limit_denominator(float_time(period)?, 1_000_000) * &clock;
        if cycles.is_zero() {
            return Err(invalid(
                "shot period is too short to resolve on the program clock",
            ));
        }
        common_cycles = if common_cycles.is_zero() {
            cycles
        } else {
            // The ratio's reduced denominator is the first multiple of the
            // current period that is also a whole number of the new period.
            let ratio = &common_cycles / cycles;
            &common_cycles * ratio.denom()
        };
    }
    if !common_cycles.is_integer() {
        return Err(invalid(format!(
            "the controllers' shot periods meet every {common_cycles} cycles, not a whole number of program-clock cycles"
        )));
    }
    Ok(Some(common_cycles * per_cycle))
}

#[derive(Default)]
struct Readouts {
    counts: BTreeMap<(Option<i64>, i64), u64>,
    ops: Vec<Readout>,
    waits: Vec<Wait>,
    has_probe: bool,
}

struct Readout {
    qudit: Option<i64>,
    line: i64,
    start: i64,
    end: i64,
}

struct Wait {
    line: i64,
    start: i64,
    length: i64,
    trips: Vec<i64>,
    shifts: Vec<Option<i64>>,
}

fn readouts(events: &EventTable, track_waits: bool) -> Result<Readouts, Error> {
    let mut walk = ReadoutWalk {
        events,
        track_waits,
        definitions: events
            .definitions
            .iter()
            .map(|row| (row.name.as_str(), row.events.clone()))
            .collect(),
        summaries: BTreeMap::new(),
        active: BTreeSet::new(),
    };
    walk.rows(0..events.root_events().len(), true)
}

struct ReadoutWalk<'a> {
    events: &'a EventTable,
    track_waits: bool,
    definitions: BTreeMap<&'a str, Range<usize>>,
    summaries: BTreeMap<&'a str, Readouts>,
    active: BTreeSet<&'a str>,
}

impl<'a> ReadoutWalk<'a> {
    fn definition(&mut self, name: &'a str) -> Result<&Readouts, Error> {
        if !self.summaries.contains_key(name) {
            let range = self.definitions.get(name).cloned().ok_or_else(|| {
                invalid(format!("shot timing requires a resolved call to {name}"))
            })?;
            if !self.active.insert(name) {
                return Err(invalid(format!(
                    "shot timing cannot follow a recursive call to {name}"
                )));
            }
            let summary = self.rows(range, false)?;
            self.active.remove(name);
            self.summaries.insert(name, summary);
        }
        Ok(&self.summaries[name])
    }

    fn rows(&mut self, rows: Range<usize>, root: bool) -> Result<Readouts, Error> {
        let events = self.events;
        let mut result = Readouts::default();
        let mut loops: Vec<(usize, i64)> = Vec::new();
        let mut index = rows.start;
        while index < rows.end {
            while loops.last().is_some_and(|&(end, _)| end <= index) {
                loops.pop();
            }
            let event = &events.events()[index];
            index += 1;
            if let EventKind::Loop { trips } = event.kind {
                if trips > 0 {
                    loops.push((event.subtree_end, trips));
                } else {
                    index = event.subtree_end;
                }
                continue;
            }
            let Some(start) = event.start_cycles else {
                continue;
            };
            let trips = loops.iter().map(|&(_, trips)| trips);
            match &event.kind {
                EventKind::Timed {
                    kind,
                    line,
                    duration_cycles: Some(length),
                    ..
                } if self.track_waits && kind == "wait" => {
                    if trips.len() != event.shifts.len() {
                        return Err(invalid("shot wait has inconsistent loop shifts"));
                    }
                    result.waits.push(Wait {
                        line: *line,
                        start,
                        length: *length,
                        trips: trips.collect(),
                        shifts: event.shifts.clone(),
                    });
                }
                EventKind::Timed {
                    kind,
                    line,
                    qudit,
                    duration_cycles: Some(length),
                } if kind == "readout" || kind == "probe" => {
                    if kind == "probe" && !root {
                        return Err(invalid(
                            "shot timing cannot count acquisitions inside retained calls",
                        ));
                    }
                    result.has_probe |= kind == "probe";
                    if kind == "readout" {
                        add_count(
                            &mut result.counts,
                            (*qudit, *line),
                            count_rounds(trips.clone())?,
                        )?;
                    }
                    let start = last_start(start, trips, &event.shifts)?;
                    let end = add_cycles(start, *length)?;
                    result.ops.push(Readout {
                        qudit: *qudit,
                        line: *line,
                        start,
                        end,
                    });
                }
                EventKind::Call { callee, lines } => {
                    let definition = self.definition(callee)?;
                    let count = count_rounds(trips.clone())?;
                    let latest = last_start(start, trips.clone(), &event.shifts)?;
                    let qudit = |line| {
                        root.then(|| {
                            usize::try_from(line)
                                .ok()
                                .and_then(|index| events.qudits_by_line.get(index).copied())
                                .filter(|&id| id >= 0)
                        })
                        .flatten()
                    };
                    for (&(_, local), &readouts) in &definition.counts {
                        let line = caller_line(lines, local)?;
                        let count = count
                            .checked_mul(readouts)
                            .ok_or_else(|| invalid("shot result count overflows"))?;
                        add_count(&mut result.counts, (qudit(line), line), count)?;
                    }
                    for readout in &definition.ops {
                        let line = caller_line(lines, readout.line)?;
                        result.ops.push(Readout {
                            qudit: qudit(line),
                            line,
                            start: add_cycles(latest, readout.start)?,
                            end: add_cycles(latest, readout.end)?,
                        });
                    }
                    for wait in &definition.waits {
                        result.waits.push(Wait {
                            line: caller_line(lines, wait.line)?,
                            start: add_cycles(start, wait.start)?,
                            length: wait.length,
                            trips: trips.clone().chain(wait.trips.iter().copied()).collect(),
                            shifts: event.shifts.iter().chain(&wait.shifts).copied().collect(),
                        });
                    }
                }
                _ => {}
            }
        }
        if !self.track_waits {
            // A fixed schedule only needs the last readout on each line to
            // determine when its resonator is empty.
            result
                .ops
                .sort_unstable_by_key(|op| (op.qudit, op.line, Reverse(op.end)));
            result.ops.dedup_by_key(|op| (op.qudit, op.line));
        }
        Ok(result)
    }
}

fn caller_line(lines: &[i64], local: i64) -> Result<i64, Error> {
    if local < 0 {
        return Ok(-1);
    }
    lines
        .get(local as usize)
        .copied()
        .ok_or_else(|| invalid("retained call is missing its readout line"))
}

fn add_cycles(first: i64, second: i64) -> Result<i64, Error> {
    first
        .checked_add(second)
        .ok_or_else(|| invalid("shot operation time overflows"))
}

fn last_start(
    start: i64,
    trips: impl ExactSizeIterator<Item = i64>,
    shifts: &[Option<i64>],
) -> Result<i64, Error> {
    if trips.len() != shifts.len() {
        return Err(invalid("shot event has inconsistent loop shifts"));
    }
    trips.zip(shifts).try_fold(start, |start, (trips, shift)| {
        let more = shift
            .unwrap_or_default()
            .max(0)
            .checked_mul(trips - 1)
            .ok_or_else(|| invalid("shot loop time overflows"))?;
        add_cycles(start, more)
    })
}

impl Readout {
    fn end_with_waits(&self, waits: &[Wait], breaks: &[TimingBreak]) -> Result<i64, Error> {
        let mut end = self.end;
        for point in breaks {
            let first = point.first_start_cycles.unwrap_or_default();
            if first > self.start || !point.held_lines.contains(&self.line) {
                continue;
            }
            let shift = point
                .max_duration_cycles
                .unwrap_or(point.min_duration_cycles)
                - point.min_duration_cycles;
            let trips =
                u64::try_from(point.trips).map_err(|_| invalid("invalid wait trip count"))?;
            let mut preceding = 0_u64;
            if point.cause == "wait" {
                for wait in waits.iter().filter(|wait| {
                    Some(wait.line) == point.line_or_link
                        && wait.length == point.min_duration_cycles
                        && wait.start >= first
                }) {
                    let count = rounds_before(
                        i128::from(wait.start),
                        &wait.trips,
                        &wait.shifts,
                        i128::from(self.start),
                    )?;
                    preceding = preceding.saturating_add(count);
                }
            }
            let applicable = if preceding == 0 {
                trips
            } else {
                trips.min(preceding)
            };
            end = shift
                .checked_mul(applicable as i64)
                .and_then(|more| end.checked_add(more))
                .ok_or_else(|| invalid("readout end with timing breaks overflows"))?;
        }
        Ok(end)
    }
}

fn rounds_before(
    start: i128,
    trips: &[i64],
    shifts: &[Option<i64>],
    until: i128,
) -> Result<u64, Error> {
    if start >= until {
        return Ok(0);
    }
    let Some((&first, remaining)) = trips.split_first() else {
        return Ok(1);
    };
    let step = i128::from(shifts[0].unwrap_or_default());
    if remaining.is_empty() {
        let count = if step > 0 {
            ((until - start - 1) / step + 1).min(i128::from(first))
        } else {
            i128::from(first)
        };
        return Ok(count as u64);
    }
    // Match the reference bound on walking nested outer iterations. Their
    // inner loop is counted arithmetically whenever the outer walk is bounded.
    let outer = trips[..trips.len() - 1]
        .iter()
        .fold(1_u64, |product, trips| {
            product.saturating_mul(*trips as u64)
        });
    if outer > 100_000 {
        return count_rounds(trips.iter().copied());
    }
    (0..first).try_fold(0_u64, |count, round| {
        let at = start + i128::from(round) * step;
        count
            .checked_add(rounds_before(at, remaining, &shifts[1..], until)?)
            .ok_or_else(|| invalid("shot wait count overflows"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoadOptions, Module, ReadOptions, load};
    use serde_json::json;
    use std::sync::Arc;

    const RETAINED_READOUTS: &str = r#"
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement
module {
  func.func private @read(%r: !r, %t: !t) -> (!r, !t)
      attributes {pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
    %r1, %t1, %m = pulse.readout %r, %w, %t, iq <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : !r, !w, !t -> !r, !t, !m
    return %r1, %t1 : !r, !t
  }
  func.func private @pair(%r: !r, %t: !t) -> (!r, !t)
      attributes {pulse.length_cycles = 32 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %left:2 = pulse.call @read(%r, %t) <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : (!r, !t) -> (!r, !t)
    %right:2 = pulse.call @read(%left#0, %left#1) <{duration_cycles = 16 : i64, start_cycles = 16 : i64}>
        : (!r, !t) -> (!r, !t)
    return %right#0, %right#1 : !r, !t
  }
  func.func @shot(%q0: !pulse.qudit, %q1: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %r0, %t0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %r1, %t1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
    %plain:2 = pulse.call @read(%r0, %t0) <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : (!r, !t) -> (!r, !t)
    %lo = arith.constant 0 : index
    %hi = arith.constant 1000000 : index
    %step = arith.constant 1 : index
    %r2, %t2 = scf.for %i = %lo to %hi step %step iter_args(%r = %r1, %t = %t1) -> (!r, !t) {
      %out:2 = pulse.call @pair(%r, %t) <{duration_cycles = 32 : i64, period_cycles = array<i64: 32>, start_cycles = 0 : i64}>
          : (!r, !t) -> (!r, !t)
      scf.yield %out#0, %out#1 : !r, !t
    }
    return
  }
}
"#;

    #[test]
    fn retained_readouts_match_inlined_shot_counts_and_depletion() {
        let system = QuantumSystem::from_dict(&json!({
            "name": "retained shot",
            "clock_ghz": 2.0,
            "qudits": [
                {"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0},
                {"index": 1, "frequency_hz": 5.1e9, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0,
                 "readout": {"kind": "dispersive", "depletion_ns": 400.0}}
            ],
            "control_system": {"controllers": [{"shot": {"result_transfer": 1.0, "overhead": 10.0}}]},
        })).unwrap();
        let target = system.target().unwrap();
        let options = LoadOptions::new("shot", target.clock_ghz(), 2);
        let inline = load(RETAINED_READOUTS.as_bytes(), &target, &[0, 1], &options).unwrap();
        assert_eq!(inline.metrics().op_count, 2_000_001);
        let expected = inline.shot_timing(&ShotTimingOptions::default()).unwrap();
        assert_eq!(expected.readouts, 2_000_001);
        assert_eq!(expected.depletion.as_nanoseconds(), 400.0);
        assert_eq!(expected.total.as_nanoseconds(), 18_000_411.0);

        let physical = RETAINED_READOUTS.replace(
            "@shot(%q0: !pulse.qudit, %q1: !pulse.qudit)", "@shot()",
        ).replace(
            "    %r0, %t0 = pulse.get_readout_line %q0",
            "    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit\n    %r0, %t0 = pulse.get_readout_line %q0",
        );
        let raw = Module::read(physical.as_bytes(), &ReadOptions::default()).unwrap();
        let mut retained = inline;
        retained.module = Arc::new(raw);
        let events = retained.events(-1).unwrap();
        assert_eq!(events.layout, crate::EventLayout::Calls);
        assert_eq!(events.root_operation_count(), 1_000_001);
        assert_eq!(
            retained.module.root_operation_count().unwrap(),
            events.root_operation_count()
        );
        let counts = readouts(&events, false).unwrap().counts;
        assert_eq!(counts.get(&(Some(0), 0)), Some(&1));
        assert_eq!(counts.get(&(Some(1), 1)), Some(&2_000_000));
        assert_eq!(
            retained.shot_timing(&ShotTimingOptions::default()).unwrap(),
            expected
        );
    }
}
