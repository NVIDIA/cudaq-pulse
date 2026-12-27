// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-carrier exposure derived from a rolled pulse schedule.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Range,
};

use crate::{
    Error, Site, SiteKind, SiteLineRole, SiteTree,
    formatting::{PythonFloat, PythonOption},
};

/// Coherence times in microseconds. Zero means the rate is unspecified.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoherenceTimes {
    /// Energy relaxation time in microseconds.
    pub t1_us: f64,
    /// Inhomogeneous coherence time in microseconds.
    pub t2_star_us: f64,
}

impl fmt::Display for Exposure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let coupled = self.rows.iter().any(|row| row.coupling_cycles != 0);
        let header = [
            "qudit",
            "loop",
            "rounds",
            "cycles",
            "drive",
            "readout",
            "coupling",
            "idle",
            "idle %",
            "exact",
            "decay",
            "dephasing",
        ];
        let mut table = vec![header.map(str::to_owned)];
        for row in &self.rows {
            let share = if row.cycles > 0 {
                100.0 * row.idle_cycles as f64 / row.cycles as f64
            } else {
                0.0
            };
            table.push([
                row.qudit.to_string(),
                row.loop_index
                    .map_or_else(|| "-".into(), |index| index.to_string()),
                row.rounds.to_string(),
                row.cycles.to_string(),
                row.drive_cycles.to_string(),
                row.readout_cycles.to_string(),
                row.coupling_cycles.to_string(),
                row.idle_cycles.to_string(),
                format!("{share:.1}"),
                if row.exact { "yes" } else { "no" }.into(),
                scientific(row.decay),
                scientific(row.dephasing),
            ]);
        }
        let mut widths = [0; 12];
        for row in &table {
            for (width, value) in widths.iter_mut().zip(row) {
                *width = (*width).max(value.len());
            }
        }
        for (index, row) in table.iter().enumerate() {
            if index != 0 {
                writeln!(formatter)?;
            }
            for (column, value) in row.iter().enumerate() {
                if !coupled && column == 6 {
                    continue;
                }
                if column != 0 {
                    write!(formatter, "  ")?;
                }
                write!(formatter, "{value:>width$}", width = widths[column])?;
            }
        }
        Ok(())
    }
}

fn scientific(value: f64) -> String {
    let rendered = format!("{value:.2e}");
    let Some((value, exponent)) = rendered.rsplit_once('e') else {
        return rendered;
    };
    exponent.parse::<i32>().map_or_else(
        |_| rendered.clone(),
        |exponent| format!("{value}e{exponent:+03}"),
    )
}

/// A concrete interval without drive, readout, or coupling activity on a carrier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleInterval {
    /// Physical carrier that is idle.
    #[doc = include_str!("python_links/exposure/IdleInterval/qudit.md")]
    pub qudit: i64,
    /// First idle cycle in the schedule.
    #[doc = include_str!("python_links/exposure/IdleInterval/start_cycles.md")]
    pub start_cycles: i64,
    /// End of the idle interval in schedule cycles, exclusive.
    #[doc = include_str!("python_links/exposure/IdleInterval/end_cycles.md")]
    pub end_cycles: i64,
}

pub(crate) fn flat_idle_intervals(
    tree: &SiteTree,
    min_cycles: i64,
    qudits: Option<&[i64]>,
) -> Result<Vec<IdleInterval>, Error> {
    fixed_idle_intervals(tree, min_cycles, qudits, false)
}

pub(crate) fn fixed_idle_intervals(
    tree: &SiteTree,
    min_cycles: i64,
    qudits: Option<&[i64]>,
    include_branches: bool,
) -> Result<Vec<IdleInterval>, Error> {
    if min_cycles < 0 {
        return Err(Error::InvalidSimulationInput(
            "an idle threshold cannot be negative".into(),
        ));
    }
    if tree.sites.iter().any(|site| {
        site.variable
            || match site.kind {
                SiteKind::Timed | SiteKind::Sync(_) => false,
                SiteKind::Branch { .. } => !include_branches,
                _ => true,
            }
    }) {
        return Err(Error::InvalidSimulationInput(
            "flat idle intervals need a fixed schedule without loops, branches, or moves".into(),
        ));
    }
    let scan = Scan::read(tree)?;
    let mut intervals = Vec::new();
    let selected = tree
        .lines
        .iter()
        .filter_map(|line| {
            line.carrier.filter(|&qudit| {
                line.role == SiteLineRole::Drive
                    && qudits.is_none_or(|qudits| qudits.contains(&qudit))
            })
        })
        .collect::<BTreeSet<_>>();

    for qudit in selected {
        // Every arm can execute. A replacement in an authored conditional
        // schedule needs a window outside the union of all possible activity.
        let mut spans = scan.busy[&qudit]
            .iter()
            .map(|busy| busy.span)
            .collect::<Vec<_>>();
        spans.sort_unstable();
        spans.push((scan.length, scan.length));
        let mut free = 0;
        for (start, end) in spans {
            if start > free && start - free >= min_cycles {
                intervals.push(IdleInterval {
                    qudit,
                    start_cycles: free,
                    end_cycles: start,
                });
            }
            free = free.max(end);
        }
    }
    Ok(intervals)
}

/// One carrier's time outside loops or in one round of an outermost loop.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/exposure/QuditExposure.md")]
pub struct QuditExposure {
    /// Physical carrier represented by this row.
    #[doc = include_str!("python_links/exposure/QuditExposure/qudit.md")]
    pub qudit: i64,
    /// Index of an outermost loop that contains a scheduled operation.
    #[doc = include_str!("python_links/exposure/QuditExposure/loop_index.md")]
    pub loop_index: Option<usize>,
    /// Number of times the interval represented by this row runs.
    #[doc = include_str!("python_links/exposure/QuditExposure/rounds.md")]
    pub rounds: i64,
    /// Total cycles outside loops, or cycles in one loop round.
    #[doc = include_str!("python_links/exposure/QuditExposure/cycles.md")]
    pub cycles: i64,
    /// Cycles occupied by drive operations in the interval.
    #[doc = include_str!("python_links/exposure/QuditExposure/drive_cycles.md")]
    pub drive_cycles: i64,
    /// Cycles occupied by readout operations in the interval.
    #[doc = include_str!("python_links/exposure/QuditExposure/readout_cycles.md")]
    pub readout_cycles: i64,
    /// Cycles with no drive, readout, or coupling activity in the interval.
    #[doc = include_str!("python_links/exposure/QuditExposure/idle_cycles.md")]
    pub idle_cycles: i64,
    /// Whether the timings determine an exact exposure for this row.
    #[doc = include_str!("python_links/exposure/QuditExposure/exact.md")]
    pub exact: bool,
    /// Estimated energy relaxation probability during the idle cycles.
    #[doc = include_str!("python_links/exposure/QuditExposure/decay.md")]
    pub decay: f64,
    /// Estimated phase-flip probability from pure dephasing during the idle cycles.
    #[doc = include_str!("python_links/exposure/QuditExposure/dephasing.md")]
    pub dephasing: f64,
    /// Cycles occupied by coupling operations in the interval.
    #[doc = include_str!("python_links/exposure/QuditExposure/coupling_cycles.md")]
    pub coupling_cycles: i64,
}

impl fmt::Display for QuditExposure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "QuditExposure(qudit={}, loop={}, rounds={}, cycles={}, drive_cycles={}, \
             readout_cycles={}, idle_cycles={}, exact={}, decay={}, dephasing={}, \
             coupling_cycles={})",
            self.qudit,
            PythonOption(self.loop_index),
            self.rounds,
            self.cycles,
            self.drive_cycles,
            self.readout_cycles,
            self.idle_cycles,
            if self.exact { "True" } else { "False" },
            PythonFloat(self.decay),
            PythonFloat(self.dephasing),
            self.coupling_cycles,
        )
    }
}

/// Per-carrier exposure in carrier and program order.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc = include_str!("python_links/exposure/Exposure.md")]
pub struct Exposure {
    rows: Vec<QuditExposure>,
}

impl Exposure {
    /// Read the rows, with time outside loops before each carrier's loop rows.
    pub fn rows(&self) -> &[QuditExposure] {
        &self.rows
    }

    /// Analyze a concrete site tree without expanding its loops.
    pub fn from_sites(
        tree: &SiteTree,
        clock_ghz: f64,
        coherence: &BTreeMap<i64, CoherenceTimes>,
    ) -> Result<Self, Error> {
        if !clock_ghz.is_finite() || clock_ghz <= 0.0 {
            return Err(Error::InvalidSimulationInput(
                "exposure needs a positive finite program clock".into(),
            ));
        }
        let scan = Scan::read(tree)?;
        let mut rows = Vec::new();
        for (&qudit, busy) in &scan.busy {
            let times = coherence.get(&qudit).copied().unwrap_or_default();
            let rates = rates(times)?;
            let mut looped = 0_i64;
            let mut inside = Vec::new();
            for (order, (&id, &trips)) in scan.loops.iter().enumerate() {
                let found = busy
                    .iter()
                    .filter(|pulse| pulse.path.first().is_some_and(|scope| scope.id() == id))
                    .collect::<Vec<_>>();
                let periods = found
                    .iter()
                    .map(|pulse| pulse.shifts[0])
                    .collect::<BTreeSet<_>>();
                let Some(&period) = periods.last() else {
                    continue;
                };
                let mut totals = measure(&found, 1, period);
                totals.exact &= periods.len() == 1 && !scan.loose.contains(&Some(id));
                if totals.busy > period {
                    totals.drive = totals.drive.min(period);
                    totals.readout = totals.readout.min(period);
                    totals.coupling = totals.coupling.min(period);
                    totals.busy = period;
                    totals.exact = false;
                }
                looped = looped.saturating_add(period.saturating_mul(trips));
                inside.push(totals.row(qudit, Some(order), trips, period, clock_ghz, rates));
            }
            let outside = busy
                .iter()
                .filter(|pulse| !matches!(pulse.path.first(), Some(Scope::Loop { .. })))
                .collect::<Vec<_>>();
            let mut totals = measure(&outside, 0, 0);
            let rest = scan.length - looped;
            if totals.busy > rest {
                totals.exact = false;
                for row in &mut inside {
                    row.exact = false;
                }
                rows.push(totals.row(qudit, None, 1, totals.busy, clock_ghz, rates));
            } else if rest != 0 || inside.is_empty() {
                totals.exact &= scan.loose.is_empty();
                rows.push(totals.row(qudit, None, 1, rest, clock_ghz, rates));
            }
            rows.extend(inside);
        }
        Ok(Self { rows })
    }
}

fn rates(times: CoherenceTimes) -> Result<[f64; 2], Error> {
    let rate = |time: f64| {
        if !time.is_finite() || time < 0.0 {
            return Err(Error::InvalidSimulationInput(
                "exposure coherence times must be finite and nonnegative".into(),
            ));
        }
        Ok(if time > 0.0 { 1.0 / time } else { 0.0 })
    };
    let decay = rate(times.t1_us)?;
    Ok([decay, (rate(times.t2_star_us)? - 0.5 * decay).max(0.0)])
}

type Span = (i64, i64);

#[derive(Clone, Copy)]
enum Scope {
    Loop { id: usize, trips: i64, shift: usize },
    Branch { id: usize, second: bool },
}

impl Scope {
    fn id(self) -> usize {
        match self {
            Self::Loop { id, .. } | Self::Branch { id, .. } => id,
        }
    }
}

struct Busy {
    path: Vec<Scope>,
    span: Span,
    role: SiteLineRole,
    shifts: Vec<i64>,
}

#[derive(Default)]
struct Scan {
    busy: BTreeMap<i64, Vec<Busy>>,
    loops: BTreeMap<usize, i64>,
    loose: BTreeSet<Option<usize>>,
    pending: bool,
    last: Option<usize>,
    length: i64,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "analyze scheduled exposure",
        reason,
    }
}

impl Scan {
    fn read(tree: &SiteTree) -> Result<Self, Error> {
        let mut scan = Self::default();
        for line in &tree.lines {
            if let Some(qudit) = line.carrier.filter(|_| line.role != SiteLineRole::Move) {
                scan.busy.entry(qudit).or_default();
            }
        }
        scan.walk(tree, 0..tree.sites.len(), &mut Vec::new())?;
        Ok(scan)
    }

    fn walk(
        &mut self,
        tree: &SiteTree,
        range: Range<usize>,
        path: &mut Vec<Scope>,
    ) -> Result<(), Error> {
        let mut index = range.start;
        while index < range.end {
            let site = tree
                .sites
                .get(index)
                .ok_or_else(|| invalid("site is missing"))?;
            if site.subtree_end <= index || site.subtree_end > range.end {
                return Err(invalid("a site subtree extends outside its parent"));
            }
            match &site.kind {
                SiteKind::Loop { trips, body } if *trips > 0 => {
                    if body.start != index + 1 || body.end != site.subtree_end {
                        return Err(invalid("loop body does not match its subtree"));
                    }
                    let shift = path
                        .iter()
                        .filter(|scope| matches!(scope, Scope::Loop { .. }))
                        .count();
                    path.push(Scope::Loop {
                        id: index,
                        trips: *trips,
                        shift,
                    });
                    self.walk(tree, body.clone(), path)?;
                    path.pop();
                }
                SiteKind::Branch { then_arm, else_arm } => {
                    if then_arm.start != index + 1
                        || then_arm.end != else_arm.start
                        || else_arm.end != site.subtree_end
                    {
                        return Err(invalid("branch arms do not match their subtree"));
                    }
                    for (second, arm) in [(false, then_arm), (true, else_arm)] {
                        path.push(Scope::Branch { id: index, second });
                        self.walk(tree, arm.clone(), path)?;
                        path.pop();
                    }
                }
                SiteKind::Timed | SiteKind::Move { .. } => self.timed(tree, site, path)?,
                SiteKind::Barrier => self.barrier(),
                SiteKind::Loop { .. } | SiteKind::Sync(_) => {}
            }
            index = site.subtree_end;
        }
        Ok(())
    }

    fn barrier(&mut self) {
        self.loose.insert(self.last);
        self.pending = true;
    }

    fn timed(&mut self, tree: &SiteTree, site: &Site, path: &[Scope]) -> Result<(), Error> {
        if site.variable {
            self.barrier();
        }
        self.last = match path.first().copied() {
            Some(Scope::Loop { id, trips, .. }) => {
                self.loops.entry(id).or_insert(trips);
                Some(id)
            }
            _ => None,
        };
        if std::mem::take(&mut self.pending) {
            self.loose.insert(self.last);
        }
        let incomplete = || {
            Error::InvalidSimulationInput(
                "exposure needs a schedule with concrete operation times".into(),
            )
        };
        let start = site.start_cycles.ok_or_else(incomplete)?;
        let duration = site.duration_cycles.ok_or_else(incomplete)?;
        if start < 0 || duration < 0 {
            return Err(invalid("a scheduled exposure span is negative"));
        }
        let end = start
            .checked_add(duration)
            .ok_or_else(|| invalid("site end overflows"))?;
        let shifts = site
            .shifts
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(incomplete)?;
        let mut last_end = end;
        for scope in path {
            if let Scope::Loop { trips, shift, .. } = *scope {
                let shift = *shifts
                    .get(shift)
                    .ok_or_else(|| invalid("site omits a loop shift"))?;
                if shift < 0 {
                    return Err(invalid("site has a negative loop shift"));
                }
                last_end = shift
                    .checked_mul(trips - 1)
                    .and_then(|delta| last_end.checked_add(delta))
                    .ok_or_else(|| invalid("last loop iteration overflows"))?;
            }
        }
        self.length = self.length.max(last_end);

        if matches!(site.operation.as_str(), "drive" | "readout" | "probe") {
            let played = site.line.and_then(|id| tree.lines.get(id));
            let tone = site.tone.and_then(|id| tree.lines.get(id));
            if let Some(line) = played {
                self.add_busy(line.carrier, line.role, (start, end), path, &shifts);
            }
            if let Some(line) = tone.filter(|line| {
                line.role == SiteLineRole::Drive
                    && line.carrier != played.and_then(|line| line.carrier)
            }) {
                self.add_busy(line.carrier, line.role, (start, end), path, &shifts);
            }
        }
        Ok(())
    }

    fn add_busy(
        &mut self,
        qudit: Option<i64>,
        role: SiteLineRole,
        span: Span,
        path: &[Scope],
        shifts: &[i64],
    ) {
        if let Some(busy) = qudit.and_then(|qudit| self.busy.get_mut(&qudit)) {
            busy.push(Busy {
                path: path.to_vec(),
                span,
                role,
                shifts: shifts.to_vec(),
            });
        }
    }
}

fn union(mut spans: Vec<Span>) -> i64 {
    spans.sort_unstable();
    let mut total = 0;
    let mut end = 0;
    for (start, stop) in spans {
        if stop > end {
            total += stop - start.max(end);
            end = stop;
        }
    }
    total
}

fn folded(spans: impl Iterator<Item = Span>, period: i64) -> i64 {
    if period == 0 {
        return union(spans.collect());
    }
    let mut wrapped = Vec::new();
    for (start, end) in spans {
        let length = end - start;
        if length >= period {
            return period;
        }
        let start = start % period;
        let within = (period - start).min(length);
        wrapped.push((start, start + within));
        if length > within {
            wrapped.push((0, length - within));
        }
    }
    union(wrapped)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Totals {
    drive: i64,
    readout: i64,
    coupling: i64,
    busy: i64,
    exact: bool,
}

impl Totals {
    fn add(&mut self, other: Self, trips: i64, fixed: bool) {
        self.drive = self.drive.saturating_add(other.drive.saturating_mul(trips));
        self.readout = self
            .readout
            .saturating_add(other.readout.saturating_mul(trips));
        self.coupling = self
            .coupling
            .saturating_add(other.coupling.saturating_mul(trips));
        self.busy = self.busy.saturating_add(other.busy.saturating_mul(trips));
        self.exact &= other.exact && fixed;
    }

    fn row(
        self,
        qudit: i64,
        loop_index: Option<usize>,
        rounds: i64,
        cycles: i64,
        clock: f64,
        rates: [f64; 2],
    ) -> QuditExposure {
        let idle_cycles = cycles - self.busy;
        let idle_us = idle_cycles as f64 / clock / 1000.0;
        QuditExposure {
            qudit,
            loop_index,
            rounds,
            cycles,
            drive_cycles: self.drive,
            readout_cycles: self.readout,
            coupling_cycles: self.coupling,
            idle_cycles,
            exact: self.exact,
            decay: -(-idle_us * rates[0]).exp_m1(),
            dephasing: -(-idle_us * rates[1]).exp_m1() / 2.0,
        }
    }
}

fn measure(found: &[&Busy], depth: usize, period: i64) -> Totals {
    let here = || found.iter().filter(|pulse| pulse.path.len() == depth);
    let by_role = |role| {
        folded(
            here()
                .filter(|pulse| pulse.role == role)
                .map(|pulse| pulse.span),
            period,
        )
    };
    let busy = folded(here().map(|pulse| pulse.span), period);
    let mut totals = Totals {
        drive: by_role(SiteLineRole::Drive),
        readout: by_role(SiteLineRole::Readout),
        coupling: by_role(SiteLineRole::Coupling),
        busy,
        exact: period == 0 || union(here().map(|pulse| pulse.span).collect()) == busy,
    };
    let mut nested = BTreeMap::<usize, Vec<&Busy>>::new();
    for &pulse in found {
        if let Some(scope) = pulse.path.get(depth) {
            nested.entry(scope.id()).or_default().push(pulse);
        }
    }
    for group in nested.into_values() {
        match group[0].path[depth] {
            Scope::Loop { trips, shift, .. } => {
                let first = group[0].shifts[shift];
                let fixed = group.iter().all(|pulse| pulse.shifts[shift] == first);
                totals.add(measure(&group, depth + 1, 0), trips, fixed);
            }
            Scope::Branch { .. } => {
                let measure_arm = |second| {
                    let arm = group.iter().copied().filter(|pulse| {
                        matches!(pulse.path[depth], Scope::Branch { second: arm, .. } if arm == second)
                    }).collect::<Vec<_>>();
                    measure(&arm, depth + 1, 0)
                };
                let (then_arm, else_arm) = (measure_arm(false), measure_arm(true));
                let less_busy = if then_arm.busy <= else_arm.busy {
                    then_arm
                } else {
                    else_arm
                };
                totals.add(less_busy, 1, then_arm == else_arm);
            }
        }
    }
    totals
}
