// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Bound::Excluded,
    sync::Arc,
};

use super::{CompileError, CompileOptions, Schedule, Scheduled, check_schedule, compile};
use crate::{
    BuildError, BuildResult, Detail, Error, Kernel, KernelBuilder, LineRole, Pulse, Qudit,
    SiteKind, SiteLineRole, SiteTree, Target,
    exposure::{IdleInterval, flat_idle_intervals},
    module::{FlatIdleFill, TargetMemoryLimits},
};

/// A kernel body recorded for an idle qudit and its window length in cycles.
pub type IdleFill<'a> = dyn Fn(&mut KernelBuilder<'_>, Qudit, i64) -> BuildResult<()> + 'a;

/// Where a fill shorter than its idle interval is placed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IdleAlign {
    Start,
    #[default]
    Center,
    End,
}

/// Select and optionally fill the idle intervals of a fixed, flat schedule.
#[derive(Clone, Copy, Default)]
pub struct IdleReplacement<'a> {
    /// Inclusive minimum number of idle cycles.
    pub threshold_cycles: i64,
    /// Physical carriers to consider. None considers every drive line.
    pub qudits: Option<&'a [i64]>,
    pub align: IdleAlign,
    /// Include intervals that start with the program.
    pub leading: bool,
    /// Include intervals that end with the program.
    pub trailing: bool,
    /// A flat sequence of drives on the qudit's own tone, with optional waits.
    pub fill: Option<&'a IdleFill<'a>>,
}

/// What a replacement rule did with a candidate window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum IdleWindowStatus {
    /// The rule placed its fill.
    Filled,
    /// The rule only lists windows.
    NoFill,
    /// The rule excludes idle time before the carrier's first operation.
    Leading,
    /// The rule excludes idle time after the carrier's last operation.
    Trailing,
    /// The callback produced no drives.
    EmptyFill,
}

/// One idle interval reported by a replacement rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleWindow {
    pub interval: IdleInterval,
    pub status: IdleWindowStatus,
    /// Absolute cycle at which the recorded fill starts, when it placed drives.
    pub fill_start_cycles: Option<i64>,
}

/// The concrete schedule and the windows considered for that call.
#[derive(Clone, Debug)]
pub struct IdleOutcome {
    pub schedule: Scheduled,
    pub windows: Vec<IdleWindow>,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum IdleReplacementError {
    Build(BuildError),
    Compile(CompileError),
    Native(Error),
    InvalidFill(&'static str),
}

impl fmt::Display for IdleReplacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(error) => error.fmt(f),
            Self::Compile(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
            Self::InvalidFill(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for IdleReplacementError {}

impl From<BuildError> for IdleReplacementError {
    fn from(error: BuildError) -> Self {
        Self::Build(error)
    }
}

impl From<CompileError> for IdleReplacementError {
    fn from(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

impl From<Error> for IdleReplacementError {
    fn from(error: Error) -> Self {
        Self::Native(error)
    }
}

type IdleResult<T> = Result<T, IdleReplacementError>;

struct RecordedFill {
    bytes: Vec<u8>,
    qudit: i64,
    start_cycles: i64,
    end_cycles: i64,
    drives: usize,
}

impl Scheduled {
    /// Place independently recorded drive fills while preserving authored event times.
    /// Drive-line synchronization points divide its idle time into separate windows.
    pub fn replace_idle(
        &self,
        target: &Target,
        rule: &IdleReplacement<'_>,
    ) -> IdleResult<IdleOutcome> {
        self.replace_idle_rules(target, std::slice::from_ref(rule))
    }

    /// Apply several rules to the original idle intervals and check the result once.
    /// When given together, each rule must supply a fill and name its own carriers.
    pub fn replace_idle_rules(
        &self,
        target: &Target,
        rules: &[IdleReplacement<'_>],
    ) -> IdleResult<IdleOutcome> {
        let Some(min_cycles) = rules.iter().map(|rule| rule.threshold_cycles).min() else {
            return Err(IdleReplacementError::InvalidFill(
                "idle replacement needs at least one rule",
            ));
        };
        let first = &rules[0];
        let by_qudit = if rules.len() == 1 {
            BTreeMap::new()
        } else {
            disjoint_rules(rules)?
        };
        let carriers: Vec<_> = by_qudit.keys().copied().collect();
        let qudits = if carriers.is_empty() {
            first.qudits
        } else {
            Some(carriers.as_slice())
        };
        if target.clock_ghz() != self.clock_ghz {
            return Err(IdleReplacementError::InvalidFill(
                "idle fills need the scheduled program's clock",
            ));
        }
        let duration = self.duration_cycles()?;
        let authored = self.module.site_tree()?;
        let intervals = flat_idle_intervals(&authored, min_cycles, qudits)?;
        let syncs = drive_syncs(&authored)?;
        let mut windows = Vec::new();
        let mut recorded = Vec::new();
        for span in intervals {
            let rule = by_qudit.get(&span.qudit).copied().unwrap_or(first);
            let leading = span.start_cycles == 0;
            let trailing = span.end_cycles == duration;
            let split_points = syncs
                .get(&span.qudit)
                .into_iter()
                .flat_map(|cycles| {
                    cycles.range((Excluded(span.start_cycles), Excluded(span.end_cycles)))
                })
                .copied()
                .chain(std::iter::once(span.end_cycles));
            let mut start = span.start_cycles;
            for end in split_points {
                let interval = IdleInterval {
                    qudit: span.qudit,
                    start_cycles: start,
                    end_cycles: end,
                };
                start = end;
                if end - interval.start_cycles < rule.threshold_cycles {
                    continue;
                }
                let (status, placement) = match rule.fill {
                    _ if leading && !rule.leading => (IdleWindowStatus::Leading, None),
                    _ if trailing && !rule.trailing => (IdleWindowStatus::Trailing, None),
                    None => (IdleWindowStatus::NoFill, None),
                    Some(fill) => match record(target, interval, rule.align, fill)? {
                        Some(placement) => (IdleWindowStatus::Filled, Some(placement)),
                        None => (IdleWindowStatus::EmptyFill, None),
                    },
                };
                windows.push(IdleWindow {
                    interval,
                    status,
                    fill_start_cycles: placement.as_ref().map(|fill| fill.start_cycles),
                });
                recorded.extend(placement);
            }
        }
        if recorded.is_empty() {
            return Ok(IdleOutcome {
                schedule: self.clone(),
                windows,
            });
        }
        let inputs: Vec<_> = recorded
            .iter()
            .map(|fill| FlatIdleFill {
                bytes: &fill.bytes,
                qudit: fill.qudit,
                start_cycles: fill.start_cycles,
                end_cycles: fill.end_cycles,
            })
            .collect();
        let module = self.module.insert_idle_fills(&inputs)?;
        let mut schedule = self.clone();
        schedule.module = Arc::new(module);
        schedule.loaded = None;
        check_schedule(
            &schedule.module,
            schedule.schedule.readout_latency,
            TargetMemoryLimits::for_target(target).as_ref(),
        )?;
        let replaced = schedule.module.site_tree()?;
        let filled_drives = recorded.iter().map(|fill| fill.drives).sum();
        if schedule.duration_cycles()? != duration
            || !authored_stays(&authored, &replaced, filled_drives)
            || !pulses_stay(&self.detail()?, &schedule.detail()?, filled_drives)
        {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill changed the authored schedule",
            ));
        }
        Ok(IdleOutcome { schedule, windows })
    }
}

fn drive_syncs(tree: &SiteTree) -> IdleResult<BTreeMap<i64, BTreeSet<i64>>> {
    let mut by_carrier = BTreeMap::<_, BTreeSet<_>>::new();
    let mut ends = vec![0; tree.lines.len()];
    for site in &tree.sites {
        if let SiteKind::Sync(lines) = &site.kind {
            let cycles = lines
                .iter()
                .flatten()
                .map(|&line| ends[line])
                .max()
                .unwrap_or(0);
            for &line in lines.iter().flatten() {
                ends[line] = cycles;
                let spec = tree.lines[line];
                if let (SiteLineRole::Drive, Some(qudit)) = (spec.role, spec.carrier) {
                    by_carrier.entry(qudit).or_default().insert(cycles);
                }
            }
        } else if let (Some(line), Some(start)) = (site.line, site.start_cycles) {
            ends[line] = start.checked_add(site.duration_cycles.unwrap_or(0)).ok_or(
                Error::InvalidNativeOutput {
                    operation: "read idle synchronization times",
                    reason: "a line operation ends outside the program cycle range",
                },
            )?;
        }
    }
    Ok(by_carrier)
}

fn disjoint_rules<'rules, 'fill>(
    rules: &'rules [IdleReplacement<'fill>],
) -> IdleResult<BTreeMap<i64, &'rules IdleReplacement<'fill>>> {
    let mut by_qudit = BTreeMap::new();
    for rule in rules {
        if rule.fill.is_none() {
            return Err(IdleReplacementError::InvalidFill(
                "a rule without a fill must be given alone",
            ));
        }
        let Some(qudits) = rule.qudits.filter(|qudits| !qudits.is_empty()) else {
            return Err(IdleReplacementError::InvalidFill(
                "each of several rules must name its carriers",
            ));
        };
        for &qudit in qudits {
            if by_qudit.insert(qudit, rule).is_some() {
                return Err(IdleReplacementError::InvalidFill(
                    "each carrier can be named by only one rule",
                ));
            }
        }
    }
    Ok(by_qudit)
}

fn record(
    target: &Target,
    interval: IdleInterval,
    align: IdleAlign,
    fill: &IdleFill<'_>,
) -> IdleResult<Option<RecordedFill>> {
    let length = interval.end_cycles - interval.start_cycles;
    let kernel = Kernel::new("idle_fill", target, |builder| {
        let qudit = builder.qudit(interval.qudit)?;
        fill(builder, qudit, length)
    })?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let donor = compile(&kernel, &options)?.lower(&[])?;
    let fill_duration = donor.duration_cycles()?;
    if fill_duration > length {
        return Err(IdleReplacementError::InvalidFill(
            "the fill is longer than its idle interval",
        ));
    }
    let tree = donor.module.site_tree()?;
    let mut drives = 0;
    for site in &tree.sites {
        let operation = site
            .operation
            .strip_prefix("pulse.")
            .unwrap_or(&site.operation);
        if !matches!(site.kind, SiteKind::Timed)
            || site.variable
            || !matches!(operation, "drive" | "wait")
        {
            return Err(IdleReplacementError::InvalidFill(
                "idle fills support fixed drive-line pulses and waits",
            ));
        }
        let line = site.line.and_then(|index| tree.lines.get(index));
        if line.is_none_or(|line| {
            line.role != SiteLineRole::Drive || line.carrier != Some(interval.qudit)
        }) {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill must use its selected carrier's drive line",
            ));
        }
        drives += usize::from(operation == "drive");
    }
    if drives == 0 {
        return Ok(None);
    }
    let grid = target
        .line_grid(interval.qudit, LineRole::Drive)
        .map_or(1, |line| line.grid_cycles.max(1));
    let grid = i64::try_from(grid).map_err(|_| {
        IdleReplacementError::InvalidFill("the fill line grid is outside the program cycle range")
    })?;
    let slack = length - fill_duration;
    let extra = match align {
        IdleAlign::Start => 0,
        IdleAlign::Center => slack / 2 / grid * grid,
        IdleAlign::End => slack,
    };
    Ok(Some(RecordedFill {
        bytes: donor.serialize()?,
        qudit: interval.qudit,
        start_cycles: interval.start_cycles + extra,
        end_cycles: interval.end_cycles,
        drives,
    }))
}

fn authored_stays(before: &SiteTree, after: &SiteTree, added_drives: usize) -> bool {
    let authored = |operation: &str| !matches!(operation, "wait" | "pulse.wait");
    let original = before.sites.iter().filter(|site| authored(&site.operation));
    let updated: Vec<_> = after
        .sites
        .iter()
        .filter(|site| authored(&site.operation))
        .collect();
    if original.clone().count() + added_drives != updated.len() {
        return false;
    }
    let mut updated = updated.into_iter();
    original.into_iter().all(|old| {
        updated.by_ref().any(|new| {
            new.kind == old.kind
                && new.operation == old.operation
                && new.line == old.line
                && new.tone == old.tone
                && new.start_cycles == old.start_cycles
                && new.duration_cycles == old.duration_cycles
                && new.number == old.number
        })
    })
}

fn pulses_stay(before: &Detail, after: &Detail, added_drives: usize) -> bool {
    fn shape<'a>(detail: &'a Detail, pulse: &Pulse) -> Option<&'a crate::export::Waveform> {
        pulse.waveform.and_then(|index| detail.waveform(index))
    }
    if before.lines != after.lines || before.pulses.len() + added_drives != after.pulses.len() {
        return false;
    }
    let mut updated = after.pulses.iter();
    before.pulses.iter().all(|old| {
        updated.by_ref().any(|new| {
            old.kind == new.kind
                && old.qudit == new.qudit
                && old.line == new.line
                && old.start_cycles == new.start_cycles
                && old.duration_cycles == new.duration_cycles
                && old.frequency_hz == new.frequency_hz
                && old.phase_rad == new.phase_rad
                && shape(before, old) == shape(after, new)
        })
    })
}
