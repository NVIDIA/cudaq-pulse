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
    BuildError, BuildResult, Detail, Error, ErrorKind, Kernel, LineRole, Pulse, SiteKind,
    SiteLineRole, SiteTree, Target,
    exposure::{IdleInterval, fixed_idle_intervals},
    module::{FlatIdleFill, TargetControllerLimits},
    system::{QuantumSystem, SystemError, stagger},
};

/// Record a fill using the supplied target, physical carrier, and window length in cycles.
/// A bare `#[kernel]` function taking `(carrier: i64, window_cycles: i64)` fits this callback.
/// The returned kernel must use that target and fit its fixed operations within
/// the window. Drive fills can borrow other idle drive lines. A reading fill
/// can use held drive and readout lines and send unanswered classical requests.
pub type IdleFill<'a> =
    dyn for<'target> Fn(&'target Target, i64, i64) -> BuildResult<Kernel<'target>> + 'a;

/// Like [`IdleFill`], with the carrier's zero-based stagger colour as the final argument.
pub type StaggeredIdleFill<'a> =
    dyn for<'target> Fn(&'target Target, i64, i64, usize) -> BuildResult<Kernel<'target>> + 'a;

/// Where a fill shorter than its idle interval is placed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IdleAlign {
    /// Place the recorded fill at the start of the interval.
    Start,
    /// Centre the recorded fill and round its offset down to the common line grid.
    #[default]
    Center,
    /// Place the recorded fill against the end of the interval.
    End,
}

/// Select and optionally fill the idle intervals of a fixed, flat schedule.
#[doc = include_str!("../python_links/compiler/IdleReplacement.md")]
#[derive(Clone, Copy, Default)]
pub struct IdleReplacement<'a> {
    /// Inclusive minimum number of idle cycles.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/threshold_cycles.md")]
    pub threshold_cycles: i64,
    /// Physical carriers to consider. None considers every drive line.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/qudits.md")]
    pub qudits: Option<&'a [i64]>,
    /// Placement of a fill that is shorter than the idle interval.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/align.md")]
    pub align: IdleAlign,
    /// Include intervals that start with the program.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/leading.md")]
    pub leading: bool,
    /// Include intervals that end with the program.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/trailing.md")]
    pub trailing: bool,
    /// A fixed drive fill or a synchronized readout and conditional reset drive.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/fill.md")]
    pub fill: Option<&'a IdleFill<'a>>,
}

/// A centred drive fill whose pattern can differ by carrier or carrier group.
#[doc = include_str!("../python_links/compiler/StaggeredIdleReplacement.md")]
#[derive(Clone, Copy)]
pub struct StaggeredIdleReplacement<'a> {
    /// Inclusive minimum number of idle cycles.
    pub threshold_cycles: i64,
    /// Physical carriers to consider. None considers every drive line.
    pub qudits: Option<&'a [i64]>,
    /// Each group takes one colour. Every carrier left out of these groups has its own node.
    pub groups: &'a [&'a [i64]],
    /// Include intervals that start with the program.
    pub leading: bool,
    /// Include intervals that end with the program.
    pub trailing: bool,
    /// Callback recording the fill for a carrier, window length, and colour.
    pub fill: &'a StaggeredIdleFill<'a>,
}

impl<'a> StaggeredIdleReplacement<'a> {
    /// Create a centred rule that colours each carrier individually.
    pub fn new(fill: &'a StaggeredIdleFill<'a>) -> Self {
        Self {
            threshold_cycles: 0,
            qudits: None,
            groups: &[],
            leading: false,
            trailing: false,
            fill,
        }
    }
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
    /// The callback produced no drives or readouts.
    EmptyFill,
    /// The readout fill does not fit in the available window.
    ReadoutDoesNotFit,
    /// A readout line used by the fill is unavailable in the window.
    ReadoutUnavailable,
    /// A reading fill would change authored timing or violate a controller limit.
    ResetRefused,
    /// Another carrier used by the fill is busy during part of the window.
    OtherCarrierBusy(i64),
    /// The window shares a drive line's idle interval with another fill.
    ConflictingFill(i64),
}

/// A zero-based stagger colour and the number of colours used by the rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleColour {
    /// Zero-based colour assigned to this carrier or group.
    pub index: usize,
    /// Number of colours used by the rule.
    pub count: usize,
}

/// One idle interval reported by a replacement rule.
#[doc = include_str!("../python_links/compiler/IdleWindow.md")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleWindow {
    /// Idle interval considered for the fill.
    pub interval: IdleInterval,
    /// Whether the rule placed a fill or why it skipped the interval.
    pub status: IdleWindowStatus,
    /// Absolute cycle at which the recorded fill starts, when it placed operations.
    #[doc = include_str!("../python_links/compiler/IdleWindow/fill_start_cycles.md")]
    pub fill_start_cycles: Option<i64>,
    /// The colour of a placed staggered fill.
    pub colour: Option<IdleColour>,
}

/// The concrete schedule and the windows considered for that call.
#[derive(Clone, Debug)]
pub struct IdleOutcome {
    /// Concrete schedule after placing eligible fills.
    pub schedule: Scheduled,
    /// Candidate intervals and their dispositions.
    #[doc = include_str!("../python_links/compiler/IdleOutcome/windows.md")]
    pub windows: Vec<IdleWindow>,
}

/// Failure while identifying idle intervals or constructing their fills.
#[derive(Debug)]
#[non_exhaustive]
pub enum IdleReplacementError {
    /// A fill callback failed while recording its kernel.
    Build(BuildError),
    /// Compilation or specialization of a fill failed.
    Compile(CompileError),
    /// An underlying Pulse operation failed.
    Native(Error),
    /// A target or control-system property could not be resolved.
    System(SystemError),
    /// The fill uses an unsupported operation, placement, or configuration.
    InvalidFill(&'static str),
}

impl fmt::Display for IdleReplacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(error) => error.fmt(f),
            Self::Compile(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
            Self::System(error) => error.fmt(f),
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

impl From<SystemError> for IdleReplacementError {
    fn from(error: SystemError) -> Self {
        Self::System(error)
    }
}

type IdleResult<T> = Result<T, IdleReplacementError>;

struct RecordedFill {
    bytes: Vec<u8>,
    qudit: i64,
    start_cycles: i64,
    end_cycles: i64,
    sites: usize,
    pulses: usize,
    readout: bool,
    other_qudits: BTreeSet<i64>,
    readout_qudits: BTreeSet<i64>,
}

#[derive(Clone, Copy)]
enum Fill<'a> {
    Ordinary(&'a IdleFill<'a>),
    Staggered(&'a StaggeredIdleFill<'a>, usize),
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
    #[doc = include_str!("../python_links/compiler/Scheduled/replace_idle_rules.md")]
    pub fn replace_idle_rules(
        &self,
        target: &Target,
        rules: &[IdleReplacement<'_>],
    ) -> IdleResult<IdleOutcome> {
        self.replace_idle_impl(target, rules, None)
    }

    /// Place centred drive fills coloured by the system's pairwise ZZ rates.
    /// Supply the inline system whose target was used to compile this schedule.
    pub fn replace_staggered_idle(
        &self,
        system: &QuantumSystem,
        rule: &StaggeredIdleReplacement<'_>,
    ) -> IdleResult<IdleOutcome> {
        if system.qudits().is_empty() {
            return Err(IdleReplacementError::InvalidFill(
                "staggered idle replacement needs an inline quantum system",
            ));
        }
        if rule.qudits.is_some_and(|qudits| {
            qudits.is_empty() || qudits.iter().any(|&qudit| system.qudit(qudit).is_none())
        }) {
            return Err(IdleReplacementError::InvalidFill(
                "staggered idle replacement needs nonempty, known carriers when selected",
            ));
        }
        let target = system.target()?;
        let base = IdleReplacement {
            threshold_cycles: rule.threshold_cycles,
            qudits: rule.qudits,
            leading: rule.leading,
            trailing: rule.trailing,
            ..IdleReplacement::default()
        };
        self.replace_idle_impl(&target, &[base], Some((system, rule)))
    }

    fn replace_idle_impl(
        &self,
        target: &Target,
        rules: &[IdleReplacement<'_>],
        staggered: Option<(&QuantumSystem, &StaggeredIdleReplacement<'_>)>,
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
        let authored_branches = authored
            .sites
            .iter()
            .any(|site| matches!(site.kind, SiteKind::Branch { .. }));
        let intervals = fixed_idle_intervals(&authored, min_cycles, None, true)?;
        let colours = staggered
            .map(|(system, staggered)| {
                let allowed = authored
                    .lines
                    .iter()
                    .filter(|line| line.role == SiteLineRole::Drive)
                    .filter_map(|line| line.carrier)
                    .filter(|qudit| qudits.is_none_or(|selected| selected.contains(qudit)))
                    .collect();
                stagger::colours(system, &allowed, staggered.groups)
                    .map_err(IdleReplacementError::InvalidFill)
            })
            .transpose()?;
        let syncs = line_syncs(&authored, SiteLineRole::Drive)?;
        let readout_syncs = line_syncs(&authored, SiteLineRole::Readout)?;
        let mut windows = Vec::new();
        let mut recorded = Vec::new();
        let mut claims = BTreeMap::<i64, Vec<(usize, IdleInterval)>>::new();
        for span in intervals
            .iter()
            .copied()
            .filter(|span| qudits.is_none_or(|carriers| carriers.contains(&span.qudit)))
        {
            let rule = by_qudit.get(&span.qudit).copied().unwrap_or(first);
            let colour = colours.as_ref().map(|colours| IdleColour {
                index: colours.carriers[&span.qudit],
                count: colours.count,
            });
            let fill = staggered
                .zip(colour)
                .map(|((_, rule), colour)| Fill::Staggered(rule.fill, colour.index))
                .or_else(|| rule.fill.map(Fill::Ordinary));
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
                let leading = if authored_branches { interval } else { span }.start_cycles == 0;
                let trailing =
                    if authored_branches { interval } else { span }.end_cycles == duration;
                let (mut status, mut placement) = match fill {
                    _ if leading && !rule.leading => (IdleWindowStatus::Leading, None),
                    _ if trailing && !rule.trailing => (IdleWindowStatus::Trailing, None),
                    None => (IdleWindowStatus::NoFill, None),
                    Some(fill) => record(target, interval, rule.align, fill)?,
                };
                if let Some(fill) = &placement {
                    if fill.readout_qudits.iter().any(|&qudit| {
                        !readout_available(
                            &authored,
                            IdleInterval { qudit, ..interval },
                            &readout_syncs,
                        )
                    }) {
                        status = IdleWindowStatus::ReadoutUnavailable;
                        placement = None;
                    } else if let Err(busy) = claim_fill_lines(
                        windows.len(),
                        interval,
                        fill,
                        &intervals,
                        &syncs,
                        &mut claims,
                    ) {
                        status = IdleWindowStatus::OtherCarrierBusy(busy);
                        placement = None;
                    }
                }
                windows.push(IdleWindow {
                    interval,
                    status,
                    fill_start_cycles: placement.as_ref().map(|fill| fill.start_cycles),
                    colour: placement.as_ref().and(colour),
                });
                if let Some(fill) = placement {
                    recorded.push((windows.len() - 1, fill));
                }
            }
        }
        reject_shared_fills(claims, &mut windows);
        recorded.retain(|(index, _)| windows[*index].status == IdleWindowStatus::Filled);
        if recorded.is_empty() {
            return Ok(IdleOutcome {
                schedule: self.clone(),
                windows,
            });
        }
        let fills: Vec<_> = recorded.iter().map(|(_, fill)| fill).collect();
        let schedule = match self.place_idle_fills(target, &authored, duration, &fills) {
            Err(error) if fills.iter().any(|fill| fill.readout) && reading_fill_refused(&error) => {
                let mut accepted: Vec<_> = fills.into_iter().filter(|fill| !fill.readout).collect();
                let mut schedule = self.place_idle_fills(target, &authored, duration, &accepted)?;
                for (index, fill) in recorded.iter().filter(|(_, fill)| fill.readout) {
                    accepted.push(fill);
                    match self.place_idle_fills(target, &authored, duration, &accepted) {
                        Ok(placed) => schedule = placed,
                        Err(error) if reading_fill_refused(&error) => {
                            accepted.pop();
                            windows[*index].status = IdleWindowStatus::ResetRefused;
                            windows[*index].fill_start_cycles = None;
                            windows[*index].colour = None;
                        }
                        Err(error) => return Err(error),
                    }
                }
                schedule
            }
            result => result?,
        };
        Ok(IdleOutcome { schedule, windows })
    }

    fn place_idle_fills(
        &self,
        target: &Target,
        authored: &SiteTree,
        duration: i64,
        fills: &[&RecordedFill],
    ) -> IdleResult<Self> {
        if fills.is_empty() {
            return Ok(self.clone());
        }
        let inputs: Vec<_> = fills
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
        schedule.callback_source = None;
        schedule.loaded = None;
        check_schedule(
            &schedule.module,
            schedule.schedule.readout_latency,
            TargetControllerLimits::for_target(target).as_ref(),
        )?;
        let replaced = schedule.module.site_tree()?;
        let added_sites = fills.iter().map(|fill| fill.sites).sum();
        let added_pulses = fills.iter().map(|fill| fill.pulses).sum();
        if schedule.duration_cycles()? != duration
            || !authored_stays(authored, &replaced, added_sites)
            || !pulses_stay(&self.detail()?, &schedule.detail()?, added_pulses)
        {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill changed the authored schedule",
            ));
        }
        Ok(schedule)
    }
}

fn reading_fill_refused(error: &IdleReplacementError) -> bool {
    match error {
        IdleReplacementError::Native(error) => matches!(
            error.kind(),
            ErrorKind::ControllerLimit | ErrorKind::Timing | ErrorKind::InvalidValue
        ),
        IdleReplacementError::InvalidFill(reason) => {
            *reason == "an idle fill changed the authored schedule"
        }
        _ => false,
    }
}

fn claim_fill_lines(
    window: usize,
    anchor: IdleInterval,
    fill: &RecordedFill,
    available: &[IdleInterval],
    syncs: &BTreeMap<i64, BTreeSet<i64>>,
    claims: &mut BTreeMap<i64, Vec<(usize, IdleInterval)>>,
) -> Result<(), i64> {
    let mut companions = Vec::with_capacity(fill.other_qudits.len());
    for &qudit in &fill.other_qudits {
        let start = available
            .partition_point(|span| (span.qudit, span.end_cycles) <= (qudit, anchor.start_cycles));
        let Some(mut span) = available.get(start).copied().filter(|span| {
            span.qudit == qudit
                && span.start_cycles <= anchor.start_cycles
                && span.end_cycles >= anchor.end_cycles
        }) else {
            return Err(qudit);
        };
        if let Some(syncs) = syncs.get(&qudit) {
            if syncs
                .range((Excluded(anchor.start_cycles), Excluded(anchor.end_cycles)))
                .next()
                .is_some()
            {
                return Err(qudit);
            }
            if let Some(&start) = syncs.range(..=anchor.start_cycles).next_back() {
                span.start_cycles = span.start_cycles.max(start);
            }
            if let Some(&end) = syncs.range(anchor.end_cycles..).next() {
                span.end_cycles = span.end_cycles.min(end);
            }
        }
        companions.push(span);
    }
    for interval in std::iter::once(anchor).chain(companions) {
        claims
            .entry(interval.qudit)
            .or_default()
            .push((window, interval));
    }
    Ok(())
}

fn reject_shared_fills(
    claims: BTreeMap<i64, Vec<(usize, IdleInterval)>>,
    windows: &mut [IdleWindow],
) {
    for (qudit, mut uses) in claims {
        uses.sort_unstable_by_key(|(_, span)| span.start_cycles);
        for (position, &(first, left)) in uses.iter().enumerate() {
            for &(second, _) in uses[position + 1..]
                .iter()
                .take_while(|(_, right)| right.start_cycles < left.end_cycles)
            {
                let first_borrows = windows[first].interval.qudit != qudit;
                let second_borrows = windows[second].interval.qudit != qudit;
                for index in [
                    second_borrows.then_some(first),
                    first_borrows.then_some(second),
                ]
                .into_iter()
                .flatten()
                {
                    windows[index].status = IdleWindowStatus::ConflictingFill(qudit);
                    windows[index].fill_start_cycles = None;
                    windows[index].colour = None;
                }
            }
        }
    }
}

fn line_syncs(tree: &SiteTree, role: SiteLineRole) -> IdleResult<BTreeMap<i64, BTreeSet<i64>>> {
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
                if let Some(qudit) = spec.carrier.filter(|_| spec.role == role) {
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

fn readout_available(
    tree: &SiteTree,
    interval: IdleInterval,
    syncs: &BTreeMap<i64, BTreeSet<i64>>,
) -> bool {
    if let Some(cycles) = syncs.get(&interval.qudit) {
        return cycles
            .range((
                Excluded(interval.start_cycles),
                Excluded(interval.end_cycles),
            ))
            .next()
            .is_none();
    }
    // An ordinary readout can also hold the line without a synchronization.
    tree.sites.iter().any(|site| {
        site.line
            .and_then(|index| tree.lines.get(index))
            .is_some_and(|line| {
                line.role == SiteLineRole::Readout && line.carrier == Some(interval.qudit)
            })
    })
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
    fill: Fill<'_>,
) -> IdleResult<(IdleWindowStatus, Option<RecordedFill>)> {
    let carrier = interval.qudit;
    if carrier < 0 || target.carrier_ids().binary_search(&carrier).is_err() {
        return Err(BuildError::InvalidInput("qudit index is not a physical carrier").into());
    }
    let length = interval.end_cycles - interval.start_cycles;
    let mut kernel = match fill {
        Fill::Ordinary(fill) => fill(target, carrier, length),
        Fill::Staggered(fill, colour) => fill(target, carrier, length, colour),
    }?;
    if !std::ptr::eq(target, kernel.target) {
        return Err(IdleReplacementError::InvalidFill(
            "an idle fill must use its supplied target",
        ));
    }
    // Keep the donor's internal symbol independent of the factory's function name.
    kernel.name = Ok(c"idle_fill".to_owned());
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let donor = compile(&kernel, &options)?.lower(&[])?;
    let tree = donor.module.site_tree()?;
    let reads_out = tree
        .sites
        .iter()
        .any(|site| matches!(site.operation.as_str(), "readout" | "pulse.readout"));
    // The submit may begin at the end of a reading fill's physical window.
    let fill_duration = if reads_out {
        tree.sites.iter().try_fold(0, |end, site| {
            if !matches!(site.kind, SiteKind::Timed) {
                return Ok(end);
            }
            site.start_cycles
                .zip(site.duration_cycles)
                .and_then(|(start, duration)| start.checked_add(duration))
                .map(|stop| end.max(stop))
                .ok_or(IdleReplacementError::InvalidFill(
                    "a reading idle fill needs fixed timing",
                ))
        })?
    } else {
        donor.duration_cycles()?
    };
    if fill_duration > length {
        if reads_out {
            return Ok((IdleWindowStatus::ReadoutDoesNotFit, None));
        }
        return Err(IdleReplacementError::InvalidFill(
            "the fill is longer than its idle interval",
        ));
    }
    let mut drives = 0;
    let mut readouts = 0;
    let mut carriers = BTreeSet::new();
    let mut readout_qudits = BTreeSet::new();
    if reads_out {
        for line in &tree.lines {
            match (line.role, line.carrier) {
                (SiteLineRole::Drive, Some(qudit)) => {
                    carriers.insert(qudit);
                }
                (SiteLineRole::Readout, Some(qudit)) => {
                    readout_qudits.insert(qudit);
                }
                _ => {
                    return Err(IdleReplacementError::InvalidFill(
                        "a reading idle fill needs ordinary drive and readout lines",
                    ));
                }
            }
        }
    }
    for site in &tree.sites {
        let operation = site
            .operation
            .strip_prefix("pulse.")
            .unwrap_or(&site.operation);
        if reads_out && matches!(site.kind, SiteKind::Sync(_) | SiteKind::Branch { .. }) {
            continue;
        }
        if !matches!(site.kind, SiteKind::Timed) || site.variable {
            return Err(IdleReplacementError::InvalidFill(
                "idle fills need fixed drives, waits, or an active reset",
            ));
        }
        let Some(line) = site.line.and_then(|index| tree.lines.get(index)) else {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill must use ordinary drive lines",
            ));
        };
        match (line.role, line.carrier, operation) {
            (SiteLineRole::Drive, Some(qudit), "drive" | "wait") => {
                carriers.insert(qudit);
                drives += usize::from(operation == "drive");
            }
            (SiteLineRole::Readout, Some(_), "readout") if reads_out => {
                readouts += 1;
            }
            (SiteLineRole::Readout, Some(_), "wait") if reads_out => {}
            _ => {
                return Err(IdleReplacementError::InvalidFill(
                    "idle fills support fixed drive-line pulses and waits",
                ));
            }
        }
    }
    if !carriers.remove(&carrier) && (reads_out || !carriers.is_empty()) {
        return Err(IdleReplacementError::InvalidFill(
            "an idle fill must use its selected carrier's drive line",
        ));
    }
    if drives + readouts == 0 {
        return Ok((IdleWindowStatus::EmptyFill, None));
    }
    let lines = std::iter::once(carrier)
        .chain(carriers.iter().copied())
        .map(|qudit| (qudit, LineRole::Drive))
        .chain(
            readout_qudits
                .iter()
                .map(|&qudit| (qudit, LineRole::Readout)),
        );
    let grid = common_fill_grid(target, lines)?;
    let slack = length - fill_duration;
    let extra = match align {
        IdleAlign::Start => 0,
        IdleAlign::Center => slack / 2 / grid * grid,
        IdleAlign::End => slack,
    };
    let sites = tree
        .sites
        .iter()
        .filter(|site| !matches!(site.operation.as_str(), "wait" | "pulse.wait"))
        .count();
    Ok((
        IdleWindowStatus::Filled,
        Some(RecordedFill {
            bytes: donor.serialize()?,
            qudit: carrier,
            start_cycles: interval.start_cycles + extra,
            end_cycles: interval.end_cycles,
            sites,
            pulses: drives + readouts,
            readout: reads_out,
            other_qudits: carriers,
            readout_qudits,
        }),
    ))
}

fn common_fill_grid(
    target: &Target,
    lines: impl Iterator<Item = (i64, LineRole)>,
) -> IdleResult<i64> {
    let invalid = || {
        IdleReplacementError::InvalidFill("the fill line grid is outside the program cycle range")
    };
    let mut grid = 1_u64;
    for (carrier, role) in lines {
        let stride = target
            .line_grid(carrier, role)
            .map_or(1, |line| line.grid_cycles.max(1));
        let (mut a, mut b) = (grid, stride);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        grid = (grid / a).checked_mul(stride).ok_or_else(invalid)?;
    }
    i64::try_from(grid).map_err(|_| invalid())
}

fn authored_stays(before: &SiteTree, after: &SiteTree, added_sites: usize) -> bool {
    let authored = |operation: &str| !matches!(operation, "wait" | "pulse.wait");
    let original = before.sites.iter().filter(|site| authored(&site.operation));
    let updated: Vec<_> = after
        .sites
        .iter()
        .filter(|site| authored(&site.operation))
        .collect();
    if original.clone().count() + added_sites != updated.len() {
        return false;
    }
    let mut updated = updated.into_iter();
    original.into_iter().all(|old| {
        updated.by_ref().any(|new| {
            let same_kind = match (&old.kind, &new.kind) {
                (
                    SiteKind::Branch {
                        then_arm: first,
                        else_arm: second,
                    },
                    SiteKind::Branch { then_arm, else_arm },
                ) => first.len() == then_arm.len() && second.len() == else_arm.len(),
                _ => new.kind == old.kind,
            };
            same_kind
                && new.operation == old.operation
                && new.line == old.line
                && new.tone == old.tone
                && new.start_cycles == old.start_cycles
                && new.duration_cycles == old.duration_cycles
                && new.number == old.number
        })
    })
}

fn pulses_stay(before: &Detail, after: &Detail, added_pulses: usize) -> bool {
    fn shape<'a>(detail: &'a Detail, pulse: &Pulse) -> Option<&'a crate::export::Waveform> {
        pulse.waveform.and_then(|index| detail.waveform(index))
    }
    if before.lines != after.lines || before.pulses.len() + added_pulses != after.pulses.len() {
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
