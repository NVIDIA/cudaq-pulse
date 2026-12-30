// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::TAU,
    ops::Range,
    sync::Arc,
};

use serde_json::Value;

use super::ScheduleTarget;
use super::backend_limits::{
    InstructionBudget, PhysicalLine, backend_budget, has_instruction_limits, has_named_outputs,
    physical_limit,
};
use crate::{
    Error, Module, Scheduled,
    backends::{Backend, FlatProgram},
    controller::{ProgramCut, Shot, ShotTones},
    export::{
        ControllerEvent, ControllerLine, ControllerProgram, EventKind, ExportOptions, LineRole,
    },
    module::{InstructionEvent, InstructionKind},
    system::ControllerConfiguration,
};

mod total_instructions;
pub(crate) use total_instructions::check_total_instructions;

const END: i64 = 1 << 62;
const MAX_BACKTRACK_WINDOWS: usize = 64;
const TONE_FACT: &str = "whether a line's tone keeps its phase from one program to the next (Shot.tones_across_programs is not stated)";

pub(crate) fn has_limits(control: &Value) -> bool {
    controller_limits(control)
        .any(|limits| total_instructions::configured(limits) || has_instruction_limits(limits))
}

fn controller_limits(control: &Value) -> impl Iterator<Item = &Value> {
    control["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|controller| &controller["limits"])
}

#[derive(Debug)]
pub(super) struct ProgramSplit {
    starts: Box<[i64]>,
    pieces: Box<[Scheduled]>,
    gap_ns: f64,
    explicit_shot: Option<Shot>,
}

struct WindowCutter<'a> {
    program: &'a Scheduled,
    gap_ns: f64,
    restart: bool,
    tones: BTreeMap<i64, BTreeMap<i64, (f64, i64)>>,
}

impl WindowCutter<'_> {
    fn tones_at(&mut self, start: i64) -> Result<&BTreeMap<i64, (f64, i64)>, Error> {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.tones.entry(start) {
            entry.insert(self.program.module.window_tones(start)?);
        }
        Ok(&self.tones[&start])
    }

    fn piece(&mut self, starts: &[i64], end: i64) -> Result<Scheduled, Error> {
        let start = *starts.last().expect("program start includes cycle zero");
        let gap_ns = self.gap_ns;
        let mut phases = BTreeMap::new();
        if start > 0 {
            let last = self.tones_at(start)?.clone();
            for &cut in &starts[1..] {
                for (&tone, &(detuning, _)) in self.tones_at(cut)? {
                    if last
                        .get(&tone)
                        .map_or(-1, |&(_, previous_phase)| previous_phase)
                        < cut
                    {
                        *phases.entry(tone).or_default() += TAU * detuning * gap_ns * 1e-9;
                    }
                }
            }
        }
        let restart = self.restart.then(|| {
            start as f64 / self.program.clock_ghz + (starts.len() - 1) as f64 * self.gap_ns
        });
        let module = self
            .program
            .module
            .program_window(start, end, &phases, restart)?;
        let mut piece = self.program.clone();
        piece.module = Arc::new(module);
        piece.loaded = None;
        piece.clear_compiled_binding();
        piece.prepared_source = None;
        Ok(piece)
    }
}

impl Scheduled {
    /// The programs the controller plays in order during one shot.
    #[doc = include_str!("../python_links/compiler/Scheduled/programs.md")]
    pub fn programs(&self) -> &[Self] {
        self.target
            .split_programs
            .as_ref()
            .map_or(std::slice::from_ref(self), |split| &split.pieces)
    }

    /// The start cycle of each program on the original schedule.
    #[doc = include_str!("../python_links/compiler/Scheduled/program_starts.md")]
    pub fn program_starts(&self) -> &[i64] {
        self.target
            .split_programs
            .as_ref()
            .map_or(&[0], |split| &split.starts)
    }

    /// Cut this schedule at explicit cycles using the controller's shot rules.
    /// Each piece starts at cycle zero and preserves the original measurement
    /// iteration coordinates. A cut through an operation or a dependency is refused.
    /// Rebinding rebuilds the pieces at these cuts. A cut that no longer fits
    /// the rebound schedule returns an error.
    pub fn with_program_cuts(&self, cuts: &[i64], shot: &Shot) -> Result<Self, Error> {
        let mut base = self.clone();
        if base.target.split_programs.is_some() {
            Arc::make_mut(&mut base.target).split_programs = None;
        }
        if cuts.is_empty() {
            return Ok(base);
        }
        let end = self.duration_cycles()?;
        if cuts[0] <= 0
            || cuts[cuts.len() - 1] >= end
            || cuts.windows(2).any(|ends| ends[0] >= ends[1])
        {
            return Err(Error::InvalidShotTiming(
                "program cuts must increase strictly inside the schedule".into(),
            ));
        }
        let (gap, restart) = window_options(shot, self)?;
        if shot
            .options()
            .programs_per_shot
            .is_some_and(|most| cuts.len() as u64 >= most)
        {
            return Err(Error::InvalidShotTiming(
                "the cuts require more programs than the controller allows in one shot".into(),
            ));
        }
        let mut cutter = WindowCutter {
            program: &base,
            gap_ns: gap,
            restart,
            tones: BTreeMap::new(),
        };
        let starts = std::iter::once(0)
            .chain(cuts.iter().copied())
            .collect::<Box<[i64]>>();
        let ends = cuts.iter().copied().chain(std::iter::once(END));
        let pieces = ends
            .enumerate()
            .map(|(index, end)| cutter.piece(&starts[..=index], end))
            .collect::<Result<Box<[Scheduled]>, _>>()?;
        Ok(base.with_program_split(ProgramSplit {
            starts,
            pieces,
            gap_ns: gap,
            explicit_shot: Some(shot.clone()),
        }))
    }

    fn with_program_split(mut self, split: ProgramSplit) -> Self {
        Arc::make_mut(&mut self.target).split_programs = Some(Arc::new(split));
        self
    }

    pub(super) fn split_gap_ns(&self) -> Option<f64> {
        self.target
            .split_programs
            .as_ref()
            .map(|split| split.gap_ns)
    }

    pub(super) fn binding_target(&self) -> Arc<ScheduleTarget> {
        let mut target = Arc::clone(&self.target);
        if target.split_programs.is_some() {
            Arc::make_mut(&mut target).split_programs = None;
        }
        target
    }

    pub(super) fn explicit_program_cuts(&self) -> Option<(&[i64], &Shot)> {
        let split = self.target.split_programs.as_deref()?;
        Some((&split.starts[1..], split.explicit_shot.as_ref()?))
    }

    pub(super) fn rebuild_explicit_program_cuts(
        &self,
        cuts: &[i64],
        shot: &Shot,
        check_instruction_limits: bool,
    ) -> Result<Self, Error> {
        let rebound = self.with_program_cuts(cuts, shot)?;
        if !check_instruction_limits || !self.target().has_instruction_limits() {
            return Ok(rebound);
        }
        let mut violations = total_instructions::violations(self)?;
        for (index, piece) in rebound.programs().iter().enumerate() {
            violations.extend(
                instruction_violations(piece)?
                    .into_iter()
                    .map(|problem| format!("program {index}: {problem}")),
            );
        }
        if violations.is_empty() {
            Ok(rebound)
        } else {
            Err(self.instruction_limit_error(violations))
        }
    }

    pub(super) fn apply_instruction_limits(mut self) -> Result<Self, Error> {
        if let Some(split) = self.target.split_programs.as_deref() {
            if let Some(shot) = &split.explicit_shot {
                return self.rebuild_explicit_program_cuts(&split.starts[1..], shot, true);
            }
            Arc::make_mut(&mut self.target).split_programs = None;
        }
        if !self.target().has_instruction_limits() {
            return Ok(self);
        }
        let mut violations = total_instructions::violations(&self)?;
        let Some((program, limit)) = configured_line_budget(&self)? else {
            return if violations.is_empty() {
                Ok(self)
            } else {
                Err(self.instruction_limit_error(violations))
            };
        };
        if !violations.is_empty() {
            violations.extend(limit.violations);
            return Err(self.instruction_limit_error(violations));
        }
        if limit.violations.is_empty() {
            return Ok(self);
        }
        self.split_overrun(&program, limit, &|piece| {
            Ok(total_instructions::violations(piece)?.is_empty()
                && instruction_budget(piece)?.1.violations.is_empty())
        })
    }

    pub(super) fn apply_backend_instruction_limits(
        self,
        controller: usize,
        backend: &impl Backend,
    ) -> Result<Self, Error> {
        let Some(budget) = backend_budget(&self, controller, backend)? else {
            return self.apply_instruction_limits();
        };
        let mut violations = total_instructions::violations(&self)?;
        if !violations.is_empty() {
            violations.extend(budget.violations);
            return Err(self.instruction_limit_error(violations));
        }
        if budget.violations.is_empty() {
            return Ok(self);
        }
        let program = controller_program(&self)?;
        self.split_overrun(&program, budget, &|piece| {
            if !total_instructions::violations(piece)?.is_empty() {
                return Ok(false);
            }
            let budget = match backend_budget(piece, controller, backend)? {
                Some(budget) => budget,
                None => instruction_budget(piece)?.1,
            };
            Ok(budget.violations.is_empty())
        })
    }

    fn controller_shot(&self, controller: usize) -> Option<Shot> {
        self.target()
            .shot_hardware
            .as_ref()
            .and_then(|hardware| hardware.controller_shot(controller))
            .cloned()
            .or_else(|| {
                Shot::from_dict(
                    &self.target().export_control_system()["controllers"][controller]["shot"],
                )
                .ok()
            })
    }

    fn instruction_limit_error(&self, violations: Vec<String>) -> Error {
        let system = self.target().export_control_system()["controllers"]
            .as_array()
            .is_none_or(|controllers| controllers.len() != 1);
        crate::controller::limit_error(violations, system)
    }

    fn split_overrun(
        self,
        program: &ControllerProgram,
        limit: InstructionBudget,
        check: &dyn Fn(&Scheduled) -> Result<bool, Error>,
    ) -> Result<Self, Error> {
        let attempt = find_programs(&self, program, limit.least, check);
        match attempt {
            Ok(split) => Ok(self.with_program_split(split)),
            Err(Error::InvalidShotTiming(reason)) => {
                let mut violations = limit.violations;
                violations.push(format!(
                    "the program is not split into programs that fit: {reason}"
                ));
                Err(crate::controller::limit_error(violations, true))
            }
            Err(error) => Err(error),
        }
    }
}

fn window_options(shot: &Shot, program: &Scheduled) -> Result<(f64, bool), Error> {
    let gap = shot.options().program_gap.ok_or_else(|| {
        Error::InvalidShotTiming("a split shot needs the controller's program gap".into())
    })?;
    let restart = shot.options().tones_across_programs == Some(ShotTones::Restart);
    if restart && program.target().has_own_carrier() {
        return Err(Error::InvalidShotTiming(
            "restarting oscillators between programs needs absolute frequencies".into(),
        ));
    }
    Ok((gap, restart))
}

fn controller_program(scheduled: &Scheduled) -> Result<ControllerProgram, Error> {
    let bytes = scheduled.export_v2(&ExportOptions::new("", scheduled.target()))?;
    ControllerProgram::from_bytes(&bytes)
        .map_err(|_| Error::InvalidExport("could not read the program's instruction counts"))
}

fn configured_line_budget(
    scheduled: &Scheduled,
) -> Result<Option<(ControllerProgram, InstructionBudget)>, Error> {
    controller_limits(scheduled.target().export_control_system())
        .any(has_instruction_limits)
        .then(|| instruction_budget(scheduled))
        .transpose()
}

fn instruction_budget(
    scheduled: &Scheduled,
) -> Result<(ControllerProgram, InstructionBudget), Error> {
    let target = scheduled.target();
    let control = target.export_control_system();
    let controllers = control["controllers"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut line_places = controllers
        .iter()
        .any(|row| has_named_outputs(&row["limits"]))
        .then(Vec::new);
    let program = if let Some(places) = &mut line_places {
        let bytes = scheduled.module.export_with_line_places(
            &ExportOptions::new("", target),
            scheduled.schedule.policy,
            None,
            Some(places),
        )?;
        ControllerProgram::from_bytes(&bytes)
            .map_err(|_| Error::InvalidExport("could not read the program's instruction counts"))?
    } else {
        controller_program(scheduled)?
    };
    let mut counts = BTreeMap::new();
    count_events(&program.events, 1, None, &mut counts);
    let mut budget = InstructionBudget::default();
    for (controller, row) in controllers.iter().enumerate() {
        let limits = &row["limits"];
        if !has_instruction_limits(limits) {
            continue;
        }
        let runs_loops = limits["supports"]
            .as_array()
            .is_none_or(|kinds| kinds.iter().any(|kind| kind.as_str() == Some("loop")));
        let mut physical = BTreeMap::<(&str, usize), (PhysicalLine<'_>, LineCount)>::new();
        for line in &program.lines {
            let role = match line.role {
                LineRole::Drive => "drive",
                LineRole::Readout => "readout",
                LineRole::Coupling => "coupling",
            };
            let Some(&carrier) = line.qudits.first() else {
                continue;
            };
            if role != "coupling"
                && controllers.len() > 1
                && !control["line_owners"].as_array().is_some_and(|owners| {
                    owners.iter().any(|owner| {
                        owner["role"].as_str() == Some(role)
                            && owner["qudit"].as_i64() == Some(carrier)
                            && owner["controller"].as_u64() == Some(controller as u64)
                    })
                })
            {
                continue;
            }
            let Some(physical_line) =
                compact_line_limit(line, role, limits, line_places.as_deref())?
            else {
                continue;
            };
            let Some(played) = counts.get(&line.line) else {
                continue;
            };
            let (_, count) = physical
                .entry((role, physical_line.index))
                .or_insert((physical_line, LineCount::default()));
            count.add(played);
        }
        let prefix = (controllers.len() > 1).then(|| row["name"].as_str().unwrap_or("controller"));
        for (line, played) in physical.into_values() {
            include_line_budget(&mut budget, line, played, runs_loops, prefix);
        }
    }
    Ok((program, budget))
}

fn compact_line_limit<'a>(
    line: &ControllerLine,
    role: &'a str,
    limits: &'a Value,
    places: Option<&[(i64, usize)]>,
) -> Result<Option<PhysicalLine<'a>>, Error> {
    if let Some(places) = places.filter(|_| line.role != LineRole::Coupling) {
        let (qudit, place) = places
            .get(line.line)
            .ok_or(Error::InvalidExport("native line has no placement"))?;
        Ok(physical_limit(
            role,
            std::slice::from_ref(qudit),
            limits,
            Some(*place),
        ))
    } else {
        Ok(physical_limit(role, &line.qudits, limits, None))
    }
}

pub(crate) fn check_line_instructions(
    module: &Module,
    configuration: ControllerConfiguration<'_>,
    runs_loops: bool,
) -> Result<Vec<String>, Error> {
    let limits = configuration.as_dict();
    if !has_instruction_limits(&limits) {
        return Ok(Vec::new());
    }
    let events = module.instruction_events()?;
    let mut counts = BTreeMap::new();
    count_instruction_events(&events, 0..events.len(), 1, true, None, &mut counts);
    let mut outputs = Vec::new();
    let mut indices = BTreeMap::new();
    for (index, line) in module.allocated_lines()?.into_iter().enumerate() {
        let role = match line.role {
            LineRole::Drive => "drive",
            LineRole::Readout => "readout",
            LineRole::Coupling => "coupling",
        };
        if let Some(played) = counts.get(&index)
            && let Some(output) = physical_limit(role, &line.qudits, &limits, Some(line.place))
        {
            let position = *indices.entry((role, output.index)).or_insert_with(|| {
                outputs.push((output, LineCount::default()));
                outputs.len() - 1
            });
            outputs[position].1.add(played);
        }
    }
    let mut budget = InstructionBudget::default();
    for (line, played) in outputs {
        include_line_budget(&mut budget, line, played, runs_loops, None);
    }
    Ok(budget.violations)
}

fn include_line_budget(
    budget: &mut InstructionBudget,
    line: PhysicalLine<'_>,
    played: LineCount,
    runs_loops: bool,
    controller: Option<&str>,
) {
    let count = if runs_loops {
        played.held
    } else {
        played.total
    };
    budget.least = budget.least.max(count.div_ceil(line.limit));
    if count <= line.limit {
        return;
    }
    let context = if runs_loops {
        ", a rolled loop's body counted once"
    } else {
        ""
    };
    let prefix = controller.map_or_else(String::new, |name| format!("{name}: "));
    let mut violation = format!(
        "{prefix}{}: {count} instructions{context}; the line holds at most {}",
        line.label(),
        line.limit,
    );
    if !runs_loops
        && let Some((trips, each)) = played
            .rounds
            .into_values()
            .max_by_key(|&(trips, each)| trips.saturating_mul(each))
        && each != 0
    {
        let fixed = played.total.saturating_sub(trips.saturating_mul(each));
        let fit = line.limit.saturating_sub(fixed) / each;
        violation.push_str(&format!(". It does not support 'loop', so the loop of {trips} rounds is unrolled for it: {each} per round on this line; at most {fit} rounds fit"));
    }
    budget.violations.push(violation);
}

fn count_instruction_events(
    events: &[InstructionEvent],
    range: Range<usize>,
    repeats: u64,
    first: bool,
    outer: Option<(usize, u64)>,
    counts: &mut BTreeMap<usize, LineCount>,
) {
    let mut index = range.start;
    while index < range.end {
        let event = &events[index];
        let lines = match &event.kind {
            InstructionKind::Loop {
                trips,
                first: begins_at_zero,
                end,
            } => {
                if *trips != 0 {
                    count_instruction_events(
                        events,
                        index + 1..*end,
                        repeats.saturating_mul(*trips),
                        first && *begins_at_zero && event.first_iteration,
                        outer.or(Some((index, *trips))),
                        counts,
                    );
                }
                index = *end;
                continue;
            }
            InstructionKind::Line { line, .. } => std::slice::from_ref(line),
            InstructionKind::Sync(lines) => lines.as_slice(),
            InstructionKind::Global { line } => line.as_slice(),
            InstructionKind::Submit { .. } | InstructionKind::Answer { .. } => &[],
        };
        for &line in lines {
            let count = counts.entry(line).or_default();
            count.total = count.total.saturating_add(repeats);
            count.held = count
                .held
                .saturating_add(u64::from(first && event.first_iteration));
            if let Some((loop_, trips)) = outer {
                let (_, each) = count.rounds.entry(loop_).or_insert((trips, 0));
                *each = each.saturating_add(repeats / trips);
            }
        }
        index += 1;
    }
}

pub(super) fn instruction_violations(scheduled: &Scheduled) -> Result<Vec<String>, Error> {
    let mut violations = total_instructions::violations(scheduled)?;
    if let Some((_, budget)) = configured_line_budget(scheduled)? {
        violations.extend(budget.violations);
    }
    Ok(violations)
}

#[derive(Default)]
struct LineCount {
    total: u64,
    held: u64,
    rounds: BTreeMap<usize, (u64, u64)>,
}

impl LineCount {
    fn add(&mut self, other: &Self) {
        self.total = self.total.saturating_add(other.total);
        self.held = self.held.saturating_add(other.held);
        for (&loop_, &(trips, held)) in &other.rounds {
            let (_, current) = self.rounds.entry(loop_).or_insert((trips, 0));
            *current = current.saturating_add(held);
        }
    }
}

fn count_events(
    events: &[ControllerEvent],
    repeats: u64,
    outer: Option<(usize, u64)>,
    counts: &mut BTreeMap<usize, LineCount>,
) {
    for (index, event) in events.iter().enumerate() {
        match event.kind {
            EventKind::Loop => {
                let trips = event
                    .trips
                    .and_then(|trips| u64::try_from(trips).ok())
                    .unwrap_or(0);
                if trips != 0 {
                    count_events(
                        &event.body,
                        repeats.saturating_mul(trips),
                        outer.or(Some((index, trips))),
                        counts,
                    );
                }
            }
            EventKind::Call | EventKind::Answer => (),
            kind => {
                let lines = if kind == EventKind::Sync {
                    event.lines.as_slice()
                } else {
                    event.line.as_slice()
                };
                for &line in lines {
                    let count = counts.entry(line).or_default();
                    count.total = count.total.saturating_add(repeats);
                    count.held = count.held.saturating_add(1);
                    if let Some((loop_, trips)) = outer {
                        let (_, held) = count.rounds.entry(loop_).or_insert((trips, 0));
                        *held = held.saturating_add(repeats / trips);
                    }
                }
            }
        }
    }
}

fn refusal(reason: impl Into<String>) -> Error {
    Error::InvalidShotTiming(reason.into())
}

fn find_programs(
    scheduled: &Scheduled,
    compact: &ControllerProgram,
    least: u64,
    check: &dyn Fn(&Scheduled) -> Result<bool, Error>,
) -> Result<ProgramSplit, Error> {
    let target = scheduled.target();
    let control = target.export_control_system();
    let rows = control["controllers"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if rows.len() != 1 {
        return Err(refusal("it plays on several controllers"));
    }
    if !compact.calls.is_empty() {
        return Err(refusal("it calls classical functions"));
    }
    if scheduled.rescheduled() {
        return Err(refusal("a wait's length is a float value"));
    }
    if !scheduled.timing()?.breaks.is_empty() {
        return Err(refusal("a wait's length is a runtime value"));
    }
    if target.native_control().has_line_delays() || scheduled.fine_delays().is_some() {
        return Err(refusal("its lines have delays"));
    }
    if !scheduled.carriers().is_empty() {
        return Err(refusal("it takes runtime qudits"));
    }
    let clocks = scheduled
        .clocks()
        .map_err(|error| refusal(error.to_string()))?;
    if clocks.as_ref().is_some_and(|clocks| {
        clocks
            .controllers()
            .iter()
            .any(|clock| clock.ratio() != [1, 1])
    }) {
        return Err(refusal("its controller has a clock of its own"));
    }
    let shot = scheduled.controller_shot(0).unwrap_or_default();
    let options = shot.options();
    let mut missing = Vec::new();
    if options.programs_per_shot.is_none() {
        missing.push("how many programs one shot runs (Shot.programs_per_shot)".to_string());
    }
    if options.program_gap.is_none() {
        missing.push("the time between programs (Shot.program_gap)".to_string());
    }
    if !missing.is_empty() {
        if options.tones_across_programs.is_none() {
            missing.push(format!(
                "{TONE_FACT}, where a tone plays on both sides of a cut"
            ));
        }
        return Err(refusal(format!(
            "the controller does not state {}",
            missing.join("; nor ")
        )));
    }
    let most = options
        .programs_per_shot
        .expect("the program count is stated");
    let (gap_ns, restart) = window_options(&shot, scheduled)?;
    if most < 2 {
        return Err(refusal(
            "its controller runs one program a shot (Shot.programs_per_shot is 1)",
        ));
    }
    if least > most {
        return Err(refusal(format!(
            "it needs at least {least} programs, and one shot runs {most} (Shot.programs_per_shot)"
        )));
    }
    let bytes = scheduled.export_v1(&ExportOptions::new("", target), None)?;
    let flat = FlatProgram::from_bytes(&bytes)
        .map_err(|_| Error::InvalidExport("could not read the program's cut points"))?;
    let (mut candidates, needs_tone) = legal_cuts(&flat, options.tones_across_programs.is_some());
    if options.cut_at == ProgramCut::Round {
        candidates.retain(|&cut| {
            compact
                .events
                .iter()
                .filter(|event| event.kind == EventKind::Loop)
                .all(|event| {
                    let Some(start) = event.start_cycles else {
                        return true;
                    };
                    let Some(end) = event
                        .duration_cycles
                        .and_then(|duration| start.checked_add(duration))
                    else {
                        return false;
                    };
                    !(start < cut && cut < end)
                        || event
                            .period_cycles
                            .is_some_and(|period| period > 0 && (cut - start) % period == 0)
                })
        });
    }
    if let Some(clocks) = clocks {
        candidates.retain(|&cut| (cut as u64).is_multiple_of(clocks.lcm()));
    }
    if candidates.is_empty() {
        let reason = if needs_tone {
            format!(
                "the controller does not state {TONE_FACT}, and a tone plays on both sides of every place the program could be cut"
            )
        } else {
            let round = if options.cut_at == ProgramCut::Round {
                ", inside a loop where a round starts (Shot.cut_at is 'round')"
            } else {
                ""
            };
            format!("there is no cycle at which every line is idle and no branch is open{round}")
        };
        return Err(refusal(reason));
    }
    let cutter = WindowCutter {
        program: scheduled,
        gap_ns,
        restart,
        tones: BTreeMap::new(),
    };
    CutSearch {
        cutter,
        check,
        candidates,
        most,
        built: 0,
        back_from: None,
        dead: BTreeMap::new(),
    }
    .run()
}

fn legal_cuts(flat: &FlatProgram, tones_known: bool) -> (Vec<i64>, bool) {
    let mut busy = Vec::new();
    let mut ends = BTreeSet::new();
    let mut lines: BTreeMap<i64, (i64, i64)> = BTreeMap::new();
    for event in &flat.events {
        let Some((start, end)) = event
            .start_cycles
            .zip(event.duration_cycles)
            .and_then(|(start, duration)| Some((start, start.checked_add(duration)?)))
        else {
            continue;
        };
        if matches!(event.kind.as_str(), "drive" | "readout" | "wait") {
            if end > start {
                busy.push((start, end));
            }
            ends.insert(end);
            if event.kind != "wait"
                && let Some(line) = event.line
            {
                let (first, last) = lines.entry(line).or_insert((start, start));
                *first = (*first).min(start);
                *last = (*last).max(start);
            }
        }
        for readout in event
            .conditions
            .iter()
            .flat_map(|condition| &condition.readouts)
        {
            if let Some(known) = usize::try_from(*readout)
                .ok()
                .and_then(|at| flat.events.get(at))
                .and_then(|readout| readout.start_cycles)
            {
                busy.push((known, end.max(start.saturating_add(1))));
            }
        }
    }
    let last = busy.iter().map(|&(_, end)| end).max().unwrap_or(0);
    busy.sort_unstable();
    let mut at = 0;
    let mut reach = -1;
    let mut needs_tone = false;
    let places = ends
        .into_iter()
        .filter(|&cut| {
            while at < busy.len() && busy[at].0 < cut {
                reach = reach.max(busy[at].1);
                at += 1;
            }
            if cut <= 0 || cut >= last || reach > cut {
                return false;
            }
            if !tones_known
                && lines
                    .values()
                    .any(|&(first, last)| first < cut && cut <= last)
            {
                needs_tone = true;
                return false;
            }
            true
        })
        .collect();
    (places, needs_tone)
}

struct CutSearch<'a> {
    cutter: WindowCutter<'a>,
    check: &'a dyn Fn(&Scheduled) -> Result<bool, Error>,
    candidates: Vec<i64>,
    most: u64,
    built: usize,
    back_from: Option<usize>,
    dead: BTreeMap<i64, usize>,
}

impl CutSearch<'_> {
    fn spent(&self) -> bool {
        self.back_from
            .is_some_and(|start| self.built - start >= MAX_BACKTRACK_WINDOWS)
    }

    fn fits(&mut self, starts: &[i64], end: i64) -> Result<Option<Scheduled>, Error> {
        self.built += 1;
        let piece = match self.cutter.piece(starts, end) {
            Ok(piece) => piece,
            Err(error) if error.kind() == crate::ErrorKind::InvalidValue => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok((self.check)(&piece)?.then_some(piece))
    }

    fn first_after(&self, start: i64) -> usize {
        self.candidates.partition_point(|&cut| cut <= start)
    }

    fn earlier(
        &mut self,
        starts: &[i64],
        index: usize,
    ) -> Result<Option<(usize, Scheduled)>, Error> {
        for at in (self.first_after(*starts.last().expect("includes zero"))..index).rev() {
            if self.spent() {
                break;
            }
            let end = self.candidates[at];
            if self
                .dead
                .get(&end)
                .is_some_and(|&count| count <= starts.len())
            {
                continue;
            }
            if let Some(piece) = self.fits(starts, end)? {
                return Ok(Some((at, piece)));
            }
        }
        Ok(None)
    }

    fn latest(&mut self, starts: &[i64]) -> Result<Option<(usize, Scheduled)>, Error> {
        let mut low = self.first_after(*starts.last().expect("includes zero"));
        let mut high = self.candidates.len();
        let mut best = None;
        while low < high && !self.spent() {
            let middle = low + (high - low) / 2;
            if let Some(piece) = self.fits(starts, self.candidates[middle])? {
                best = Some((middle, piece));
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if let Some((index, _)) = &best
            && self
                .dead
                .get(&self.candidates[*index])
                .is_some_and(|&count| count <= starts.len())
        {
            return self.earlier(starts, *index);
        }
        Ok(best)
    }

    fn run(mut self) -> Result<ProgramSplit, Error> {
        let mut starts = vec![0];
        let mut chosen = Vec::<(usize, Scheduled)>::new();
        loop {
            if !self.spent() {
                if let Some(last) = self.fits(&starts, END)? {
                    let pieces = chosen
                        .into_iter()
                        .map(|(_, piece)| piece)
                        .chain(std::iter::once(last))
                        .collect();
                    return Ok(ProgramSplit {
                        starts: starts.into_boxed_slice(),
                        pieces,
                        gap_ns: self.cutter.gap_ns,
                        explicit_shot: None,
                    });
                }
                if (starts.len() as u64) < self.most
                    && let Some((index, piece)) = self.latest(&starts)?
                {
                    starts.push(self.candidates[index]);
                    chosen.push((index, piece));
                    continue;
                }
            }
            self.back_from.get_or_insert(self.built);
            loop {
                let Some((index, _)) = chosen.pop().filter(|_| !self.spent()) else {
                    return Err(refusal(
                        "the legal cuts do not produce programs that fit the controller's line limits and shot budget",
                    ));
                };
                let cut = starts
                    .pop()
                    .expect("there is a start for each chosen piece");
                self.dead
                    .entry(cut)
                    .and_modify(|old| *old = (*old).min(starts.len()))
                    .or_insert(starts.len());
                if let Some((index, piece)) = self.earlier(&starts, index)? {
                    starts.push(self.candidates[index]);
                    chosen.push((index, piece));
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_named_output_places_do_not_change_coupling_members() {
        let limits = serde_json::json!({
            "drive_lines": [{"qudit": 0, "name": "named", "max_instructions": 1}],
            "coupling_lines": [
                {"qudits": [0], "max_instructions": 1},
                {"qudits": [0, 2], "max_instructions": 5}
            ]
        });
        let line = ControllerLine {
            line: 1,
            role: LineRole::Coupling,
            qudits: vec![2, 0],
            native_frequencies_hz: Vec::new(),
            max_concurrent_tones: None,
        };
        let placements = [(0, 0)];
        let limit = compact_line_limit(&line, "coupling", &limits, Some(&placements))
            .unwrap()
            .unwrap();
        assert_eq!((limit.index, limit.limit), (1, 5));
    }
}
