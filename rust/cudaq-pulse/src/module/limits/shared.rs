// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    sync::Arc,
};

use serde_json::Value;

use super::{ControllerLimitReport, Module, WaveformMemoryScope, ratio};
use crate::{
    Detail, DetailCondition, Error, ErrorKind, Pulse, PulseKind,
    compiler::{
        RolledSliding, rolled_shared_tone_violation, sliding_shared_tone_violation,
        waveform_samples,
    },
    controller::waveform_memory_scope,
    export::LineRole,
    module::{
        TimedDetail,
        detail::timed::retry::{self, CheckScope, RetryError, RetryResult},
        independent_timelines,
    },
    system::{ControllerConfiguration, controller_ratio},
    target::line_carriers,
};

mod branches;
mod periodic;
mod timed;

const COUNT_OVERFLOW: Error = Error::UnsupportedControllerReport("shared tone count overflows");

impl Module {
    pub(crate) fn check_export_shared_tone_capacity(&self, limits: &Value) -> Result<(), Error> {
        let violations = SharedOutputs::new([(limits, None)]).configured_violations(self)?;
        if violations.is_empty() {
            Ok(())
        } else {
            Err(crate::controller::limit_error(violations, false))
        }
    }

    pub(crate) fn check_shared_output_capacity(
        &self,
        configuration: ControllerConfiguration<'_>,
        clock_ghz: f64,
        own_carriers: bool,
    ) -> Result<ControllerLimitReport, Error> {
        let limits = configuration.as_dict();
        let max_frequencies = limits["max_frequencies_per_line"].as_u64();
        let memory = (waveform_memory_scope(&limits["waveform_memory"]).unwrap_or_default()
            == WaveformMemoryScope::PerLine)
            .then(|| limits["waveform_memory_samples"].as_u64())
            .flatten();
        let mut report = empty_report();
        let outputs = SharedOutputs::new([(&limits, None)]);
        if outputs.lines.is_empty() {
            return Ok(report);
        }
        let groups = outputs.group_handles(self)?;
        if groups.order.is_empty() {
            return Ok(report);
        }
        let detail = self.summary_detail(true, true)?;
        let pulses = groups.pulses(&detail, outputs.lines.len());
        let tones =
            groups.check_tones(self, &outputs.lines, &detail, &pulses, CheckScope::Explicit)?;
        let [num, den] = if memory.is_some() {
            let controller_ghz = limits["clock_ghz"].as_f64().unwrap_or(clock_ghz);
            let rate = limits["sample_rate_ghz"].as_f64().unwrap_or(controller_ghz);
            controller_ratio(rate, controller_ghz).ok_or(Error::UnsupportedControllerReport(
                "shared waveform memory requires a sample rate with a controller-cycle ratio",
            ))?
        } else {
            [1, 1]
        };
        for (group, tones) in tones {
            let output = &outputs.lines[group];
            let label = &output.label;
            let pulses = &pulses[group];
            tones.append(&mut report, output);
            if max_frequencies.is_none() && memory.is_none() {
                continue;
            }
            let stored: Vec<_> = pulses
                .iter()
                .copied()
                .filter(|pulse| pulse.start_cycles.is_some() && pulse.duration_cycles.is_some())
                .collect();
            if let Some(most) = max_frequencies {
                check_frequencies(&mut report, label, &stored, own_carriers, most);
            }
            if let Some(most) = memory {
                let used = waveform_samples(&detail, &stored, num, den)?;
                if used > most {
                    report.violations.push(format!(
                        "{label}: its waveforms take {used} samples; the controller's waveform memory holds {most} per line",
                    ));
                }
            }
        }
        report.violation_count = report.violations.len() as u64;
        Ok(report)
    }
}

fn empty_report() -> ControllerLimitReport {
    ControllerLimitReport {
        violation_count: 0,
        violations: Vec::new(),
        unresolved: Vec::new(),
        needs_summary: false,
    }
}

enum ToneCheck {
    Counted(ToneSweep),
    Sliding(Option<String>),
    Unresolved { rolled: bool },
}

impl ToneCheck {
    fn append(self, report: &mut ControllerLimitReport, output: &SharedOutput) {
        match self {
            Self::Counted(sweep) => {
                report.violations.extend(sweep.violation(output));
            }
            Self::Sliding(violation) => {
                report.violations.extend(violation);
            }
            Self::Unresolved { rolled } => {
                report
                    .unresolved
                    .push(format!("{}: concurrent tones", output.label));
                report.needs_summary |= rolled;
            }
        }
    }
}

fn check_active_tones(
    detail: &Detail,
    output: &SharedOutput,
    pulses: &[&Pulse],
    expanded: bool,
) -> Result<ToneCheck, Error> {
    let rolled = !expanded && pulses.iter().any(|pulse| !pulse.iteration.is_empty());
    if rolled || slides_apart(detail, pulses) != Some(false) {
        return Ok(ToneCheck::Unresolved { rolled });
    }
    let mut played = Vec::with_capacity(pulses.len());
    for &pulse in pulses {
        if let Some((start, duration)) = pulse.start_cycles.zip(pulse.duration_cycles) {
            let end = start
                .checked_add(duration)
                .ok_or(Error::UnsupportedControllerReport(
                    "shared tone end overflows",
                ))?;
            played.push(Tone {
                start,
                end,
                index: pulse.index,
                kind: pulse.kind,
                qudit: pulse.qudit,
                conditions: &pulse.conditions,
                path: None,
                weight: 1,
            });
        }
    }
    sweep_tones(played, output).map(ToneCheck::Counted)
}

#[derive(Clone)]
struct Tone<'a> {
    start: i64,
    end: i64,
    index: usize,
    kind: PulseKind,
    qudit: Option<i64>,
    conditions: &'a [DetailCondition],
    path: CopyPath,
    weight: u64,
}

type CopyPath = Option<Arc<[(usize, u64)]>>;
type ToneOrder = (i64, Vec<u64>);

impl Tone<'_> {
    fn order_path(&self) -> impl Iterator<Item = u64> + '_ {
        self.path
            .as_deref()
            .unwrap_or_default()
            .iter()
            .flat_map(|&(begin, copy)| [begin as u64, copy])
            .chain(std::iter::once(self.index as u64))
    }
}

#[derive(Default)]
struct ToneSweep {
    count: u64,
    first: Option<(ToneOrder, String)>,
}

impl ToneSweep {
    fn violation(self, output: &SharedOutput) -> Option<String> {
        let (_, first) = self.first?;
        let again = match self.count - 1 {
            0 => String::new(),
            1 => ", and does so 1 more time".to_owned(),
            more => format!(", and does so {more} more times"),
        };
        Some(format!(
            "{first}{again}; it plays at most {} (max_concurrent_tones): play some after the others end (a sync of their lines between them), or raise its max_concurrent_tones",
            output.tones
        ))
    }
}

fn sweep_tones(mut played: Vec<Tone<'_>>, output: &SharedOutput) -> Result<ToneSweep, Error> {
    played.sort_unstable_by(|left, right| {
        left.start
            .cmp(&right.start)
            .then_with(|| left.order_path().cmp(right.order_path()))
    });
    let paths = played
        .iter()
        .any(|tone| !tone.conditions.is_empty())
        .then(|| {
            let mut branches = BTreeMap::new();
            played
                .iter()
                .map(|tone| {
                    tone.conditions
                        .iter()
                        .map(|condition| {
                            let next = branches.len() as i64;
                            let branch = branches
                                .entry((tone.path.clone(), condition.branch))
                                .or_insert(next);
                            (*branch, condition.arm)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
    let mut active = BinaryHeap::<Reverse<(i64, usize)>>::new();
    let mut sweep = ToneSweep::default();
    for (index, tone) in played.iter().enumerate() {
        let (start, end) = (tone.start, tone.end);
        while active.peek().is_some_and(|Reverse((end, _))| *end <= start) {
            active.pop();
        }
        if tone.weight != 0 && active.len() >= output.tones {
            let compatible = paths.as_ref().map(|paths| {
                branches::compatible_tones(
                    active.iter().map(|&Reverse((_, position))| position),
                    index,
                    paths,
                )
            });
            if compatible
                .as_ref()
                .is_some_and(|previous| previous.len() < output.tones)
            {
                active.push(Reverse((end, index)));
                continue;
            }
            sweep.count = sweep.count.checked_add(tone.weight).ok_or(COUNT_OVERFLOW)?;
            sweep.first.get_or_insert_with(|| {
                let previous = compatible.unwrap_or_else(|| {
                    let mut previous = active
                        .iter()
                        .map(|&Reverse((_, position))| position)
                        .collect::<Vec<_>>();
                    previous.sort_unstable();
                    previous
                });
                let tone_count = previous.len() + 1;
                let mut kinds = BTreeSet::new();
                let qudits = previous
                    .into_iter()
                    .map(|position| &played[position])
                    .chain(std::iter::once(tone))
                    .map(|pulse| {
                        kinds.insert(match pulse.kind {
                            PulseKind::Drive => "drives",
                            PulseKind::Probe => "probes",
                            PulseKind::Readout => "readouts",
                        });
                        pulse.qudit.unwrap_or(-1).to_string()
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let kinds = kinds.into_iter().collect::<Vec<_>>().join(" and ");
                (
                    (start, tone.order_path().collect()),
                    format!(
                        "{} plays {} tones at once from cycle {start} (the {kinds} of qudits {qudits})",
                        output.label, tone_count
                    ),
                )
            });
        }
        active.push(Reverse((end, index)));
    }
    Ok(sweep)
}

fn slides_apart(detail: &Detail, pulses: &[&Pulse]) -> Option<bool> {
    if pulses
        .iter()
        .any(|pulse| pulse.start_cycles.is_none() || pulse.duration_cycles.is_none())
    {
        return None;
    }
    let mut after_wait = false;
    for pulse in pulses {
        let segment = detail.event_segment(pulse.index)?;
        after_wait |= segment > 0;
    }
    Some(
        after_wait
            && independent_timelines(
                detail.lines.len(),
                pulses
                    .iter()
                    .map(|pulse| Some((pulse.line?, detail.event_segment(pulse.index)?))),
            ),
    )
}

fn check_frequencies(
    report: &mut ControllerLimitReport,
    label: &str,
    pulses: &[&Pulse],
    own_carriers: bool,
    most: u64,
) {
    let tones = pulses
        .iter()
        .filter_map(|pulse| {
            let hz = pulse.frequency_hz?;
            let carrier = if own_carriers { pulse.qudit } else { None };
            Some((carrier, if hz == 0.0 { 0 } else { hz.to_bits() }))
        })
        .collect::<BTreeSet<_>>()
        .len() as u64;
    if tones > most {
        report.violations.push(format!(
            "{label}: {tones} tone frequencies; the controller holds {most} per line",
        ));
    } else {
        let unknown = pulses
            .iter()
            .filter(|pulse| pulse.frequency_hz.is_none())
            .count() as u64;
        if tones.saturating_add(unknown) > most {
            report.unresolved.push(format!("{label}: tone frequencies"));
        }
    }
}

#[derive(Debug)]
struct SharedOutput {
    label: String,
    tones: usize,
}

#[derive(Debug)]
pub(super) struct SharedOutputs {
    lines: Vec<SharedOutput>,
    locations: BTreeMap<(bool, i64, usize), usize>,
}

struct SharedGroups {
    by_handle: Vec<Option<usize>>,
    order: Vec<(usize, usize)>,
}

impl SharedGroups {
    fn check_tones(
        &self,
        module: &Module,
        outputs: &[SharedOutput],
        detail: &Detail,
        pulses: &[Vec<&Pulse>],
        scope: CheckScope,
    ) -> Result<Vec<(usize, ToneCheck)>, Error> {
        let check_detail =
            |detail: &Detail, pulses: &[Vec<&Pulse>], expanded| -> Result<Vec<_>, Error> {
                self.order
                    .iter()
                    .map(|&(group, handles)| {
                        let checked = if handles > 1 {
                            check_active_tones(detail, &outputs[group], &pulses[group], expanded)?
                        } else {
                            ToneCheck::Counted(ToneSweep::default())
                        };
                        Ok((group, checked))
                    })
                    .collect()
            };

        let mut timeline: Vec<_> = pulses
            .iter()
            .map(|pulses| slides_apart(detail, pulses))
            .collect();
        let has_rolled_or_sliding = self.order.iter().any(|&(group, handles)| {
            handles > 1
                && (timeline[group] == Some(true)
                    || pulses[group]
                        .iter()
                        .any(|pulse| !pulse.iteration.is_empty()))
        });
        let preview = if has_rolled_or_sliding && !module.classical_declarations()?.is_empty() {
            match module.sliding_preview() {
                Ok(preview) => Some(preview),
                Err(error) if error.kind() == ErrorKind::Unsupported => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let selected = preview.as_ref().map(|preview| {
            let selected = self.timed_pulse_indices(preview, outputs.len());
            for (group, indices) in selected.iter().enumerate() {
                if !indices.is_empty() {
                    timeline[group] = timed_timelines(preview, indices);
                }
            }
            selected
        });
        let static_summary = self.order.iter().any(|&(group, handles)| {
            handles > 1
                && timeline[group] == Some(false)
                && pulses[group]
                    .iter()
                    .any(|pulse| !pulse.iteration.is_empty())
        });
        let mut replay = None;
        let mut checked = if static_summary {
            match retry::module_retry(module, scope, |preview| {
                timed::summarize(self, outputs, preview, &timeline)
            }) {
                Ok(RetryResult::Summary(checked)) => checked,
                Ok(RetryResult::Full((full, segments))) => {
                    let full_pulses = self.pulses(&full, outputs.len());
                    let checked = check_detail(&full, &full_pulses, true)?;
                    replay = Some((full, segments));
                    checked
                }
                Ok(RetryResult::Pending) => check_detail(detail, pulses, false)?,
                Err(error) => return Err(error.into_controller_error()),
            }
        } else {
            check_detail(detail, pulses, false)?
        };

        let mut pending = BTreeSet::new();
        for (group, outcome) in &mut checked {
            if timeline[*group] != Some(true) {
                continue;
            }
            let output = &outputs[*group];
            if let Some((preview, selected)) = preview.as_ref().zip(selected.as_ref())
                && !preview.repeats.is_empty()
            {
                match rolled_shared_tone_violation(
                    preview,
                    &selected[*group],
                    &output.label,
                    output.tones,
                ) {
                    Ok(RolledSliding::Counted(violation)) => {
                        *outcome = ToneCheck::Sliding(violation);
                        continue;
                    }
                    Ok(RolledSliding::NeedsReplay) => (),
                    Err(error) if error.kind() == ErrorKind::Unsupported => (),
                    Err(error) => return Err(error),
                }
            }
            *outcome = ToneCheck::Unresolved { rolled: false };
            pending.insert(*group);
        }
        if !pending.is_empty() {
            if replay.is_none()
                && let Some(preview) = preview
            {
                match retry::replay_shared_lines(module, scope, preview) {
                    Ok(full) => replay = Some(full),
                    Err(RetryError::Native(error)) if error.kind() == ErrorKind::Unsupported => (),
                    Err(error) => return Err(error.into_controller_error()),
                }
            }
            if let Some((full, segments)) = replay {
                let full_pulses = self.pulses(&full, outputs.len());
                for (group, outcome) in &mut checked {
                    if !pending.contains(group) {
                        continue;
                    }
                    let pulse_group = &full_pulses[*group];
                    let output = &outputs[*group];
                    match slides_apart(&full, pulse_group) {
                        Some(true) => match sliding_shared_tone_violation(
                            &full,
                            &segments,
                            pulse_group,
                            &output.label,
                            output.tones,
                        ) {
                            Ok(violation) => *outcome = ToneCheck::Sliding(violation),
                            Err(error) if error.kind() == ErrorKind::Unsupported => (),
                            Err(error) => return Err(error),
                        },
                        Some(false) => {
                            *outcome = check_active_tones(&full, output, pulse_group, true)?
                        }
                        None => (),
                    }
                }
            }
        }
        for (group, outcome) in &mut checked {
            if let ToneCheck::Unresolved { rolled } = outcome {
                *rolled |= pulses[*group]
                    .iter()
                    .any(|pulse| !pulse.iteration.is_empty());
            }
        }
        Ok(checked)
    }

    fn timed_pulse_indices(&self, detail: &TimedDetail, groups: usize) -> Vec<Vec<usize>> {
        let mut selected = vec![Vec::new(); groups];
        for (index, event) in detail.events.iter().enumerate() {
            if matches!(event.kind.as_str(), "drive" | "readout" | "probe")
                && let Some(line) = event.line.and_then(|line| usize::try_from(line).ok())
                && let Some(group) = self.by_handle.get(line).copied().flatten()
            {
                selected[group].push(index);
            }
        }
        selected
    }

    fn pulses<'a>(&self, detail: &'a Detail, group_count: usize) -> Vec<Vec<&'a Pulse>> {
        let mut pulses = vec![Vec::new(); group_count];
        for pulse in &detail.pulses {
            if let Some(group) = pulse
                .line
                .and_then(|line| self.by_handle.get(line).copied().flatten())
            {
                pulses[group].push(pulse);
            }
        }
        pulses
    }
}

fn timed_timelines(detail: &TimedDetail, indices: &[usize]) -> Option<bool> {
    let events = || indices.iter().map(|&index| &detail.events[index]);
    if events().any(|event| event.timing.end.is_none()) {
        return None;
    }
    Some(independent_timelines(
        detail.lines.len(),
        events().map(|event| Some((usize::try_from(event.line?).ok()?, event.segment))),
    ))
}

fn is_shared(line: &Value) -> bool {
    line["qudits"]
        .as_array()
        .is_some_and(|qudits| qudits.len() > 1)
        && line["broadcast"] != true
}

impl SharedOutputs {
    pub(super) fn for_target(controllers: &[Value]) -> Option<Self> {
        // Python reports a lone controller's own cycles when its clock differs
        // from the program clock. The native detail table uses program cycles.
        if let [controller] = controllers
            && ratio(&controller["clock_ratio"]) != Some([1, 1])
        {
            return None;
        }
        let several = controllers.len() > 1;
        let limits = controllers.iter().map(|controller| {
            let label = controller["name"].as_str().filter(|_| several);
            (&controller["limits"], label)
        });
        let any_shared = limits.clone().any(|(limits, _)| {
            ["drive_lines", "readout_lines"].into_iter().any(|field| {
                limits[field]
                    .as_array()
                    .is_some_and(|lines| lines.iter().any(is_shared))
            })
        });
        any_shared.then(|| Self::new(limits))
    }

    pub(super) fn configured_violations(&self, module: &Module) -> Result<Vec<String>, Error> {
        let groups = self.group_handles(module)?;
        if !groups.order.iter().any(|&(_, handles)| handles > 1) {
            return Ok(Vec::new());
        }
        let detail = module.summary_detail(true, true)?;
        let pulses = groups.pulses(&detail, self.lines.len());
        let mut report = empty_report();
        for (group, checked) in groups.check_tones(
            module,
            &self.lines,
            &detail,
            &pulses,
            CheckScope::Configured,
        )? {
            checked.append(&mut report, &self.lines[group]);
        }
        Ok(report.violations)
    }

    fn group_handles(&self, module: &Module) -> Result<SharedGroups, Error> {
        let by_handle = module
            .allocated_lines()?
            .iter()
            .map(|line| {
                if line.role == LineRole::Coupling {
                    return None;
                }
                self.locations
                    .get(&(line.role == LineRole::Readout, line.qudits[0], line.place))
                    .copied()
            })
            .collect::<Vec<_>>();
        let mut handles = vec![0; self.lines.len()];
        let mut order = Vec::new();
        for &group in by_handle.iter().flatten() {
            if handles[group] == 0 {
                order.push(group);
            }
            handles[group] += 1;
        }
        let order = order
            .into_iter()
            .map(|group| (group, handles[group]))
            .collect();
        Ok(SharedGroups { by_handle, order })
    }

    fn new<'a>(limits: impl IntoIterator<Item = (&'a Value, Option<&'a str>)>) -> Self {
        let mut lines = Vec::new();
        let mut locations = BTreeMap::new();
        let mut places = BTreeMap::new();
        for (owner, (limits, label)) in limits.into_iter().enumerate() {
            let controller = label.map_or_else(|| format!("controllers[{owner}]"), str::to_owned);
            for (role, field, readout) in [
                ("drive", "drive_lines", false),
                ("readout", "readout_lines", true),
            ] {
                for (position, line) in limits[field].as_array().into_iter().flatten().enumerate() {
                    let mut qudits = line_carriers(line).collect::<Vec<_>>();
                    let shared = is_shared(line);
                    if shared {
                        qudits.sort_unstable();
                        let ranges = qudits
                            .chunk_by(|&left, &right| left.checked_add(1) == Some(right))
                            .map(|run| match run {
                                [only] => only.to_string(),
                                [first, .., last] => format!("{first}..{last}"),
                                [] => unreachable!("carrier ranges are nonempty"),
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        let label = format!(
                            "the {role} line of qudits {ranges} ({controller}.{field}[{position}])"
                        );
                        let tones = line["max_concurrent_tones"]
                            .as_u64()
                            .and_then(|tones| usize::try_from(tones).ok())
                            .unwrap_or(1);
                        lines.push(SharedOutput { label, tones });
                    }
                    for qudit in qudits {
                        let place = places.entry((readout, qudit)).or_insert(0usize);
                        if shared {
                            locations.insert((readout, qudit, *place), lines.len() - 1);
                        }
                        *place += 1;
                    }
                }
            }
        }
        Self { lines, locations }
    }
}
