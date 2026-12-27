// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use super::{Backend, BackendError, FlatLimits, FlatProgram, TimedInstruction};
use crate::formatting::PythonString;
#[cfg(feature = "macros")]
use serde_json::Value;

/// The result of one backend validation case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ValidationStatus {
    /// The backend matched the schedule or refused an incompatibility probe.
    Pass,
    /// The backend violated the emission or timing protocol.
    Fail,
    /// The backend reported that it cannot emit a regular corpus program.
    Refused,
    /// The program exceeded the controller's limits before emission.
    Skip,
}

impl ValidationStatus {
    fn tally(self) -> &'static str {
        match self {
            Self::Pass => "passed",
            Self::Fail => "failed",
            Self::Refused => "refused",
            Self::Skip => "skipped",
        }
    }
}

impl fmt::Display for ValidationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Refused => "REFUSED",
            Self::Skip => "SKIP",
        })
    }
}

/// One result line, in validation order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationResult {
    /// Outcome of the case.
    pub status: ValidationStatus,
    /// Name of the corpus program or probe.
    pub name: String,
    /// Explanation of a refusal, skip, or failure.
    pub detail: Option<String>,
}

impl fmt::Display for ValidationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.status, self.name)?;
        if let Some(detail) = &self.detail {
            write!(f, ": {detail}")?;
        }
        Ok(())
    }
}

/// The ordered results of validating one backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationReport {
    backend: String,
    rows: Vec<ValidationResult>,
}

impl ValidationReport {
    /// Outcomes in the order they were checked.
    pub fn rows(&self) -> &[ValidationResult] {
        &self.rows
    }

    /// Whether every checked case passed, was refused explicitly, or was skipped.
    pub fn ok(&self) -> bool {
        self.rows
            .iter()
            .all(|row| row.status != ValidationStatus::Fail)
    }

    /// The backend name and counts, ordered by first occurrence in the report.
    pub fn summary(&self) -> String {
        let mut counts = Vec::new();
        for row in &self.rows {
            if let Some((_, count)) = counts.iter_mut().find(|(status, _)| *status == row.status) {
                *count += 1;
            } else {
                counts.push((row.status, 1usize));
            }
        }
        let tally = if counts.is_empty() {
            "nothing run".to_owned()
        } else {
            counts
                .into_iter()
                .map(|(status, count)| format!("{count} {}", status.tally()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!("backend {}: {tally}", PythonString(&self.backend))
    }
}

impl fmt::Display for ValidationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in &self.rows {
            writeln!(f, "{row}")?;
        }
        f.write_str(&self.summary())
    }
}

/// An event read back for timing validation.
///
/// A backend can omit a duration when its instructions only expose the start.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationEvent {
    /// Event kind, such as `drive`, `readout`, `submit`, or `answer`.
    pub kind: String,
    /// Line ID, or the link ID for submissions and answers.
    pub line: i64,
    /// Start cycle in the controller's clock.
    pub start_cycles: i64,
    /// Duration in controller cycles, when available.
    pub duration_cycles: Option<i64>,
}

impl From<TimedInstruction> for ValidationEvent {
    fn from(event: TimedInstruction) -> Self {
        Self {
            kind: event.kind,
            line: event.line,
            start_cycles: event.start_cycles,
            duration_cycles: Some(event.duration_cycles),
        }
    }
}

/// Validate emissions and incompatibility probes from an existing flat corpus.
///
/// The caller supplies the compiled programs and any skips from compilation.
pub struct BackendValidator {
    report: ValidationReport,
    emitted: bool,
}

impl BackendValidator {
    /// Start a report for a backend.
    pub fn new(backend: impl Into<String>) -> Self {
        Self {
            report: ValidationReport {
                backend: backend.into(),
                rows: Vec::new(),
            },
            emitted: false,
        }
    }

    fn push(&mut self, name: &str, status: ValidationStatus, detail: Option<String>) {
        self.report.rows.push(ValidationResult {
            status,
            name: name.into(),
            detail,
        });
    }

    /// Emit a program through the backend and check any timing it reads back.
    /// Returns the emitted artifact for additional checks by the caller.
    pub fn check_backend_program<B: Backend>(
        &mut self,
        backend: &B,
        name: &str,
        program: &FlatProgram,
    ) -> Option<B::Artifact> {
        self.check_program(name, program, backend.emit(program), |artifact| {
            backend.validation_events(artifact)
        })
    }

    /// Check an emission from an adapter with optional durations or fallible readback.
    /// Returns the artifact whenever emission succeeded.
    pub fn check_program<A>(
        &mut self,
        name: &str,
        program: &FlatProgram,
        emission: Result<A, BackendError>,
        events: impl FnOnce(&A) -> Result<Option<Vec<Vec<ValidationEvent>>>, BackendError>,
    ) -> Option<A> {
        self.check_timing(name, emission, events, |programs| {
            let expected = expected_events(program, &BTreeMap::new());
            check_events(
                expected,
                program.limits.as_ref(),
                &BTreeSet::new(),
                1,
                programs,
            )
        })
    }

    #[cfg(feature = "macros")]
    pub(super) fn check_structured_program<B: Backend>(
        &mut self,
        backend: &B,
        name: &str,
        flat: &FlatProgram,
        program: &Value,
    ) -> Option<B::Artifact> {
        self.check_timing(
            name,
            backend.emit_structured(program),
            |artifact| backend.validation_events(artifact),
            |readback| {
                let Some(lines) = program["lines"].as_array() else {
                    return Some("structured export has no line table".into());
                };
                let mut compact = BTreeMap::new();
                for flat_line in &flat.lines {
                    let qudits = flat_line
                        .qudits
                        .as_deref()
                        .unwrap_or_else(|| std::slice::from_ref(&flat_line.qudit));
                    let matched = lines.iter().find(|line| {
                        line["role"] == flat_line.role
                            && line["qudits"].as_array().is_some_and(|indices| {
                                indices
                                    .iter()
                                    .map(Value::as_i64)
                                    .eq(qudits.iter().copied().map(Some))
                            })
                    });
                    let Some(line) = matched.and_then(|line| line["line"].as_i64()) else {
                        return Some(format!(
                            "structured export is missing the physical line for {}",
                            flat_line.line
                        ));
                    };
                    compact.insert(flat_line.line, line);
                }
                let expected = expected_events(flat, &compact);
                let toned = lines
                    .iter()
                    .filter(|line| line["max_concurrent_tones"].as_u64().unwrap_or(1) > 1)
                    .filter_map(|line| line["line"].as_i64().map(Place::Line))
                    .collect();
                let count = program["programs"]
                    .as_object()
                    .map_or(1, |programs| programs.len().max(1));
                check_events(expected, flat.limits.as_ref(), &toned, count, readback)
            },
        )
    }

    #[cfg(feature = "macros")]
    pub(super) fn check_outcomes(&mut self, check: impl FnOnce() -> Option<String>) {
        if let Some(row) = self.report.rows.last_mut()
            && row.status == ValidationStatus::Pass
            && let Some(detail) = check()
        {
            row.status = ValidationStatus::Fail;
            row.detail = Some(detail);
        }
    }

    fn check_timing<A>(
        &mut self,
        name: &str,
        emission: Result<A, BackendError>,
        events: impl FnOnce(&A) -> Result<Option<Vec<Vec<ValidationEvent>>>, BackendError>,
        compare: impl FnOnce(Vec<Vec<ValidationEvent>>) -> Option<String>,
    ) -> Option<A> {
        let artifact = match emission {
            Ok(artifact) => artifact,
            Err(BackendError::Incompatible(detail)) => {
                self.push(name, ValidationStatus::Refused, Some(detail));
                return None;
            }
            Err(error) => {
                self.push(
                    name,
                    ValidationStatus::Fail,
                    Some(format!("emit() failed: {error}. Refuse unsupported programs with BackendError::Incompatible")),
                );
                return None;
            }
        };
        self.emitted = true;
        let problem = match events(&artifact) {
            Ok(Some(programs)) => compare(programs),
            Ok(None) => None,
            Err(error) => Some(format!("events() failed: {error}")),
        };
        let status = if problem.is_some() {
            ValidationStatus::Fail
        } else {
            ValidationStatus::Pass
        };
        self.push(name, status, problem);
        Some(artifact)
    }

    /// Check that an unsupported event or format was explicitly refused.
    pub fn check_probe<A>(&mut self, name: &str, feature: &str, emission: Result<A, BackendError>) {
        let detail = match emission {
            Err(BackendError::Incompatible(_)) => {
                self.push(name, ValidationStatus::Pass, None);
                return;
            }
            Ok(_) => {
                format!("emit() accepted {feature}. It should return BackendError::Incompatible")
            }
            Err(error) => format!(
                "emit() failed for {feature}: {error}. It should return BackendError::Incompatible"
            ),
        };
        self.push(name, ValidationStatus::Fail, Some(detail));
    }

    /// Record a program that could not be scheduled within controller limits.
    pub fn skip(&mut self, name: &str, detail: impl Into<String>) {
        self.push(name, ValidationStatus::Skip, Some(detail.into()));
    }

    /// Finish the report, including a failure if the backend refused every regular program.
    pub fn finish(mut self) -> ValidationReport {
        if !self.emitted
            && self
                .report
                .rows
                .iter()
                .any(|row| row.status == ValidationStatus::Refused)
        {
            self.push(
                "corpus",
                ValidationStatus::Fail,
                Some("the backend refused every program".into()),
            );
        }
        self.report
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Place {
    Line(i64),
    Link(i64),
}

impl Place {
    fn order_key(self) -> String {
        match self {
            Self::Line(line) => line.to_string(),
            Self::Link(link) => format!("('link', {link})"),
        }
    }
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Line(line) => write!(f, "line {line}"),
            Self::Link(link) => write!(f, "link {link}"),
        }
    }
}

#[derive(Clone, Copy)]
struct Timing {
    kind: &'static str,
    start: i64,
    duration: Option<i64>,
}

impl Timing {
    fn pulse(self) -> bool {
        matches!(self.kind, "play" | "readout")
    }
}

fn by_place(events: impl IntoIterator<Item = ValidationEvent>) -> BTreeMap<Place, Vec<Timing>> {
    let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for event in events {
        let (place, kind) = match event.kind.as_str() {
            "drive" | "play" => (Place::Line(event.line), "play"),
            "readout" => (Place::Line(event.line), "readout"),
            "submit" | "call" => (Place::Link(event.line), "call"),
            "answer" => (Place::Link(event.line), "answer"),
            _ => continue,
        };
        groups.entry(place).or_default().push(Timing {
            kind,
            start: event.start_cycles,
            duration: event.duration_cycles,
        });
    }
    groups
}

fn expected_events(
    program: &FlatProgram,
    remap: &BTreeMap<i64, i64>,
) -> BTreeMap<Place, Vec<Timing>> {
    by_place(program.events.iter().filter_map(|event| {
        let line = event.line.or(event.link)?;
        let line = match event.kind.as_str() {
            "drive" | "play" | "readout" => remap.get(&line).copied().unwrap_or(line),
            _ => line,
        };
        Some(ValidationEvent {
            kind: event.kind.clone(),
            line,
            start_cycles: event.start_cycles?,
            duration_cycles: event.duration_cycles,
        })
    }))
}

fn check_events(
    expected: BTreeMap<Place, Vec<Timing>>,
    limits: Option<&FlatLimits>,
    toned: &BTreeSet<Place>,
    expected_count: usize,
    programs: Vec<Vec<ValidationEvent>>,
) -> Option<String> {
    if programs.len() != expected_count {
        let count = programs.len();
        let suffix = if count == 1 { "" } else { "s" };
        return Some(format!(
            "emitted {count} program{suffix}, expected {expected_count}"
        ));
    }
    let emitted = by_place(programs.into_iter().flatten());
    let places = expected
        .keys()
        .chain(emitted.keys())
        .copied()
        .collect::<BTreeSet<_>>();
    let mut places = places.into_iter().collect::<Vec<_>>();
    places.sort_by_cached_key(|place| place.order_key());
    for place in places {
        let want = expected.get(&place).map_or(&[][..], Vec::as_slice);
        let got = emitted.get(&place).map_or(&[][..], Vec::as_slice);
        for (index, (want, got)) in want.iter().zip(got).enumerate() {
            if want.kind != got.kind
                || want.start != got.start
                || got
                    .duration
                    .is_some_and(|duration| want.duration != Some(duration))
            {
                return Some(format!(
                    "{place}: event {index} is a {} at {} cycles; the controller program has a {} at {}",
                    got.kind, got.start, want.kind, want.start,
                ));
            }
        }
        if want.len() != got.len() {
            return Some(format!(
                "{place}: emitted {} events, the controller program has {}",
                got.len(),
                want.len(),
            ));
        }
    }
    limits.and_then(|limits| check_limits(limits, &emitted, toned))
}

fn check_limits(
    limits: &FlatLimits,
    emitted: &BTreeMap<Place, Vec<Timing>>,
    toned: &BTreeSet<Place>,
) -> Option<String> {
    let runs_loops = limits
        .supports
        .as_ref()
        .is_none_or(|allowed| allowed.iter().any(|kind| kind == "loop"));
    if let Some(maximum) = limits.max_pulses.filter(|_| !runs_loops) {
        let played = emitted
            .values()
            .flatten()
            .filter(|event| event.pulse())
            .count();
        if played > maximum {
            return Some(format!(
                "emitted {played} pulses; the controller plays at most {maximum}"
            ));
        }
    }
    let instruction = limits.instruction_cycles.unwrap_or(1);
    for (place, events) in emitted {
        if toned.contains(place) {
            continue;
        }
        let mut starts = events
            .iter()
            .filter(|event| event.pulse())
            .map(|event| event.start)
            .collect::<Vec<_>>();
        starts.sort_unstable();
        if let Some(gap) = starts
            .windows(2)
            .map(|pair| pair[1].saturating_sub(pair[0]))
            .find(|&gap| gap < instruction)
        {
            return Some(format!(
                "{place}: two pulses start {gap} cycles apart; the controller issues one per {instruction}"
            ));
        }
    }
    None
}
