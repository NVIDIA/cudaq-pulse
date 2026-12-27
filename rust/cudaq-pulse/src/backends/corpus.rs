// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};
use std::cell::OnceCell;

use super::{
    Backend, BackendError, BackendValidator, FORMAT, FlatProgram, STRUCTURED_FORMAT,
    ValidationReport,
};
use crate::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileError, CompileOptions, ErrorKind, Kernel, LatencyMode, LoopMode, Target, compile,
    export::ExportOptions, kernel,
};

mod emulation;
mod target;

use target::{make_target, stretch};

type RecordKernel = for<'a> fn(&'a Target, i64) -> BuildResult<Kernel<'a>>;
const CASES: [(&str, RecordKernel); 13] = [
    ("play", plays),
    ("readout", acquires),
    ("wait", waits),
    ("sync", syncs),
    ("loop", loops),
    ("call", calls),
    ("answer", answers),
    ("frame_update", frame_updates),
    ("branch", branch),
    ("answer_timeout", |target, s| timeouts(target, s, false)),
    ("timeout_function", |target, s| timeouts(target, s, true)),
    ("runtime", runtime),
    ("runtime_frequency", runtime_frequency),
];

#[kernel]
fn plays(s: i64) {
    let q = qudit(0)?;
    let r = qudit(1)?;
    let mut d = drive_line(&q)?;
    let mut e = drive_line(&r)?;
    drive(&mut d, gaussian(32 * s, 0.4, 8.0 * s as f64)?)?;
    drive(&mut e, square(16 * s, 0.1)?)?;
    shift_phase(d.tone(), 0.5)?;
    drive(&mut d, drag(32 * s, 0.2, 8.0 * s as f64, 0.3)?)?;
}

#[kernel]
fn acquires(s: i64) {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    drive(&mut d, gaussian(32 * s, 0.5, 8.0 * s as f64)?)?;
    sync(&mut d, &mut ro)?;
    readout(&mut ro, square(120 * s, 0.05)?)?;
}

#[kernel]
fn waits(s: i64) {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let pulse = square(16 * s, 0.1)?;
    drive(&mut d, pulse)?;
    wait(&mut d, 100 * s)?;
    drive(&mut d, pulse)?;
}

#[kernel]
fn syncs(s: i64) {
    let q = qudit(0)?;
    let r = qudit(1)?;
    let mut d = drive_line(&q)?;
    let mut e = drive_line(&r)?;
    let mut ro = readout_line(&q)?;
    let pulse = square(16 * s, 0.1)?;
    drive(&mut d, gaussian(48 * s, 0.3, 12.0 * s as f64)?)?;
    drive(&mut e, pulse)?;
    sync(&mut d, &mut e, &mut ro)?;
    drive(&mut e, pulse)?;
    readout(&mut ro, square(80 * s, 0.05)?)?;
}

#[kernel]
fn loops(s: i64) -> BuildResult<()> {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let pulse = gaussian(16 * s, 0.2, 4.0 * s as f64)?;
    let probe = square(40 * s, 0.05)?;
    repeat(0..6, LoopMode::Recorded, {
        drive(&mut d, pulse)?;
        sync(&mut d, &mut ro)?;
        readout(&mut ro, probe)?;
        sync(&mut d, &mut ro)?;
    })
}

fn echo(timed: bool) -> ClassicalFunction {
    let mut echo = ClassicalFunction::new(if timed { "timed_echo" } else { "echo" }, 200.0);
    echo.args = vec![ClassicalType::Bits(1)];
    echo.results = vec![ClassicalType::Bits(1)];
    if timed {
        echo.mode = LatencyMode::Timeout(300.0);
    }
    echo
}

#[kernel]
fn calls(s: i64) {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let m = readout(&mut ro, square(80 * s, 0.05)?)?;
    submit_classical(&echo(false), &[ClassicalArgument::Measurements(&[m])])?;
    drive(&mut d, square(16 * s, 0.1)?)?;
}

#[kernel]
fn answers(s: i64) -> BuildResult<()> {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let m = readout(&mut ro, square(80 * s, 0.05)?)?;
    let mut call = submit_classical(&echo(false), &[ClassicalArgument::Measurements(&[m])])?;
    let reply = wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Bit(answer)] = reply.answers.as_slice() else {
        return Err(BuildError::InvalidInput("echo returns one bit"));
    };
    if *answer {
        drive(&mut d, gaussian(32 * s, 0.5, 8.0 * s as f64)?)?;
    }
    Ok(())
}

#[kernel]
fn frame_updates(s: i64) {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    drive(&mut d, gaussian(32 * s, 0.4, 8.0 * s as f64)?)?;
    shift_phase(d.tone(), 0.5)?;
    shift_frequency(d.tone(), 1.0e6)?;
}

#[kernel]
fn branch(s: i64) {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let pulse = gaussian(32 * s, 0.5, 8.0 * s as f64)?;
    drive(&mut d, pulse)?;
    sync(&mut d, &mut ro)?;
    let m = readout(&mut ro, square(80 * s, 0.05)?)?;
    sync(&mut d, &mut ro)?;
    if m {
        drive(&mut d, pulse)?;
    }
}

#[kernel]
fn timeouts(s: i64, timed: bool) -> BuildResult<()> {
    let q = qudit(0)?;
    let r = qudit(1)?;
    let mut d = drive_line(&q)?;
    let mut e = drive_line(&r)?;
    let mut a = readout_line(&q)?;
    let mut b = readout_line(&r)?;
    let pulse = gaussian(32 * s, 0.5, 8.0 * s as f64)?;
    let probe = square(80 * s, 0.05)?;
    let m = readout(&mut a, probe)?;
    let mut call = submit_classical(&echo(timed), &[ClassicalArgument::Measurements(&[m])])?;
    let reply = wait_classical(&mut call, (!timed).then_some(300.0))?;
    let (Some(in_time), [ClassicalAnswer::Bit(answer)]) = (reply.in_time, reply.answers.as_slice())
    else {
        return Err(BuildError::InvalidInput(
            "echo returns one bit and a timeout flag",
        ));
    };
    if in_time {
        drive(&mut e, pulse)?;
    }
    if *answer {
        drive(&mut d, pulse)?;
    }
    sync(&mut d, &mut e, &mut a, &mut b)?;
    readout(&mut a, probe)?;
    readout(&mut b, probe)?;
    Ok(())
}

#[kernel]
fn runtime(s: i64) -> BuildResult<()> {
    let mut gain = ClassicalFunction::new("gain", 200.0);
    gain.args = vec![ClassicalType::Bits(1)];
    gain.results = vec![ClassicalType::F64];
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let m = readout(&mut ro, square(80 * s, 0.05)?)?;
    let mut call = submit_classical(&gain, &[ClassicalArgument::Measurements(&[m])])?;
    let reply = wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Number(amp)] = reply.answers.as_slice() else {
        return Err(BuildError::InvalidInput("gain returns one amplitude"));
    };
    shift_phase(d.tone(), amp.clone())?;
    drive(&mut d, square(16 * s, amp.clone())?)?;
    Ok(())
}

#[kernel]
fn runtime_frequency(s: i64) -> BuildResult<()> {
    let mut retune = ClassicalFunction::new("retune", 200.0);
    retune.results = vec![ClassicalType::F64; 2];
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut ro = readout_line(&q)?;
    let mut call = submit_classical(&retune, &[])?;
    let reply = wait_classical(&mut call, None)?;
    let [
        ClassicalAnswer::Number(detuning),
        ClassicalAnswer::Number(amp),
    ] = reply.answers.as_slice()
    else {
        return Err(BuildError::InvalidInput(
            "retune returns a detuning and an amplitude",
        ));
    };
    drive(&mut d, gaussian(32 * s, 2.0, 8.0 * s as f64)?)?;
    shift_frequency(d.tone(), detuning.clone())?;
    wait(&mut d, 200 * s)?;
    drive(&mut d, gaussian(32 * s, amp.clone(), 8.0 * s as f64)?)?;
    sync(&mut d, &mut ro)?;
    readout(&mut ro, square(80 * s, 0.05)?)?;
    Ok(())
}

#[kernel]
fn shared_readout(s: i64) {
    let q = qudit(0)?;
    let r = qudit(1)?;
    let mut a = readout_line(&q)?;
    let mut b = readout_line(&r)?;
    let probe = square(80 * s, 0.05)?;
    sync(&mut a, &mut b)?;
    readout(&mut a, probe)?;
    readout(&mut b, probe)?;
}

#[kernel]
fn parallel_pulses(s: i64, align_drives: bool) {
    let q = qudit(0)?;
    let r = qudit(1)?;
    let mut d = drive_line(&q)?;
    let mut e = drive_line(&r)?;
    let mut a = readout_line(&q)?;
    let mut b = readout_line(&r)?;
    let pulse = gaussian(32 * s, 0.5, 8.0 * s as f64)?;
    let probe = square(80 * s, 0.05)?;
    if align_drives {
        sync(&mut d, &mut e)?;
    }
    drive(&mut d, pulse)?;
    drive(&mut e, pulse)?;
    sync(&mut d, &mut e, &mut a, &mut b)?;
    readout(&mut a, probe)?;
    readout(&mut b, probe)?;
}

/// Options for comparing an offline emulator to the CPU simulator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValidationOptions {
    /// Number of shots requested from the emulator.
    pub shots_count: usize,
    /// Allowed absolute probability difference before sampling error.
    pub tolerance: f64,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            shots_count: 1000,
            tolerance: 0.05,
        }
    }
}

/// Generate the pulse conformance corpus and validate each export format
/// that the backend advertises.
///
/// With no override, use the backend's control system. The override is one
/// controller record in the quantum-system JSON format. Controller-limit
/// failures are reported as skips.
#[doc = include_str!("../python_links/backends/validate.md")]
pub fn validate(
    backend: &impl Backend,
    controller: Option<&Value>,
) -> Result<ValidationReport, BackendError> {
    validate_with_options(backend, controller, &ValidationOptions::default())
}

/// Validate the advertised formats with a caller-selected emulator shot
/// count and probability tolerance.
pub fn validate_with_options(
    backend: &impl Backend,
    controller: Option<&Value>,
    options: &ValidationOptions,
) -> Result<ValidationReport, BackendError> {
    let formats = backend.formats();
    validate_formats(
        backend,
        controller,
        formats.contains(&FORMAT),
        formats.contains(&STRUCTURED_FORMAT),
        options,
    )
}

/// Run the pulse conformance corpus using flat controller exports only.
pub fn validate_flat(
    backend: &impl Backend,
    controller: Option<&Value>,
) -> Result<ValidationReport, BackendError> {
    validate_formats(
        backend,
        controller,
        true,
        false,
        &ValidationOptions::default(),
    )
}

fn validate_formats(
    backend: &impl Backend,
    controller: Option<&Value>,
    flat: bool,
    structured: bool,
    options: &ValidationOptions,
) -> Result<ValidationReport, BackendError> {
    if options.shots_count == 0 || !options.tolerance.is_finite() || options.tolerance < 0.0 {
        return Err(execution_error(
            "validation needs positive shots_count and a finite, nonnegative tolerance",
        ));
    }
    if !flat && !structured {
        return Err(BackendError::Incompatible(
            "the backend reads none of the supported controller formats".into(),
        ));
    }
    let mut control = backend.control_system();
    if !control.is_object() {
        return Err(BackendError::Execution(
            "the validation control system must be a JSON object".into(),
        ));
    }
    if let Some(controller) = controller {
        control["controllers"] = json!([controller]);
    } else if control.get("controllers").is_none() || control["controllers"] == json!([]) {
        control["controllers"] = json!([{}]);
    }
    let base = &control["controllers"][0];
    let count = control["controllers"].as_array().map_or(0, Vec::len);
    let clock = if count == 1 {
        base["clock_ghz"].as_f64().unwrap_or(1.0)
    } else {
        1.0
    };
    let split = (count > 1).then_some(count);
    let target = make_target(&control, clock, 1.5e8)?;
    let stretch = stretch(&target)?;
    let mut check = CorpusCheck {
        validator: BackendValidator::new(backend.name()),
        backend,
        probe_source: None,
        flat,
        structured,
        options,
        stretch,
    };
    for (name, record) in CASES {
        check.check(name, &target, record(&target, stretch), split)?;
    }

    let mut wired = base.clone();
    wired["readout_lines"] = feedline();
    let target = make_target(&json!({"controllers": [wired]}), clock, 1.5e8)?;
    check.check(
        "shared_line",
        &target,
        shared_readout(&target, stretch),
        None,
    )?;

    wired = base.clone();
    wired["drive_lines"] = feedline();
    if wired["readout_lines"].is_null() || wired["readout_lines"] == json!([]) {
        wired["readout_lines"] = json!([0, 1]);
    }
    for (name, spacing) in [
        ("shared_drive_line_two_tones", 1.5e8),
        ("shared_drive_line_one_tone", 0.0),
    ] {
        let target = make_target(&json!({"controllers": [wired]}), clock, spacing)?;
        check.check(name, &target, parallel_pulses(&target, stretch, true), None)?;
    }

    let mut first = base.clone();
    first["drive_lines"] = json!([0]);
    first["readout_lines"] = feedline();
    let mut second = base.clone();
    second["drive_lines"] = json!([1]);
    second["readout_lines"] = json!([]);
    let reference = base["clock_ghz"].as_f64().unwrap_or(1.0);
    let target = make_target(
        &json!({"controllers": [first, second], "reference_clock_ghz": reference}),
        clock,
        1.5e8,
    )?;
    check.check(
        "several_controllers",
        &target,
        parallel_pulses(&target, stretch, false),
        Some(2),
    )?;
    check.finish()
}

fn execution_error(error: impl std::fmt::Display) -> BackendError {
    BackendError::Execution(error.to_string())
}

fn feedline() -> Value {
    json!([{"qudits": [0, 1], "max_concurrent_tones": 2}])
}

struct CorpusCheck<'a, B> {
    validator: BackendValidator,
    backend: &'a B,
    probe_source: Option<(bool, Value)>,
    flat: bool,
    structured: bool,
    options: &'a ValidationOptions,
    stretch: i64,
}

impl<B: Backend> CorpusCheck<'_, B> {
    fn check(
        &mut self,
        name: &str,
        target: &Target,
        recorded: BuildResult<Kernel<'_>>,
        split: Option<usize>,
    ) -> Result<(), BackendError> {
        if split.is_some() && !self.flat {
            return Ok(());
        }
        let kernel = recorded.map_err(execution_error)?;
        let result =
            compile(&kernel, &CompileOptions::default()).and_then(|compiled| compiled.lower(&[]));
        let scheduled = match result {
            Ok(scheduled) => scheduled,
            Err(error) if error.kind() == ErrorKind::ControllerLimit => {
                let violation = match &error {
                    CompileError::Native {
                        error: crate::Error::ControllerLimit { violations },
                        ..
                    } => violations
                        .first()
                        .map_or_else(|| error.to_string(), Clone::clone),
                    _ => error.to_string(),
                };
                self.validator.skip(
                    name,
                    format!("exceeds the controller's limits: {violation}"),
                );
                return Ok(());
            }
            Err(error) => return Err(execution_error(format!("{name}: {error}"))),
        };
        let system = if name == "shared_drive_line_one_tone" {
            "validation-one-frequency"
        } else {
            "validation"
        };
        if let Some(detail) = missing_runtime_capability(name, target) {
            self.validator.skip(name, detail);
            return Ok(());
        }
        let export = ExportOptions::new(system, target);
        let expected = OnceCell::new();
        let stretch = self.stretch;
        let compare =
            |artifact: &B::Artifact, backend: &B, options: &ValidationOptions| match backend
                .emulate(artifact, options.shots_count)
            {
                Ok(None) => None,
                Ok(Some(shots)) => emulation::compare(
                    &shots,
                    || {
                        expected
                            .get_or_init(|| {
                                emulation::probabilities(&scheduled, target, stretch)
                                    .map_err(|error| error.to_string())
                            })
                            .as_ref()
                            .map(Vec::as_slice)
                            .map_err(String::as_str)
                    },
                    options,
                ),
                Err(error) => Some(format!("emulate() failed: {error}")),
            };
        for index in 0..split.unwrap_or(1) {
            let bytes = scheduled
                .export_v1(&export, split.map(|_| index))
                .map_err(execution_error)?;
            let value: Value =
                serde_json::from_slice(&bytes).map_err(BackendError::InvalidProgram)?;
            if self.flat && split.is_none() && self.probe_source.is_none() {
                self.probe_source = Some((false, value.clone()));
            }
            let flat = FlatProgram::from_value(value)?;
            let name = split.map_or_else(|| name.to_owned(), |_| format!("{name}[{index}]"));
            if self.flat {
                let name = self.tagged_name(&name, 1);
                let artifact = self
                    .validator
                    .check_backend_program(self.backend, &name, &flat);
                if split.is_none()
                    && let Some(artifact) = artifact
                {
                    self.validator
                        .check_outcomes(|| compare(&artifact, self.backend, self.options));
                }
            }
            if self.structured && split.is_none() {
                let bytes = scheduled.export_v2(&export).map_err(execution_error)?;
                let value: Value =
                    serde_json::from_slice(&bytes).map_err(BackendError::InvalidProgram)?;
                if self.probe_source.is_none() {
                    self.probe_source = Some((true, value.clone()));
                }
                let name = self.tagged_name(&name, 2);
                let artifact =
                    self.validator
                        .check_structured_program(self.backend, &name, &flat, &value);
                if let Some(artifact) = artifact {
                    self.validator
                        .check_outcomes(|| compare(&artifact, self.backend, self.options));
                }
            }
        }
        Ok(())
    }

    fn tagged_name(&self, name: &str, version: u8) -> String {
        if self.flat && self.structured {
            format!("{name} (/{version})")
        } else {
            name.into()
        }
    }

    fn finish(mut self) -> Result<ValidationReport, BackendError> {
        if let Some((structured, mut source)) = self.probe_source.take() {
            let mut newer = source.clone();
            newer["format"] = json!("cudaq-pulse.controller/3");
            if let Some(events) = source["events"].as_array_mut()
                && let Some(mut extra) = events.last().cloned()
            {
                extra["kind"] = json!("forward_outcome");
                events.push(extra);
                let emitted = emit_probe(self.backend, structured, source)?;
                self.validator
                    .check_probe("unsupported_event", "'forward_outcome'", emitted);
            }
            let emitted = emit_probe(self.backend, structured, newer)?;
            self.validator
                .check_probe("newer_format", "a format it does not read", emitted);
        }
        Ok(self.validator.finish())
    }
}

fn emit_probe<B: Backend>(
    backend: &B,
    structured: bool,
    document: Value,
) -> Result<Result<B::Artifact, BackendError>, BackendError> {
    if structured {
        Ok(backend.emit_structured(&document))
    } else {
        let program = serde_json::from_value(document).map_err(BackendError::InvalidProgram)?;
        Ok(backend.emit(&program))
    }
}

fn missing_runtime_capability(name: &str, target: &Target) -> Option<String> {
    let capability = match name {
        "runtime" => "runtime_phase",
        "runtime_frequency" => "runtime_frequency",
        _ => return None,
    };
    let control = target.export_control_system();
    let owner = control["line_owners"]
        .as_array()?
        .iter()
        .find(|owner| owner["role"] == "drive" && owner["qudit"] == 0)
        .and_then(|owner| owner["controller"].as_u64())
        .unwrap_or(0);
    let controller = &control["controllers"][usize::try_from(owner).ok()?];
    let supports = controller["limits"]["supports"].as_array()?;
    if supports
        .iter()
        .any(|item| item == capability || item == "runtime_frame_update")
    {
        return None;
    }
    let label = controller["name"].as_str()?;
    Some(format!(
        "exceeds the controller's limits: {label}: the drive of qudit 0 needs '{capability}', which the controller does not support"
    ))
}
