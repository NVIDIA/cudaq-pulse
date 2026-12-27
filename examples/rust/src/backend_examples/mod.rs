// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller backend examples and their Python validation corpus.

pub mod coupling;
pub mod sequencer;
pub mod text;
pub mod toy;

pub(crate) fn general(value: f64) -> String {
    let scientific = format!("{value:.5e}");
    let Some((digits, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent: i32 = exponent.parse().unwrap();
    let trim = |text: String| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text
        }
    };
    if !(-4..6).contains(&exponent) {
        return format!("{}e{exponent:+03}", trim(digits.to_owned()));
    }
    let places = (5 - exponent) as usize;
    trim(format!("{value:.places$}"))
}

use cudaq_pulse::{
    CompileOptions, Target,
    backends::{
        Backend, BackendError, BackendValidator, FlatProgram, TimedInstruction, ValidationReport,
        ValidationResult, ValidationStatus,
    },
    compile,
    export::{ExportOptions, WaveformSamples},
    kernel,
    system::QuantumSystem,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ExampleResult;
use {sequencer::SequencerBackend, text::TextBackend};

fn incompatible(message: impl Into<String>) -> BackendError {
    BackendError::Incompatible(message.into())
}

fn needed<T>(value: Option<T>, what: &str) -> Result<T, BackendError> {
    value.ok_or_else(|| incompatible(format!("the program needs {what}")))
}

// [docs:backend_demo]
pub fn demo(backend: &impl Backend, feedback: bool) -> ExampleResult<FlatProgram> {
    let target = one_qubit(backend.control_system())?;
    export_demo(&target, feedback)
}

pub fn one_qubit(control_system: Value) -> ExampleResult<Target> {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "one-qubit",
        "clock_ghz": 1.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 50.0, "t2_star_us": 30.0,
        }],
        "control_system": control_system,
    }))?;
    Ok(system.target()?)
}

#[kernel]
fn drive_and_measure(feedback: bool) {
    let qubit = qudit(0)?;
    let mut control = drive_line(&qubit)?;
    let mut acquisition = readout_line(&qubit)?;
    let flip = gaussian(40, 0.5, 10.0)?;
    drive(&mut control, flip)?;
    sync(&mut control, &mut acquisition)?;
    let measurement = square(200, 0.05)?;
    let outcome = readout(&mut acquisition, measurement)?;

    if feedback {
        sync(&mut control, &mut acquisition)?;
        if outcome {
            drive(&mut control, flip)?;
        }
    }
}

fn export_demo(target: &Target, feedback: bool) -> ExampleResult<FlatProgram> {
    let kernel = drive_and_measure(target, feedback)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new("one-qubit", target);
    Ok(FlatProgram::from_bytes(
        &scheduled.export_v1(&export, None)?,
    )?)
}
// [/docs:backend_demo]

pub fn slow_feedback() -> ExampleResult<i64> {
    let backend = SequencerBackend::default();
    let mut control = backend.control_system();
    control["controllers"][0]["feedback_latency_cycles"] = json!(2000);
    let target = one_qubit(control)?;
    let program = export_demo(&target, true)?;
    let listing = backend.emit(&program)?;
    let events = listing.read_back();
    let readout = events
        .iter()
        .find(|event| event.kind == "readout")
        .ok_or("no readout")?;
    let controlled = events
        .iter()
        .rfind(|event| event.kind == "drive")
        .ok_or("no drive")?;
    let delay = controlled.start_cycles - (readout.start_cycles + readout.duration_cycles);
    assert_eq!(delay, 2000);
    Ok(delay)
}

#[derive(Deserialize)]
struct Corpus {
    cases: Vec<Case>,
    demo: Artifact,
    report: String,
    register_wait: Option<SupplementalCase>,
}

#[derive(Deserialize)]
struct SupplementalCase {
    program: Value,
    artifact: Artifact,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    status: ValidationStatus,
    detail: String,
    program: Option<Value>,
    artifact: Option<Artifact>,
    #[serde(default)]
    probe: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Text {
    Lines(Vec<String>),
    Listing(String),
}

#[derive(Deserialize)]
struct Artifact {
    text: Text,
    #[serde(default)]
    events: Vec<TimedInstruction>,
    #[serde(default)]
    samples: Vec<WaveformSamples>,
}

fn corpus(backend: &str) -> ExampleResult<Corpus> {
    let mut fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/parity/backend_examples.json"
    ))?;
    Ok(serde_json::from_value(fixture[backend].take())?)
}

pub(crate) fn probe_subject(name: &str) -> ExampleResult<&'static str> {
    match name {
        "unsupported_event" => Ok("'forward_outcome'"),
        "newer_format" => Ok("a format it does not read"),
        _ => Err(format!("unknown validation probe {name}").into()),
    }
}

fn check_corpus<B>(
    backend: &B,
    demo: &B::Artifact,
    check: fn(&B, &B::Artifact, Artifact) -> ExampleResult,
) -> ExampleResult<ValidationReport>
where
    B: Backend,
{
    let corpus = corpus(backend.name())?;
    check(backend, demo, corpus.demo)?;
    let mut validator = BackendValidator::new(backend.name());
    let mut expected = Vec::new();
    for case in corpus.cases {
        let name = &case.name;
        match case.program {
            None => validator.skip(name, &case.detail),
            Some(program) if case.probe => {
                let program = serde_json::from_value(program)?;
                validator.check_probe(name, probe_subject(name)?, backend.emit(&program));
            }
            Some(program) => {
                let program = FlatProgram::from_value(program)?;
                let actual = validator.check_backend_program(backend, name, &program);
                if let Some(actual) = actual {
                    let artifact = case
                        .artifact
                        .ok_or_else(|| format!("{name}: missing Python artifact"))?;
                    check(backend, &actual, artifact)
                        .map_err(|error| format!("{name}: {error}"))?;
                }
            }
        }
        expected.push(ValidationResult {
            name: case.name,
            status: case.status,
            detail: (!case.detail.is_empty()).then_some(case.detail),
        });
    }
    let report = validator.finish();
    assert_eq!(report.rows(), expected, "{report}");
    assert_eq!(report.summary(), corpus.report);
    if let Some(wait) = corpus.register_wait {
        let program = FlatProgram::from_value(wait.program)?;
        let artifact = backend.emit(&program)?;
        check(backend, &artifact, wait.artifact)?;
    }
    Ok(report)
}

pub fn validate_text(backend: &TextBackend, artifact: &[String]) -> ExampleResult<String> {
    let report = check_corpus(backend, &artifact.to_vec(), |_, actual, expected| {
        let Text::Lines(expected) = expected.text else {
            return Err("expected Python text instructions".into());
        };
        assert_eq!(*actual, expected);
        Ok(())
    })?;
    Ok(report.summary())
}

pub fn validate_sequencer(
    backend: &SequencerBackend,
    artifact: &sequencer::Listing,
) -> ExampleResult<String> {
    Ok(sequencer_report(backend, artifact)?.summary())
}

pub fn validate_sequencer_detailed(
    backend: &SequencerBackend,
    artifact: &sequencer::Listing,
) -> ExampleResult<String> {
    Ok(sequencer_report(backend, artifact)?.to_string())
}

pub fn validate_branch_timing(
    backend: &SequencerBackend,
    alter: impl FnOnce(&mut sequencer::Listing),
) -> ExampleResult<Option<String>> {
    let branch = corpus(backend.name())?
        .cases
        .into_iter()
        .find(|case| case.name == "branch")
        .ok_or("missing branch validation program")?;
    let program = FlatProgram::from_value(branch.program.ok_or("missing branch export")?)?;
    let mut listing = backend.emit(&program)?;
    alter(&mut listing);
    let mut validator = BackendValidator::new(backend.name());
    validator.check_program("branch", &program, Ok(listing), |artifact| {
        let events = artifact.read_back().into_iter().map(Into::into).collect();
        Ok(Some(vec![events]))
    });
    let report = validator.finish();
    Ok(report
        .rows()
        .iter()
        .find(|row| row.status == ValidationStatus::Fail)
        .map(ToString::to_string))
}

fn sequencer_report(
    backend: &SequencerBackend,
    artifact: &sequencer::Listing,
) -> ExampleResult<ValidationReport> {
    check_corpus(backend, artifact, |backend, actual, expected| {
        let Text::Listing(expected_text) = expected.text else {
            return Err("expected a Python listing".into());
        };
        assert_eq!(actual.text(), expected_text);
        assert_eq!(backend.events(actual), Some(vec![expected.events]));
        assert_eq!(actual.waveforms.len(), expected.samples.len());
        for (actual, expected) in actual.waveforms.iter().zip(expected.samples) {
            for (actual, expected) in [(&actual.re, &expected.re), (&actual.im, &expected.im)] {
                assert_eq!(actual.len(), expected.len());
                for (&actual, &expected) in actual.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "{actual} vs Python {expected}"
                    );
                }
            }
        }
        Ok(())
    })
}
