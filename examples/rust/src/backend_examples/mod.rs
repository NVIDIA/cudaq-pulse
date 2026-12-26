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
    CompileOptions, Kernel, Target,
    backends::{Backend, BackendError, FlatProgram, TimedInstruction},
    compile,
    export::{ExportOptions, WaveformSamples},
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

fn export_demo(target: &Target, feedback: bool) -> ExampleResult<FlatProgram> {
    let kernel = Kernel::new("drive_and_measure", target, |builder| {
        let qubit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qubit)?;
        let mut readout = builder.readout_line(&qubit)?;
        let flip = builder.gaussian(40, 0.5, 10.0)?;
        builder.drive(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let measurement = builder.square(200, 0.05)?;
        let outcome = builder.readout(&mut readout, measurement)?;

        if feedback {
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            builder.if_(outcome, |builder, excited| {
                if excited {
                    builder.drive(&mut drive, flip)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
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
    status: String,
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
    let (mut passed, mut refused, mut skipped) = (0, 0, 0);
    let mut results = Vec::new();
    for case in corpus.cases {
        let name = case.name;
        let Some(program) = case.program else {
            assert_eq!(case.status, "SKIP", "{name}");
            skipped += 1;
            results.push(format!("SKIP {name}: {}", case.detail));
            continue;
        };
        let emitted = FlatProgram::from_value(program).and_then(|program| backend.emit(&program));
        if case.probe {
            assert!(
                matches!(emitted, Err(BackendError::Incompatible(_))),
                "{name}"
            );
            passed += 1;
            results.push(format!("PASS {name}"));
            continue;
        }
        match (emitted, case.status.as_str()) {
            (Ok(actual), "PASS") => {
                check(
                    backend,
                    &actual,
                    case.artifact.ok_or("missing Python artifact")?,
                )
                .map_err(|error| format!("{name}: {error}"))?;
                passed += 1;
                results.push(format!("PASS {name}"));
            }
            (Err(BackendError::Incompatible(actual)), "REFUSED") => {
                assert_eq!(case.detail, actual, "{name}");
                refused += 1;
                results.push(format!("REFUSED {name}: {actual}"));
            }
            (Ok(_), status) => {
                return Err(format!("{name}: Rust emitted a program, expected {status}").into());
            }
            (Err(error), status) => {
                return Err(format!("{name}: expected {status}, Rust returned {error}").into());
            }
        }
    }
    let mut summary = format!(
        "backend '{}': {passed} passed, {refused} refused",
        backend.name()
    );
    if skipped > 0 {
        summary.push_str(&format!(", {skipped} skipped"));
    }
    assert_eq!(summary, corpus.report);
    if let Some(wait) = corpus.register_wait {
        let program = FlatProgram::from_value(wait.program)?;
        let artifact = backend.emit(&program)?;
        check(backend, &artifact, wait.artifact)?;
    }
    Ok(ValidationReport { results, summary })
}

struct ValidationReport {
    results: Vec<String>,
    summary: String,
}

pub fn validate_text(backend: &TextBackend, artifact: &[String]) -> ExampleResult<String> {
    let report = check_corpus(backend, &artifact.to_vec(), |_, actual, expected| {
        let Text::Lines(expected) = expected.text else {
            return Err("expected Python text instructions".into());
        };
        assert_eq!(*actual, expected);
        Ok(())
    })?;
    Ok(report.summary)
}

pub fn validate_sequencer(
    backend: &SequencerBackend,
    artifact: &sequencer::Listing,
) -> ExampleResult<String> {
    Ok(sequencer_report(backend, artifact)?.summary)
}

pub fn validate_sequencer_detailed(
    backend: &SequencerBackend,
    artifact: &sequencer::Listing,
) -> ExampleResult<String> {
    let mut report = sequencer_report(backend, artifact)?;
    report.results.push(report.summary);
    Ok(report.results.join("\n"))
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
    let mut expected = branch.artifact.ok_or("missing branch artifact")?.events;
    let mut listing = backend.emit(&program)?;
    alter(&mut listing);
    let mut actual = listing.read_back();
    expected.sort_by_key(|event| (event.line, event.start_cycles));
    actual.sort_by_key(|event| (event.line, event.start_cycles));
    assert_eq!(actual.len(), expected.len(), "branch event count");
    for (position, (wanted, emitted)) in expected.iter().zip(&actual).enumerate() {
        if wanted != emitted {
            let line = wanted.line;
            let index = actual[..position]
                .iter()
                .filter(|event| event.line == line)
                .count();
            let kind = |kind: &str| {
                if kind == "drive" {
                    "play"
                } else {
                    "instruction"
                }
            };
            return Ok(Some(format!(
                "FAIL branch: line {line}: event {index} is a {} at {} cycles; the controller program has a {} at {}",
                kind(&emitted.kind),
                emitted.start_cycles,
                kind(&wanted.kind),
                wanted.start_cycles,
            )));
        }
    }
    Ok(None)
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
