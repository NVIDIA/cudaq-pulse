// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::backends::{
    BackendError, BackendValidator, FORMAT, FlatProgram, ValidationEvent, ValidationStatus,
};
use serde_json::{Value, json};

fn flat_program(events: Value, limits: Value) -> FlatProgram {
    FlatProgram::from_value(json!({
        "format": FORMAT,
        "clock_ghz": 1.0,
        "lines": [],
        "events": events,
        "limits": limits,
    }))
    .unwrap()
}

fn readback(kind: &str, start_cycles: i64, duration_cycles: Option<i64>) -> ValidationEvent {
    ValidationEvent {
        kind: kind.into(),
        line: 0,
        start_cycles,
        duration_cycles,
    }
}

#[test]
fn probes_require_an_incompatibility_error() {
    let mut validator = BackendValidator::new("test");
    validator.check_probe::<()>(
        "refused",
        "an unknown format",
        Err(BackendError::Incompatible("unknown format".into())),
    );
    validator.check_probe("accepted", "an unknown format", Ok(()));
    validator.check_probe::<()>(
        "execution_error",
        "an unknown format",
        Err(BackendError::Execution("bad instruction".into())),
    );
    let report = validator.finish();
    assert!(!report.ok());
    assert_eq!(report.rows()[0].status, ValidationStatus::Pass);
    assert_eq!(report.rows()[1].status, ValidationStatus::Fail);
    assert_eq!(report.rows()[2].status, ValidationStatus::Fail);
    assert_eq!(report.summary(), "backend 'test': 1 passed, 2 failed");
}

#[test]
fn an_all_refused_corpus_fails_even_with_a_passing_probe() {
    let program = flat_program(json!([]), Value::Null);
    let mut validator = BackendValidator::new("test");
    validator.check_probe::<()>(
        "probe",
        "an unknown format",
        Err(BackendError::Incompatible("unknown format".into())),
    );
    validator.check_program::<()>(
        "play",
        &program,
        Err(BackendError::Incompatible("no drive support".into())),
        |_| panic!("a refused artifact must never be read back"),
    );
    let report = validator.finish();
    assert!(!report.ok());
    assert_eq!(report.rows()[1].status, ValidationStatus::Refused);
    assert_eq!(
        report.rows()[2].to_string(),
        "FAIL corpus: the backend refused every program"
    );
}

#[test]
fn readback_checks_program_count_line_and_link_timing() {
    let program = flat_program(
        json!([
            {"index": 0, "kind": "drive", "line": 0, "start_cycles": 2, "duration_cycles": 2, "conditions": []},
            {"index": 1, "kind": "submit", "link": 0, "start_cycles": 8, "duration_cycles": 0, "conditions": []},
        ]),
        Value::Null,
    );
    let pulse = readback("play", 2, Some(2));
    let mut validator = BackendValidator::new("test");
    validator.check_program("count", &program, Ok(()), |_| Ok(Some(Vec::new())));
    validator.check_program("matched", &program, Ok(()), |_| {
        Ok(Some(vec![vec![readback("call", 8, None), pulse.clone()]]))
    });
    validator.check_program("timing", &program, Ok(()), |_| {
        Ok(Some(vec![vec![pulse, readback("call", 9, None)]]))
    });
    let report = validator.finish();
    assert_eq!(
        report.rows()[0].to_string(),
        "FAIL count: emitted 0 programs, expected 1"
    );
    assert_eq!(report.rows()[1].status, ValidationStatus::Pass);
    assert_eq!(
        report.rows()[2].to_string(),
        "FAIL timing: link 0: event 0 is a call at 9 cycles; the controller program has a call at 8"
    );
}

#[test]
fn limits_apply_to_emitted_pulse_count_and_spacing() {
    let events = json!([
        {"index": 0, "kind": "drive", "line": 0, "start_cycles": 0, "duration_cycles": 2, "conditions": []},
        {"index": 1, "kind": "drive", "line": 0, "start_cycles": 2, "duration_cycles": 2, "conditions": []},
    ]);
    let build = |supports, instruction_cycles| {
        flat_program(
            events.clone(),
            json!({
                "cycles_per_timestep": 1,
                "max_pulses": 1,
                "instruction_cycles": instruction_cycles,
                "supports": supports,
            }),
        )
    };
    let read = |_: &()| {
        Ok(Some(vec![vec![
            readback("play", 0, Some(2)),
            readback("play", 2, Some(2)),
        ]]))
    };
    let mut validator = BackendValidator::new("test");
    validator.check_program("resident", &build(vec!["drive"], 2), Ok(()), read);
    validator.check_program("spacing", &build(vec!["loop"], 4), Ok(()), read);
    validator.check_program("rolled", &build(vec!["loop"], 2), Ok(()), read);
    let report = validator.finish();
    assert_eq!(
        report.rows()[0].to_string(),
        "FAIL resident: emitted 2 pulses; the controller plays at most 1"
    );
    assert_eq!(
        report.rows()[1].to_string(),
        "FAIL spacing: line 0: two pulses start 2 cycles apart; the controller issues one per 4"
    );
    assert_eq!(report.rows()[2].status, ValidationStatus::Pass);
}

#[cfg(feature = "macros")]
#[test]
fn generated_corpus_uses_the_controller_override_and_partitions() {
    use std::cell::RefCell;

    use cudaq_pulse::backends::{Backend, TimedInstruction, validate_flat};

    #[derive(Default)]
    struct Readback {
        programs: RefCell<Vec<(i64, Vec<TimedInstruction>)>>,
    }

    impl Backend for Readback {
        type Artifact = Vec<TimedInstruction>;
        type Output = ();

        fn name(&self) -> &str {
            "readback"
        }

        fn control_system(&self) -> Value {
            json!({"controllers": [{"clock_ghz": 1.0}]})
        }

        fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
            FlatProgram::check_format(&program.format)?;
            if program
                .events
                .iter()
                .any(|event| event.kind == "forward_outcome")
            {
                return Err(BackendError::Incompatible("unsupported forwarding".into()));
            }
            let events: Vec<_> = program
                .events
                .iter()
                .filter_map(|event| {
                    Some(TimedInstruction {
                        kind: event.kind.clone(),
                        line: event.line.or(event.link)?,
                        start_cycles: event.start_cycles?,
                        duration_cycles: event.duration_cycles?,
                    })
                })
                .collect();
            self.programs
                .borrow_mut()
                .push((program.controller, events.clone()));
            Ok(events)
        }

        fn run(&self, _artifact: &Self::Artifact, _shots_count: usize) -> Result<(), BackendError> {
            panic!("flat validation should only emit and read back")
        }

        fn events(&self, artifact: &Self::Artifact) -> Option<Vec<Vec<TimedInstruction>>> {
            Some(vec![artifact.clone()])
        }
    }

    let backend = Readback::default();
    let controller = json!({
        "clock_ghz": 2.0,
        "cycles_per_timestep": 6,
        "min_pulse_cycles": 64,
        "feedback_latency_cycles": 90,
    });
    let report = validate_flat(&backend, Some(&controller)).unwrap();
    assert_eq!(
        report.summary(),
        "backend 'readback': 20 passed",
        "{report}"
    );
    let programs = backend.programs.borrow();
    let wait = &programs[2].1;
    let drives: Vec<_> = wait.iter().filter(|event| event.kind == "drive").collect();
    assert_eq!(drives[0].duration_cycles, 96);
    assert_eq!(drives[1].start_cycles - drives[0].start_cycles, 696);
    let branch = &programs[8].1;
    let probe = branch.iter().find(|event| event.kind == "readout").unwrap();
    let feedback = branch.iter().rfind(|event| event.kind == "drive").unwrap();
    assert_eq!(
        feedback.start_cycles - (probe.start_cycles + probe.duration_cycles),
        90
    );
    assert_eq!(programs[16].0, 0);
    assert_eq!(programs[17].0, 1);
    assert!(programs[16].1.iter().any(|event| event.kind == "readout"));
    assert!(programs[17].1.iter().all(|event| event.kind != "readout"));
}

#[cfg(feature = "macros")]
#[test]
fn structured_validation_checks_retained_loops_and_shared_physical_lines() {
    use cudaq_pulse::{
        backends::{Backend, STRUCTURED_FORMAT, validate},
        export::{ControllerEvent, ControllerProgram, EventKind, LineRole},
    };

    struct Structured {
        flat: bool,
        shift_readouts: bool,
    }

    fn expand(events: &[ControllerEvent], shift: i64, readback: &mut Vec<ValidationEvent>) {
        for event in events {
            if event.kind == EventKind::Loop {
                let period = event.period_cycles.unwrap();
                for trip in 0..event.trips.unwrap() {
                    expand(&event.body, shift + trip * period, readback);
                }
            } else if let (Some(line), Some(start)) = (
                event.line.map(|line| line as i64).or(event.link),
                event.start_cycles,
            ) {
                readback.push(ValidationEvent {
                    kind: event.kind.to_string(),
                    line,
                    start_cycles: start + shift,
                    duration_cycles: event.duration_cycles,
                });
            }
        }
    }

    impl Backend for Structured {
        type Artifact = Vec<ValidationEvent>;
        type Output = ();

        fn name(&self) -> &str {
            "structured"
        }

        fn control_system(&self) -> Value {
            json!({"controllers": [{"clock_ghz": 1.0, "instruction_cycles": 4}]})
        }

        fn formats(&self) -> &[&str] {
            if self.flat {
                &[FORMAT, STRUCTURED_FORMAT]
            } else {
                &[STRUCTURED_FORMAT]
            }
        }

        fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
            assert!(
                self.flat,
                "structured-only backends never receive a flat program"
            );
            FlatProgram::check_format(&program.format)?;
            if program
                .events
                .iter()
                .any(|event| event.kind == "forward_outcome")
            {
                return Err(BackendError::Incompatible("unsupported forwarding".into()));
            }
            Ok(program
                .events
                .iter()
                .filter_map(|event| {
                    Some(ValidationEvent {
                        kind: event.kind.clone(),
                        line: event.line.or(event.link)?,
                        start_cycles: event.start_cycles?,
                        duration_cycles: event.duration_cycles,
                    })
                })
                .collect())
        }

        fn emit_structured(&self, program: &Value) -> Result<Self::Artifact, BackendError> {
            let program: ControllerProgram = serde_json::from_value(program.clone())
                .map_err(|error| BackendError::Incompatible(error.to_string()))?;
            let mut readback = Vec::new();
            expand(&program.events, 0, &mut readback);
            if self.shift_readouts
                && let Some(line) = program
                    .lines
                    .iter()
                    .find(|line| line.role == LineRole::Readout && line.qudits.len() == 2)
                && let Some(event) = readback
                    .iter_mut()
                    .find(|event| event.kind == "readout" && event.line == line.line as i64)
            {
                event.start_cycles += 1;
            }
            Ok(readback)
        }

        fn run(&self, _artifact: &Self::Artifact, _shots_count: usize) -> Result<(), BackendError> {
            panic!("validation should only emit and read back")
        }

        fn validation_events(
            &self,
            artifact: &Self::Artifact,
        ) -> Result<Option<Vec<Vec<ValidationEvent>>>, BackendError> {
            Ok(Some(vec![artifact.clone()]))
        }
    }

    let report = validate(
        &Structured {
            flat: true,
            shift_readouts: false,
        },
        None,
    )
    .unwrap();
    assert_eq!(
        report.summary(),
        "backend 'structured': 36 passed",
        "{report}"
    );
    assert!(report.rows().iter().any(|row| row.name == "loop (/2)"));
    assert!(
        report
            .rows()
            .iter()
            .any(|row| row.name == "several_controllers[1] (/1)")
    );

    let report = validate(
        &Structured {
            flat: false,
            shift_readouts: true,
        },
        None,
    )
    .unwrap();
    assert_eq!(
        report.summary(),
        "backend 'structured': 17 passed, 1 failed",
        "{report}"
    );
    assert!(
        report
            .rows()
            .iter()
            .all(|row| !row.name.starts_with("several_controllers"))
    );
    let failed = report
        .rows()
        .iter()
        .find(|row| row.status == ValidationStatus::Fail)
        .unwrap();
    assert_eq!(failed.name, "shared_line");
    assert!(
        failed
            .detail
            .as_deref()
            .is_some_and(|detail| detail.contains("event 0"))
    );
}

#[cfg(feature = "macros")]
#[test]
fn emulator_validation_matches_the_cpu_ensemble_and_checks_shot_count() {
    use cudaq_pulse::backends::{
        Backend, BackendRegistry, ValidationOptions, validate_with_options,
    };

    struct Emulator {
        level: i64,
        omit_shot: bool,
    }

    impl Backend for Emulator {
        type Artifact = usize;
        type Output = ();

        fn name(&self) -> &str {
            "emulator"
        }

        fn control_system(&self) -> Value {
            json!({"controllers": [{"clock_ghz": 1.0}]})
        }

        fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
            FlatProgram::check_format(&program.format)?;
            let acquisitions = program
                .events
                .iter()
                .filter(|event| event.kind == "readout")
                .count();
            if acquisitions == 0
                || program
                    .events
                    .iter()
                    .any(|event| !matches!(event.kind.as_str(), "readout" | "sync"))
            {
                return Err(BackendError::Incompatible(
                    "only supports acquisition".into(),
                ));
            }
            Ok(acquisitions)
        }

        fn run(&self, _artifact: &Self::Artifact, _shots_count: usize) -> Result<(), BackendError> {
            panic!("validation should never run the backend on hardware")
        }

        fn emulate(
            &self,
            measurements: &Self::Artifact,
            shots_count: usize,
        ) -> Result<Option<Vec<Vec<i64>>>, BackendError> {
            assert_eq!(*measurements, 2);
            Ok(Some(vec![
                vec![self.level; *measurements];
                shots_count - usize::from(self.omit_shot)
            ]))
        }
    }

    let options = ValidationOptions {
        shots_count: 17,
        tolerance: 0.01,
    };
    let registry = BackendRegistry::default();
    registry
        .register("emulator", || {
            Ok(Emulator {
                level: 0,
                omit_shot: false,
            })
        })
        .unwrap();
    let report = registry.validate("emulator", None, &options).unwrap();
    assert!(report.ok(), "{report}");
    assert!(
        report
            .rows()
            .iter()
            .any(|row| row.name == "shared_line" && row.status == ValidationStatus::Pass)
    );

    for (backend, message) in [
        (
            Emulator {
                level: 1,
                omit_shot: false,
            },
            "measurement 0: the emulator gives 1 in 1.000 of shots, the simulator 0.000 (tolerance 0.010)",
        ),
        (
            Emulator {
                level: 0,
                omit_shot: true,
            },
            "the emulator returned 16 shots, expected 17",
        ),
    ] {
        let report = validate_with_options(&backend, None, &options).unwrap();
        let failure = report
            .rows()
            .iter()
            .find(|row| row.name == "shared_line")
            .unwrap();
        assert_eq!(failure.status, ValidationStatus::Fail);
        assert_eq!(failure.detail.as_deref(), Some(message));
    }
}

#[cfg(feature = "macros")]
#[test]
fn cpu_emulator_reference_matches_python_runtime_frequency_and_timeouts() {
    use cudaq_pulse::backends::{Backend, ValidationOptions, validate_with_options};

    struct PythonReference;

    impl Backend for PythonReference {
        type Artifact = &'static [f64];
        type Output = ();

        fn name(&self) -> &str {
            "python_reference"
        }

        fn control_system(&self) -> Value {
            json!({"controllers": [{"clock_ghz": 1.0}]})
        }

        fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
            FlatProgram::check_format(&program.format)?;
            if program
                .events
                .iter()
                .any(|event| event.kind == "forward_outcome")
            {
                return Err(BackendError::Incompatible("unsupported forwarding".into()));
            }
            let service = program
                .events
                .iter()
                .find_map(|event| event.function.as_deref());
            let measurements = program
                .events
                .iter()
                .filter(|event| event.kind == "readout")
                .count();
            // Exact probabilities from the Python validator's CPU reference corpus.
            match (service, measurements) {
                (Some("echo" | "timed_echo"), 3) => Ok(&[0.0, 0.0, 0.9929574]),
                (Some("gain"), 1) => Ok(&[0.0]),
                (Some("retune"), 1) => Ok(&[0.0370698]),
                _ => Err(BackendError::Incompatible("no reference outcomes".into())),
            }
        }

        fn run(&self, _artifact: &Self::Artifact, _shots_count: usize) -> Result<(), BackendError> {
            panic!("validation should never run the backend on hardware")
        }

        fn emulate(
            &self,
            probabilities: &Self::Artifact,
            shots_count: usize,
        ) -> Result<Option<Vec<Vec<i64>>>, BackendError> {
            Ok(Some(
                (0..shots_count)
                    .map(|shot| {
                        probabilities
                            .iter()
                            .map(|p| i64::from((shot as f64) < p * shots_count as f64))
                            .collect()
                    })
                    .collect(),
            ))
        }
    }

    let options = ValidationOptions {
        shots_count: 20_000,
        tolerance: 0.0001,
    };
    let report = validate_with_options(&PythonReference, None, &options).unwrap();
    for name in [
        "answer_timeout",
        "timeout_function",
        "runtime",
        "runtime_frequency",
    ] {
        let result = report.rows().iter().find(|row| row.name == name).unwrap();
        assert_eq!(result.status, ValidationStatus::Pass, "{result}");
    }
}
