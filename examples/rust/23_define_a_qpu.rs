// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile cross-controller feedback and export the single-controller form in /2.

use std::{env, fs};

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, EventKind, Schedule, Scheduled, Target, compile,
    export::{ControllerProgram, EventKind as ExportEventKind, ExportOptions, Format},
    kernel,
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

#[kernel]
fn measure_and_correct(correction: &ClassicalFunction) -> BuildResult<()> {
    let measured = qudit(0)?;
    let partner = qudit(2)?;
    let mut readout = readout_line(&measured)?;
    let mut drive = drive_line(&partner)?;
    let probe = square(200, 0.05)?;
    let outcome = readout(&mut readout, probe)?;
    let mut request = submit_classical(correction, &[ClassicalArgument::Measurements(&[outcome])])?;
    let reply = wait_classical(&mut request, None)?;
    let [ClassicalAnswer::Bit(flip)] = reply.answers.as_slice() else {
        unreachable!("correction returns one bit");
    };
    sync(&mut readout, &mut drive)?;
    if *flip {
        let pulse = gaussian(40, 0.5, 10)?;
        drive(&mut drive, pulse)?;
    }
    Ok(())
}

fn schedule_correction(chip: &Target) -> ExampleResult<Scheduled> {
    let mut correction = ClassicalFunction::new("correction__1", 400.0);
    correction.args = vec![ClassicalType::Bits(1)];
    correction.results = vec![ClassicalType::Bits(1)];
    let kernel = measure_and_correct(chip, &correction)?;
    let options = CompileOptions {
        schedule: Schedule::Rcp,
        ..CompileOptions::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?)
}

fn check_system_file(single_controller: &Target) -> ExampleResult {
    let qudits = [0, 1, 2, 3].map(|index| {
        json!({
            "index": index,
            "frequency_hz": single_controller.qudit_frequencies_hz()[index],
            "t1_us": 0.0,
            "t2_star_us": 0.0,
            "anharmonicity_hz": -2.0e8,
        })
    });
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "reference_qpu",
        "model": {"kind": "transmon"},
        "qudits": qudits,
        "control_system": {
            "controllers": [{"drive_lines":[0, 1, 2, 3], "readout_lines":[0, 1, 2, 3]}],
            "links": {"feedback": {"fixed_ns": 40.0, "feedback_ns": 20.0, "controllers":[0]}},
        },
    }))?;
    let record = system.as_dict();
    let path = env::temp_dir().join(format!("cudaq-pulse-qpu-{}.json", std::process::id()));
    fs::write(&path, serde_json::to_string_pretty(&record)?)?;
    let loaded = QuantumSystem::load(&path)?;
    fs::remove_file(&path)?;
    assert_eq!(record, loaded.as_dict());
    println!("saved and loaded {}", record["format"].as_str().unwrap());

    let mut broken = record;
    broken["control_system"]["controllers"][0]["drive_lines"][2] = json!(30);
    let Err(error) = QuantumSystem::from_dict(&broken) else {
        panic!("the drive line cannot reach carrier 30");
    };
    let [problem] = error.problems() else {
        panic!("unexpected wiring diagnostic: {error}");
    };
    assert_eq!(problem.path, "control_system.controllers[0].drive_lines[2]");
    println!("{}: {}", problem.path, problem.message);
    Ok(())
}

fn main() -> ExampleResult {
    // The two-controller compile target preserves the installed wiring.
    let two = Target::from_json(include_str!("targets/qpu_two_controllers.json"))?;
    let cross = schedule_correction(&two)?;
    let events = cross.events(10_000)?;
    let windows: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| {
            let EventKind::Timed { kind, .. } = &event.kind else {
                return None;
            };
            Some((kind.as_str(), event.start_cycles?))
        })
        .collect();
    assert_eq!(
        windows,
        [
            ("readout", 0),
            ("submit", 200),
            ("answer", 1122),
            ("drive", 1122)
        ]
    );
    println!("cross-controller schedule: {windows:?}");
    let error = cross
        .export_v2(&ExportOptions::new("transmon_surface17", &two))
        .unwrap_err();
    assert!(matches!(
        error,
        Error::InvalidExport("the program needs a single controller")
    ));
    println!("cross-controller /2 boundary: {error}");

    let one = Target::from_json(include_str!("targets/qpu_one_controller.json"))?;
    let scheduled = schedule_correction(&one)?;
    let options = ExportOptions {
        qudits: &[0, 2],
        ..ExportOptions::new("transmon_surface17", &one)
    };
    let bytes = scheduled.export_v2(&options)?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    assert_eq!(program.format, Format::ControllerV2);
    assert_eq!(program.schedule, "rcp");
    assert_eq!(
        program.manifest.functions[0].link_name.as_deref(),
        Some("feedback")
    );
    let windows: Vec<_> = program
        .events
        .iter()
        .map(|event| (event.kind, event.start_cycles))
        .collect();
    assert_eq!(
        windows,
        [
            (ExportEventKind::Readout, Some(0)),
            (ExportEventKind::Call, Some(200)),
            (ExportEventKind::Answer, Some(1120)),
            (ExportEventKind::Sync, Some(200)),
            (ExportEventKind::Drive, Some(1120)),
        ]
    );
    println!("single-controller /2 schedule: {windows:?}");
    check_system_file(&one)
}
