// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, Error, EventKind, Gate, Kernel, NS, Schedule, Scheduled, Target,
    compile,
    export::{ControllerProgram, EventKind as ControllerEventKind, ExportOptions, Format},
    system::QuantumSystem,
};
use serde_json::json;

// [docs:kernel]
fn drive_and_measure(chip: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("drive_and_measure", chip, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let envelope = kernel.gaussian(NS.checked_scale(40.0)?, 0.5, NS.checked_scale(10.0)?)?;
        kernel.drive(&mut drive, envelope)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
        kernel.readout(&mut readout, probe)?;
        Ok(())
    })
}
// [/docs:kernel]

// [docs:lane_check]
fn concurrent_drives(scheduled: &Scheduled, limit: i32) -> Result<Vec<(i64, i32)>, Error> {
    let mut edges = Vec::new();
    for event in scheduled.events(1000)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
            && kind == "drive"
            && *length > 0
        {
            edges.push((start, 1));
            edges.push((start + length, -1));
        }
    }
    edges.sort_unstable(); // An end sorts before a start at the same cycle.
    let mut active = 0;
    let mut violations = Vec::new();
    for (cycle, step) in edges {
        active += step;
        if step > 0 && active > limit {
            violations.push((cycle, active));
        }
    }
    Ok(violations)
}
// [/docs:lane_check]

// [docs:flip_four]
fn flip_four(chip: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("flip_four", chip, |kernel| {
        for carrier in 0..4 {
            let qudit = kernel.qudit(carrier)?;
            let mut drive = kernel.drive_line(&qudit)?;
            let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
            kernel.drive_calibrated(&mut drive, flip)?;
        }
        Ok(())
    })
}
// [/docs:flip_four]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("kernel"); // docs:hide
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1", "name": "one-qubit", "clock_ghz": 1.0,
        "model": {"kind": "transmon"},
        "qudits": [{"index": 0, "frequency_hz": 5.0e9, "t1_us": 50.0, "t2_star_us": 30.0,
                    "anharmonicity_hz": -2.0e8}],
    }))?;
    let chip = system.target()?;
    let kernel = drive_and_measure(&chip)?;

    // [docs:export]
    docs_snippets::region("export"); // docs:hide
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let bytes = scheduled.export_v2(&ExportOptions::new(system.name(), &chip))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    assert_eq!(program.format, Format::ControllerV2);
    println!("format: cudaq-pulse.controller/2");
    println!("{:8} {:>4} {:>6} {:>6}", "kind", "line", "start", "length");
    for event in &program.events {
        let kind = match event.kind {
            ControllerEventKind::Drive => "play",
            ControllerEventKind::Sync => "sync",
            ControllerEventKind::Readout => "readout",
            kind => panic!("unexpected event: {kind:?}"),
        };
        let line = event
            .line
            .map_or_else(|| "None".to_owned(), |line| line.to_string());
        let start = event.start_cycles.unwrap();
        let length = event.duration_cycles.unwrap();
        println!("{kind:8} {line:>4} {start:>6} {length:>6}");
    }
    // [/docs:export]

    docs_snippets::region("lane_check"); // docs:hide
    docs_snippets::region("flip_four"); // docs:hide
    let surface = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let scheduled = compile(&flip_four(&surface)?, &CompileOptions::default())?.lower(&[])?;
    println!(
        "(cycle, drives at once): {:?}",
        concurrent_drives(&scheduled, 2)?
    );

    // [docs:limited]
    docs_snippets::region("limited"); // docs:hide
    let limited = Target::from_json(include_str!(
        "../targets/schedule_resources_transmons_limited.json"
    ))?;
    let options = CompileOptions {
        schedule: Schedule::Rcp,
        ..CompileOptions::default()
    };
    let program = compile(&flip_four(&limited)?, &options)?.lower(&[])?;
    let events = program.events(1000)?;
    let mut starts: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| event.start_cycles)
        .collect();
    starts.sort_unstable();
    println!("violations: {:?}", concurrent_drives(&program, 2)?);
    println!("pulse starts: {starts:?}");
    // [/docs:limited]
    Ok(())
}
