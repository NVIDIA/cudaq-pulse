// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, EventKind, IrLevel, Schedule, backends::ValidationStatus, compile,
    export::ExportOptions,
};
use cudaq_pulse_examples::{ExampleResult, toy_isa};
use serde_json::Value;

fn main() -> ExampleResult {
    // [docs:description]
    docs_snippets::region("description"); // docs:hide
    let target = toy_isa::target()?;
    let description: Value = serde_json::from_str(&target.canonical_json())?;
    // [/docs:description]

    // [docs:wiring]
    docs_snippets::region("wiring"); // docs:hide
    let control = &description["control_system"];
    let controllers = control["controllers"].as_array().unwrap();
    let first = &controllers[0]["limits"];
    println!("model:      {}", first["model"].as_str().unwrap());
    println!("max pulses: {}", first["max_pulses"]);
    // [/docs:wiring]

    // [docs:qudits]
    docs_snippets::region("qudits"); // docs:hide
    let qudits = target
        .carrier_ids()
        .iter()
        .copied()
        .zip(target.qudit_frequencies_hz().iter().copied())
        .collect::<Vec<_>>();
    // [/docs:qudits]
    assert_eq!(qudits, [(0, 5.0e9), (1, 5.3e9), (2, 5.6e9)]);

    // [docs:qpu]
    docs_snippets::region("qpu"); // docs:hide
    println!("controllers: {}", controllers.len());
    println!(
        "second line drives: {}",
        controllers[1]["limits"]["drive_lines"]
    );
    // [/docs:qpu]

    docs_snippets::region("ramsey"); // docs:hide

    // [docs:scheduled_ir]
    docs_snippets::region("scheduled_ir"); // docs:hide
    let options = CompileOptions {
        schedule: Schedule::Rcp,
        ..Default::default()
    };
    let scheduled = compile(&toy_isa::ramsey_then_reset(&target)?, &options)?.lower(&[])?;
    let ir = scheduled.mlir(IrLevel::Pulse)?;
    for line in ir.lines() {
        let Some((_, operation)) = line.split_once(" = pulse.") else {
            continue;
        };
        let Some((kind, _)) = operation.split_once(' ') else {
            continue;
        };
        let cycles = |key: &str| {
            line.split_once(key)
                .and_then(|(_, value)| value.split_once(" : i64"))
                .and_then(|(value, _)| value.parse::<i64>().ok())
        };
        if let (Some(start), Some(duration)) =
            (cycles("start_cycles = "), cycles("duration_cycles = "))
        {
            println!(
                "{:<23} start {start:>3}  length {duration:>3}",
                format!("pulse.{kind}")
            );
        }
    }
    // [/docs:scheduled_ir]

    // [docs:export]
    docs_snippets::region("export"); // docs:hide
    let bytes = scheduled.export_v1(&ExportOptions::new("toy-qpu", &target), None)?;
    let program: Value = serde_json::from_slice(&bytes)?;
    for event in program["events"].as_array().unwrap() {
        let kind = event["kind"].as_str().unwrap();
        if !matches!(kind, "drive" | "readout") {
            continue;
        }
        let start = event["start_cycles"].as_i64().unwrap();
        let gigahertz = event["frequency_hz"].as_f64().unwrap() / 1e9;
        let phase = event["phase_rad"].as_f64().unwrap();
        println!("{kind:<7} at {start:>3}: {gigahertz:.3} GHz, {phase:.6} rad");
    }
    // [/docs:export]

    // [docs:reset_condition]
    docs_snippets::region("reset_condition"); // docs:hide
    let condition = &program["events"][6]["conditions"][0];
    println!("test: {}", condition["test"].as_str().unwrap());
    println!("on readouts: {}", condition["readouts"]);
    // [/docs:reset_condition]

    docs_snippets::region("state"); // docs:hide
    docs_snippets::region("wire"); // docs:hide
    docs_snippets::region("channel"); // docs:hide
    docs_snippets::region("wait"); // docs:hide
    docs_snippets::region("refuse"); // docs:hide
    docs_snippets::region("frame"); // docs:hide
    docs_snippets::region("waveforms"); // docs:hide
    docs_snippets::region("play"); // docs:hide
    docs_snippets::region("submit"); // docs:hide
    docs_snippets::region("answer"); // docs:hide
    docs_snippets::region("emit"); // docs:hide
    docs_snippets::region("tested_bit"); // docs:hide
    docs_snippets::region("arm"); // docs:hide
    docs_snippets::region("restore_phases"); // docs:hide
    docs_snippets::region("branch_code"); // docs:hide
    docs_snippets::region("units"); // docs:hide
    docs_snippets::region("check"); // docs:hide
    docs_snippets::region("lower"); // docs:hide

    // [docs:listing_head]
    docs_snippets::region("listing_head"); // docs:hide
    let toy = toy_isa::lower(&bytes)?;
    let listing = toy.to_string();
    for line in listing.lines().take(10) {
        println!("{line}");
    }
    // [/docs:listing_head]

    // [docs:listing_tail]
    docs_snippets::region("listing_tail"); // docs:hide
    for line in listing.lines().skip(10) {
        println!("{line}");
    }
    // [/docs:listing_tail]

    docs_snippets::region("read_back"); // docs:hide
    docs_snippets::region("backend"); // docs:hide

    // [docs:validate]
    docs_snippets::region("validate"); // docs:hide
    let report = toy_isa::ToyBackend.validate()?;
    println!("{}", report.summary());
    // [/docs:validate]

    // [docs:skips]
    docs_snippets::region("skips"); // docs:hide
    for row in report
        .rows()
        .iter()
        .filter(|row| row.status == ValidationStatus::Skip)
    {
        println!("SKIP {}", row.name);
    }
    // [/docs:skips]

    // [docs:own_program]
    docs_snippets::region("own_program"); // docs:hide
    let mut played = toy
        .events()?
        .into_iter()
        .map(|event| (event.kind.to_owned(), event.line, Some(event.start_cycles)))
        .collect::<Vec<_>>();
    let table = scheduled.events(1000)?;
    let mut expected = table
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed { kind, line, .. } if matches!(kind.as_str(), "drive" | "readout") => {
                Some((kind.clone(), *line, event.start_cycles))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    played.sort();
    expected.sort();
    println!(
        "plays as scheduled: {}",
        if played == expected { "True" } else { "False" }
    );
    // [/docs:own_program]
    assert_eq!(played, expected);
    Ok(())
}
