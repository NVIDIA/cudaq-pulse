// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Cond, EventKind, Gate, Kernel, Line, NS, Scheduled, Target, compile,
    export::{ControllerProgram, ExportOptions},
    system::QuantumSystem,
};
use cudaq_pulse_examples::{
    ExampleResult, control_systems_compared::Fixture, surface17, transmon_target,
};
use serde_json::{Value, json};

// [docs:setup]
fn decoder() -> ClassicalFunction {
    let mut decode = ClassicalFunction::new("decode__1", 500.0);
    decode.minimum_ns = 300.0;
    decode.nominal_ns = 400.0;
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    decode
}

fn qpu(base: &Target, feedback_ns: f64) -> ExampleResult<Target> {
    let feedback_cycles = NS.checked_scale(feedback_ns)?.to_cycles(base.clock_ghz())?;
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "round_budget_controller",
        "model": {"kind": "transmon"},
        "clock_ghz": base.clock_ghz(),
        "qudits": [{
            "index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {
            "controllers": [{"feedback_latency_cycles": feedback_cycles}],
            "links": {"decoder": {"feedback_ns": 50.0}},
        },
    }))?;
    let control: Value = serde_json::from_str(&system.target()?.canonical_json())?;
    let mut target: Value = serde_json::from_str(&base.canonical_json())?;
    target["control_system"] = control["control_system"].clone();
    Ok(Target::from_json(target.to_string())?)
}
// [/docs:setup]

// [docs:round]
fn round_on(
    target: &Target,
    ancilla: i64,
    data: &[i64],
    cz_ns: f64,
    timeout_ns: f64,
) -> ExampleResult<Scheduled> {
    let decode = decoder();
    let cz_slot = NS.checked_scale(cz_ns)?;
    let kernel = Kernel::new("corrected", target, |kernel| {
        let qudit = kernel.qudit(ancilla)?;
        let mut ancilla_drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let mut data_drives = data
            .iter()
            .map(|&carrier| {
                let qudit = kernel.qudit(carrier)?;
                kernel.drive_line(&qudit)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let half = ancilla_drive.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut ancilla_drive, half)?;
        for data in &mut data_drives {
            kernel.sync(&mut [(&mut ancilla_drive).into(), (&mut *data).into()])?;
            kernel.wait(&mut ancilla_drive, cz_slot.clone())?;
            kernel.wait(&mut *data, cz_slot.clone())?;
            kernel.sync(&mut [(&mut ancilla_drive).into(), (&mut *data).into()])?;
        }
        kernel.drive_calibrated(&mut ancilla_drive, half)?;

        kernel.sync(&mut [(&mut ancilla_drive).into(), (&mut readout).into()])?;
        let outcome = kernel.readout_calibrated(&mut readout, measurement)?;
        let mut request =
            kernel.submit_classical(&decode, &[ClassicalArgument::Measurements(&[outcome])])?;
        let reply = kernel.wait_classical(&mut request, Some(timeout_ns))?;
        let (Some(in_time), [ClassicalAnswer::Bit(answer)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "decoder needs one bit and a timeout",
            ));
        };
        let mut lines = vec![Line::from(&mut ancilla_drive), Line::from(&mut readout)];
        lines.extend(data_drives.iter_mut().map(Line::from));
        kernel.sync(&mut lines)?;

        let in_time = Cond::from(in_time);
        let correction = (in_time.clone() & *answer) | (!in_time & Cond::from(outcome));
        let data = data_drives
            .first_mut()
            .ok_or(BuildError::InvalidInput("the round needs data qudits"))?;
        let flip = data.calibration(kernel, Gate::X, [0, 1])?;
        kernel.if_cond(&correction, |kernel, reached| {
            if reached {
                kernel.drive_calibrated(data, flip)?;
            }
            Ok(())
        })
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn main() -> ExampleResult {
    docs_snippets::region("setup"); // docs:hide
    docs_snippets::region("round"); // docs:hide
    let base = transmon_target()?;
    let system = surface17::physical_system()?;
    let z2 = surface17::qudit_by_label(&system, "Z2")?.index;
    let fixture = Fixture::load()?;
    let data = fixture
        .cz_layers
        .iter()
        .flatten()
        .filter_map(|&(ancilla, data)| (ancilla as i64 == z2).then_some(data as i64))
        .collect::<Vec<_>>();
    let target = qpu(&base, 100.0)?;
    let scheduled = round_on(&target, z2, &data, fixture.cz_ns, 1000.0)?;
    println!("{} ns", scheduled.duration()?.as_nanoseconds()); // 1862.5 ns
    // [/docs:round]
    assert_eq!(data.len(), 4);
    assert_eq!(scheduled.duration_cycles()?, 3725);

    // [docs:stages]
    docs_snippets::region("stages"); // docs:hide
    let clock = target.clock_ghz();
    let events = scheduled.events(128)?;
    let windows = |operation: &str, carrier: i64| {
        events
            .root_events()
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    duration_cycles: Some(duration),
                    ..
                } if kind == operation && *qudit == carrier => {
                    event.start_cycles.map(|start| (start, start + duration))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let turns = windows("drive", z2);
    let [first_turn, second_turn] = turns.as_slice() else {
        return Err("the ancilla needs two basis changes".into());
    };
    let waits = windows("wait", z2);
    let [first_cz, _, _, last_cz] = waits.as_slice() else {
        return Err("the round needs four CZ slots".into());
    };
    let measured = windows("readout", z2)
        .first()
        .copied()
        .ok_or("the round needs an ancilla readout")?;
    let correction = windows("drive", data[0])
        .first()
        .copied()
        .ok_or("the round needs a correction")?;

    let bytes = scheduled.export_v2(&ExportOptions::new("transmon_surface17", &target))?;
    let controller = ControllerProgram::from_bytes(&bytes)?;
    let [call] = controller.calls.as_slice() else {
        return Err("one round submits one decoder call".into());
    };
    let submit = call
        .submit_cycles
        .ok_or("decoder submission needs a time")?;
    let due = call.due_cycles.ok_or("decoder answer needs a deadline")?;
    let stages = [
        ("turn Z2 to the X basis", *first_turn),
        ("four CZs", (first_cz.0, last_cz.1)),
        ("turn Z2 back", *second_turn),
        ("read Z2 out", measured),
        ("feedback latency", (measured.1, submit)),
        ("decoder's answer", (submit, due)),
        ("correction", correction),
    ];
    let mut total_cycles = 0;
    for (name, (start, end)) in stages {
        let cycles = end - start;
        println!("{name:23} {:7.1} ns", cycles as f64 / clock);
        total_cycles += cycles;
    }
    println!("{:23} {:7.1} ns", "the round", total_cycles as f64 / clock);
    // [/docs:stages]
    assert_eq!(
        stages.map(|(_, (start, end))| end - start),
        [80, 784, 80, 400, 200, 2101, 80]
    );
    assert_eq!(total_cycles, scheduled.duration_cycles()?);

    // [docs:deadline]
    docs_snippets::region("deadline"); // docs:hide
    let timing = scheduled.timing()?;
    assert!(timing.exact());
    println!("exact: no point where timing can move");
    println!("reserved for answers, part of the schedule:");
    for answer in timing.reserved {
        let name = answer
            .function
            .strip_suffix("__1")
            .unwrap_or(&answer.function);
        println!("  {name}: {} cycles from submit to answer", answer.cycles);
    }
    let first_use = call.first_use_cycles.ok_or("correction needs the answer")?;
    let slack = first_use - due;
    println!("slack: {slack} cycles");
    // [/docs:deadline]
    assert_eq!(slack, 0);

    // [docs:latencies]
    docs_snippets::region("latencies"); // docs:hide
    let mut lengths = Vec::new();
    for feedback_ns in [100.0, 200.0, 400.0] {
        let target = qpu(&base, feedback_ns)?;
        for timeout_ns in [1000.0, 600.0, 400.0] {
            let program = round_on(&target, z2, &data, fixture.cz_ns, timeout_ns)?;
            let duration_ns = program.duration()?.as_nanoseconds();
            println!("feedback {feedback_ns} ns, timeout {timeout_ns} ns: {duration_ns} ns");
            lengths.push(program.duration_cycles()?);
        }
    }
    // [/docs:latencies]
    assert_eq!(
        lengths,
        [3725, 2925, 2525, 3925, 3125, 2725, 4325, 3525, 3125]
    );
    Ok(())
}
