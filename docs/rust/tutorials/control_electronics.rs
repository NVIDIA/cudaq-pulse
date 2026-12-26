// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction,
    ClassicalType, CompileError, CompileOptions, ControllerLimits, Expr, Kernel, Param, Scheduled,
    Target,
    backends::{Backend, FlatProgram},
    compile,
    export::ExportOptions,
};
use cudaq_pulse_examples::{
    ExampleResult,
    backend_examples::{
        one_qubit,
        sequencer::{Listing, SequencerBackend},
        validate_branch_timing, validate_sequencer_detailed,
    },
};
use serde_json::json;

// [docs:reset]
fn active_reset(target: &Target, flip_cycles: i64) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |builder| {
        let qubit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qubit)?;
        let mut readout = builder.readout_line(&qubit)?;
        let flip = builder.gaussian(flip_cycles, 0.5, 10.0)?;
        builder.drive(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let wave = builder.square(200, 0.05)?;
        let outcome = builder.readout(&mut readout, wave)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.if_(outcome, |builder, excited| {
            if excited {
                builder.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:reset]

fn read_program(scheduled: &Scheduled, target: &Target) -> ExampleResult<FlatProgram> {
    let bytes = scheduled.export_v1(&ExportOptions::new("one-qubit", target), None)?;
    Ok(FlatProgram::from_bytes(&bytes)?)
}

fn play_steps(program: &FlatProgram) -> impl Iterator<Item = (&str, i64, i64, i64)> {
    program.events.iter().filter_map(|event| {
        let kind = event.kind.as_str();
        matches!(kind, "drive" | "readout").then_some((
            kind,
            event.line?,
            event.start_cycles?,
            event.duration_cycles?,
        ))
    })
}

// [docs:wait_kernel]
fn pick_wait(outcome: bool) -> f64 {
    if outcome { 400.0 } else { 80.0 }
}

fn measure_then_wait(target: &Target) -> BuildResult<Kernel<'_>> {
    let mut service = ClassicalFunction::new("pick_wait__1", 100.0);
    service.args = vec![ClassicalType::Bits(1)];
    service.results = vec![ClassicalType::F64];
    Kernel::new("measure_then_wait", target, |builder| {
        let qubit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qubit)?;
        let mut readout = builder.readout_line(&qubit)?;
        let wave = builder.square(200, 0.05)?;
        let outcome = builder.readout(&mut readout, wave)?;
        let mut request =
            builder.submit_classical(&service, &[ClassicalArgument::Measurements(&[outcome])])?;
        let reply = builder.wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Number(wait_ns)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("pick_wait needs one number"));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.variable_wait(&mut drive, wait_ns.clone(), 80, Some(400))?;
        let flip = builder.gaussian(40, 0.5, 10.0)?;
        builder.drive(&mut drive, flip)
    })
}
// [/docs:wait_kernel]

fn main() -> ExampleResult {
    docs_snippets::region("sequencer_control_system");
    let backend = SequencerBackend::default();
    let control_system = backend.control_system();

    // [docs:system]
    docs_snippets::region("system"); // docs:hide
    let target = one_qubit(control_system.clone())?;
    let controllers = control_system["controllers"]
        .as_array()
        .ok_or("expected controllers")?;
    println!("{} controller", controllers.len());
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:system]

    docs_snippets::region("reset");

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let options = CompileOptions::default();
    let scheduled = compile(&active_reset(&target, 40)?, &options)?.lower(&[])?;
    let program = read_program(&scheduled, &target)?;
    println!("length: {} ns", scheduled.duration_cycles()?);
    println!("{:8} {:>4} {:>6} {:>6}", "kind", "line", "start", "end");
    for (kind, line, start, length) in play_steps(&program) {
        println!("{kind:8} {line:>4} {start:>6} {:>6}", start + length);
    }
    // [/docs:schedule]

    // [docs:off_grid]
    docs_snippets::region("off_grid"); // docs:hide
    let off_grid = active_reset(&target, 42)?;
    let result = compile(&off_grid, &options).and_then(|compiled| compiled.lower(&[]));
    match result {
        Err(error) => println!("{error}"),
        Ok(scheduled) => {
            let off_grid = read_program(&scheduled, &target)?;
            let Err(error) = backend.emit(&off_grid) else {
                return Err("the sequencer accepted a pulse off the grid".into());
            };
            println!("{error}");
        }
    }
    // [/docs:off_grid]

    // [docs:slower]
    docs_snippets::region("slower"); // docs:hide
    let slower = ControllerLimits {
        issue_cycles: 4,
        feedback_latency_cycles: 400,
        ..ControllerLimits::default()
    };
    let minimum_cycles = 64;
    for (kind, line, start, length) in play_steps(&program) {
        if length < minimum_cycles {
            println!(
                "- line {line}: the {kind} at {start} lasts {length} cycles; minimum {minimum_cycles}"
            );
        }
    }
    for violation in scheduled.check_limits(&slower)?.violations {
        println!("- {violation}");
    }
    // [/docs:slower]

    docs_snippets::region("sequencer_imports");
    docs_snippets::region("sequencer_records");
    docs_snippets::region("sequencer_reader");
    // [docs:read_reset]
    docs_snippets::region("read_reset"); // docs:hide
    let channels: BTreeMap<_, _> = program
        .lines
        .iter()
        .map(|line| (line.line, format!("{}{}", line.role, line.qudit)))
        .collect();
    println!("{channels:?}");
    for event in &program.events {
        if let Some(waveform) = &event.waveform {
            let condition = event
                .conditions
                .first()
                .map(|guard| (guard.readouts[0], guard.arm));
            println!(
                "{} {} {} {} {} {condition:?}",
                event.kind,
                event.line.ok_or("pulse needs a line")?,
                event.start_cycles.ok_or("pulse needs a start time")?,
                event.duration_cycles.ok_or("pulse needs a duration")?,
                waveform.shape,
            );
        }
    }
    // [/docs:read_reset]

    docs_snippets::region("sequencer_listing");
    docs_snippets::region("sequencer_lower");
    // [docs:lower_reset]
    docs_snippets::region("lower_reset"); // docs:hide
    let listing = backend.emit(&program)?;
    println!("{}", listing.text());
    // [/docs:lower_reset]

    // [docs:parameters]
    docs_snippets::region("parameters"); // docs:hide
    fn rabi(target: &Target, amplitude: impl Into<Expr>) -> BuildResult<Kernel<'_>> {
        Kernel::new("rabi", target, |builder| {
            let qubit = builder.qudit(0)?;
            let mut drive = builder.drive_line(&qubit)?;
            let mut readout = builder.readout_line(&qubit)?;
            let flip = builder.gaussian(40, amplitude, 10.0)?;
            builder.drive(&mut drive, flip)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let wave = builder.square(200, 0.05)?;
            builder.readout(&mut readout, wave)?;
            Ok(())
        })
    }

    let amplitude = Param::<f64>::new(0, "amplitude");
    let generic = compile(&rabi(&target, &amplitude)?, &options)?;
    for parameter in generic.parameters() {
        println!("{}", parameter.name);
    }
    // [/docs:parameters]

    // [docs:unbound]
    docs_snippets::region("unbound"); // docs:hide
    let Err(error @ CompileError::ArgumentCount { .. }) = generic.lower(&[]) else {
        return Err("the compiled kernel needs an amplitude".into());
    };
    println!("{error}");
    // [/docs:unbound]

    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    let export = ExportOptions::new("one-qubit", &target);
    let mut sweep = Vec::new();
    for amplitude in [0.1, 0.2, 0.3, 0.4, 0.5] {
        let point = generic.lower(&[Argument::Float(amplitude)])?;
        let data = point.export_v1(&export, None)?;
        let fresh = compile(&rabi(&target, amplitude)?, &options)?.lower(&[])?;
        assert_eq!(data, fresh.export_v1(&export, None)?);
        sweep.push(backend.emit(&FlatProgram::from_bytes(&data)?)?);
    }
    for point in &sweep[1..] {
        assert_eq!(point.read_back(), sweep[0].read_back());
        assert_eq!(point.waveforms.len(), sweep[0].waveforms.len());
        for (actual, expected) in point.waveforms.iter().zip(&sweep[0].waveforms) {
            assert_eq!(actual.re.len(), expected.re.len());
            assert!(
                actual
                    .re
                    .iter()
                    .zip(&expected.re)
                    .all(|(a, b)| (a - b).abs() < 1e-12)
            );
        }
    }
    for (first, second) in sweep[0].text().lines().zip(sweep[1].text().lines()) {
        if first != second {
            println!("{}", first.trim());
            println!("{}", second.trim());
        }
    }
    // [/docs:sweep]

    docs_snippets::region("wait_kernel");
    assert_eq!([pick_wait(false), pick_wait(true)], [80.0, 400.0]);

    // [docs:wait_segments]
    docs_snippets::region("wait_segments"); // docs:hide
    let mut control_with_link = control_system;
    control_with_link["links"] = json!({"controller": {"fixed_ns": 4, "feedback_ns": 8}});
    let target_with_link = one_qubit(control_with_link)?;
    let waiting = compile(&measure_then_wait(&target_with_link)?, &options)?.lower(&[])?;
    for segment in waiting.segments()? {
        println!(
            "{} {} starts at {} and up to {} later",
            segment.index,
            segment.opened_by,
            segment.start_cycles,
            segment
                .max_shift_cycles
                .ok_or("the wait needs an upper bound")?,
        );
    }
    // [/docs:wait_segments]

    // [docs:wait_listing]
    docs_snippets::region("wait_listing"); // docs:hide
    let wait_program = read_program(&waiting, &target_with_link)?;
    let wait_listing = backend.emit(&wait_program)?;
    println!("{}", wait_listing.text());
    // [/docs:wait_listing]

    docs_snippets::region("sequencer_readback");
    // [docs:readback]
    docs_snippets::region("readback"); // docs:hide
    for event in listing.read_back() {
        println!(
            "{} {} {} {}",
            event.kind, event.line, event.start_cycles, event.duration_cycles
        );
    }
    // [/docs:readback]

    docs_snippets::region("sequencer_dry_run");
    docs_snippets::region("sequencer_backend");
    // [docs:run]
    docs_snippets::region("run"); // docs:hide
    let backend = backend.with_outcomes(vec![1, 0]);
    let artifact = backend.emit(&program)?;
    println!("{:?}", backend.run(&artifact, 2)?);
    // [/docs:run]

    // [docs:validate]
    docs_snippets::region("validate"); // docs:hide
    println!("{}", validate_sequencer_detailed(&backend, &artifact)?);
    // [/docs:validate]

    // [docs:broken]
    docs_snippets::region("broken"); // docs:hide
    let failed = validate_branch_timing(&backend, Listing::shorten_idles)?;
    println!("ok: {}", failed.is_none());
    if let Some(failure) = failed {
        println!("{failure}");
    }
    // [/docs:broken]
    Ok(())
}
