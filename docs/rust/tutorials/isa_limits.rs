// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction,
    ClassicalType, CompileError, CompileOptions, Error, ErrorKind, EventKind, Kernel, LoopMode,
    Param, Scheduled, Target, compile,
    export::{ControllerProgram, EventKind as ExportEventKind, ExportOptions, Scalar, shape_key},
    kernel,
};
use cudaq_pulse_examples::toy_isa;
use serde_json::Value;

type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

// [docs:show]
fn show(message: &str) {
    let mut line = String::new();
    for word in message.split_whitespace() {
        if !line.is_empty() && line.len() + 1 + word.len() > 64 {
            println!("{line}");
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        println!("{line}");
    }
}
// [/docs:show]

// [docs:flip_other]
#[kernel]
fn flip_other(other: i64) {
    let measured = qudit(0)?;
    let other = qudit(other)?;
    let mut acquisition = readout_line(&measured)?;
    let mut control = drive_line(&other)?;
    let probe = square(200, 0.05)?;
    let flip = gaussian(40, 0.5, 10)?;
    let outcome = readout(&mut acquisition, probe)?;
    sync(&mut acquisition, &mut control)?;
    if outcome {
        drive(&mut control, flip)?;
    }
}
// [/docs:flip_other]

// [docs:joint]
#[kernel]
fn joint() {
    let a = qudit(0)?;
    let b = qudit(2)?;
    let mut first = drive_line(&a)?;
    let mut second = drive_line(&b)?;
    let x90 = gaussian(40, 0.25, 10)?;
    let flat = square(40, 0.1)?;
    drive(&mut first, x90)?;
    sync(&mut first, &mut second)?;
    drive(&mut first, flat)?;
    drive(&mut second, flat)?;
}
// [/docs:joint]

// [docs:train]
#[kernel]
fn train() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let x90 = gaussian(40, 0.25, 10)?;
    repeat(0..1000, LoopMode::Recorded, {
        drive(&mut control, x90)?;
        wait(&mut control, 8)?;
    })?;
}
// [/docs:train]

// [docs:deadline_round]
#[kernel]
fn deadline_round(decoder: &ClassicalFunction, data: i64) -> BuildResult<()> {
    let measured = qudit(0)?;
    let ancilla = qudit(1)?;
    let data = qudit(data)?;
    let mut first = readout_line(&measured)?;
    let mut second = readout_line(&ancilla)?;
    let probe = square(200, 0.05)?;
    let flip = gaussian(40, 0.5, 10)?;
    let syndrome = [readout(&mut first, probe)?, readout(&mut second, probe)?];
    let mut request = submit_classical(decoder, &[ClassicalArgument::Measurements(&syndrome)])?;
    let reply = wait_classical(&mut request, Some(60.0))?;
    let (Some(in_time), [ClassicalAnswer::Bit(fix)]) = (reply.in_time, reply.answers.as_slice())
    else {
        return Err(BuildError::InvalidInput(
            "expected a correction bit and a timeout flag",
        ));
    };
    let mut correction = drive_line(&data)?;
    let mut fallback = drive_line(&ancilla)?;
    if *fix {
        drive(&mut correction, flip)?;
    }
    if in_time {
        // A timely reply needs no timeout pulse.
    } else {
        drive(&mut fallback, flip)?;
    }
    Ok(())
}
// [/docs:deadline_round]

// [docs:widths]
#[kernel]
fn widths() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    for step in 0..30 {
        let sigma = 4.0 + 0.5 * f64::from(step);
        drive(&mut control, gaussian(40, 0.25, sigma)?)?;
    }
}
// [/docs:widths]

// [docs:hops]
#[kernel]
fn hops() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let x90 = gaussian(40, 0.25, 10)?;
    repeat(0..3, LoopMode::Expanded, {
        drive(&mut control, x90)?;
        shift_frequency(control.tone(), 1.0e6)?;
    })?;
}
// [/docs:hops]

fn lower(kernel: &Kernel<'_>) -> Result<Scheduled, CompileError> {
    compile(kernel, &CompileOptions::default())?.lower(&[])
}

fn controller(program: &Scheduled, target: &Target) -> ExampleResult<ControllerProgram> {
    let bytes = program.export_v2(&ExportOptions::new("toy-qpu", target))?;
    Ok(ControllerProgram::from_bytes(&bytes)?)
}

#[derive(Debug, PartialEq, Eq)]
struct TimedEvent {
    kind: String,
    qudit: Option<i64>,
    start: i64,
    duration: i64,
}

fn events(program: &Scheduled) -> Result<Vec<TimedEvent>, Error> {
    Ok(program
        .events(10_000)?
        .root_events()
        .iter()
        .filter_map(|event| {
            let EventKind::Timed {
                kind,
                qudit,
                duration_cycles: Some(duration),
                ..
            } = &event.kind
            else {
                return None;
            };
            Some(TimedEvent {
                kind: kind.clone(),
                qudit: qudit.filter(|carrier| *carrier >= 0),
                start: event.start_cycles?,
                duration: *duration,
            })
        })
        .collect())
}

fn check_timing(events: &[TimedEvent], expected: &[(&str, Option<i64>, i64)]) {
    let starts: Vec<_> = events
        .iter()
        .map(|event| (event.kind.as_str(), event.qudit, event.start))
        .collect();
    assert_eq!(starts, expected);
}

fn main() -> ExampleResult {
    // [docs:setup]
    docs_snippets::region("setup"); // docs:hide
    let targets: Value = serde_json::from_str(include_str!("../targets/isa_limits.json"))?;
    let qpu = Target::from_json(targets["clocked"].to_string())?;
    let first = &targets["clocked"]["control_system"]["controllers"][0]["limits"];
    println!("model:            {}", first["model"].as_str().unwrap());
    println!(
        "feedback latency: {} cycles",
        first["feedback_latency_cycles"]
    );
    // [/docs:setup]
    let single = Target::from_json(targets["single"].to_string())?;
    docs_snippets::region("show"); // docs:hide
    docs_snippets::region("flip_other"); // docs:hide

    // [docs:feedback_acquire]
    docs_snippets::region("feedback_acquire"); // docs:hide
    let split = lower(&flip_other(&qpu, 2)?)?;
    let options = ExportOptions::new("toy-qpu", &qpu);
    let acquire = split.export_v1(&options, Some(0))?;
    println!("{}", toy_isa::lower(&acquire)?);
    // [/docs:feedback_acquire]

    // [docs:feedback_branch]
    docs_snippets::region("feedback_branch"); // docs:hide
    let branch = split.export_v1(&options, Some(1))?;
    println!("{}", toy_isa::lower(&branch)?);
    // [/docs:feedback_branch]

    let timing = events(&split)?;
    let readout = timing.iter().find(|event| event.kind == "readout").unwrap();
    assert_eq!(readout.qudit, Some(0));
    assert_eq!(readout.start + readout.duration, 200);
    let flip = timing.iter().find(|event| event.kind == "drive").unwrap();
    assert_eq!(flip.qudit, Some(2));
    assert_eq!(flip.start, 320);

    // [docs:local_only]
    docs_snippets::region("local_only"); // docs:hide
    let local = Target::from_json(targets["local_only"].to_string())?;
    let kernel = flip_other(&local, 2)?;
    // [/docs:local_only]

    // [docs:forwarding_refused]
    docs_snippets::region("forwarding_refused"); // docs:hide
    let error = lower(&kernel).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    let CompileError::Native {
        error: Error::Native(native),
        ..
    } = error
    else {
        return Err(error.into());
    };
    show(native.message.as_deref().unwrap());
    // [/docs:forwarding_refused]
    let local_feedback = lower(&flip_other(&local, 1)?)?;
    let timing = events(&local_feedback)?;
    let flip = timing.iter().find(|event| event.kind == "drive").unwrap();
    assert_eq!((flip.qudit, flip.start), (Some(1), 280));

    docs_snippets::region("joint"); // docs:hide
    // [docs:unclocked]
    docs_snippets::region("unclocked"); // docs:hide
    let unclocked = Target::from_json(targets["unclocked"].to_string())?;
    let error = lower(&joint(&unclocked)?).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    let CompileError::Native {
        error: Error::Native(native),
        ..
    } = error
    else {
        return Err(error.into());
    };
    show(native.message.as_deref().unwrap());
    // [/docs:unclocked]

    // [docs:aligned]
    docs_snippets::region("aligned"); // docs:hide
    let together = lower(&joint(&qpu)?)?;
    for number in 0..2 {
        let part = together.export_v1(&ExportOptions::new("toy-qpu", &qpu), Some(number))?;
        let part: Value = serde_json::from_slice(&part)?;
        println!("controller {number}:");
        for event in part["events"].as_array().unwrap() {
            let index = event["index"].as_i64().unwrap();
            let kind = event["kind"].as_str().unwrap();
            let start = event["start_cycles"].as_i64().unwrap();
            println!("  {index}  {kind:<5} at {start}");
        }
    }
    // [/docs:aligned]

    docs_snippets::region("train"); // docs:hide
    // [docs:train_refused]
    docs_snippets::region("train_refused"); // docs:hide
    let error = lower(&train(&qpu)?).unwrap_err();
    show(&error.to_string());
    // [/docs:train_refused]
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.to_string(),
        concat!(
            "controllers[0] (toy.sequencer): 1000 drives and readouts; ",
            "the controller plays at most 256. It does not support 'loop', ",
            "so rolled loops are unrolled for it: the loop of 1000 iterations ",
            "from cycle 0 plays 999 more"
        )
    );

    // [docs:train_kept]
    docs_snippets::region("train_kept"); // docs:hide
    let looping = Target::from_json(targets["looping"].to_string())?;
    let rolled = lower(&train(&looping)?)?;
    let flat = rolled.export_v1(&ExportOptions::new("toy-qpu", &looping), None)?;
    let flat: Value = serde_json::from_slice(&flat)?;
    println!("{} events", flat["events"].as_array().unwrap().len());
    // [/docs:train_kept]

    // [docs:train_structured]
    docs_snippets::region("train_structured"); // docs:hide
    let structured = controller(&rolled, &looping)?;
    let [loop_event] = structured.events.as_slice() else {
        return Err("expected one stored loop".into());
    };
    assert_eq!(loop_event.kind, ExportEventKind::Loop);
    println!("loop {} trips", loop_event.trips.unwrap());
    println!("{} cycles each", loop_event.period_cycles.unwrap());
    for event in &loop_event.body {
        let kind = match event.kind {
            ExportEventKind::Drive => "play",
            ExportEventKind::Wait => "wait",
            _ => return Err("unexpected event in the pulse train".into()),
        };
        println!("  {kind}");
    }
    // [/docs:train_structured]
    assert_eq!(loop_event.body.len(), 2);

    // [docs:decoder]
    docs_snippets::region("decoder"); // docs:hide
    fn parity([first, second]: [bool; 2]) -> [bool; 1] {
        [first ^ second]
    }

    let mut decode = ClassicalFunction::new("parity", 100.0);
    decode.args = vec![ClassicalType::Bits(2)];
    decode.results = vec![ClassicalType::Bits(1)];
    decode.link = 0; // The toy target's decoder link.
    // [/docs:decoder]
    assert_eq!(parity([false, true]), [true]);
    assert_eq!(parity([true, true]), [false]);

    docs_snippets::region("deadline_round"); // docs:hide
    // [docs:deadline_listing]
    docs_snippets::region("deadline_listing"); // docs:hide
    let qec = lower(&deadline_round(&single, &decode, 0)?)?;
    let part = qec.export_v1(&ExportOptions::new("toy-qpu", &single), None)?;
    for line in toy_isa::lower(&part)?.code {
        println!("{line}");
    }
    // [/docs:deadline_listing]
    check_timing(
        &events(&qec)?,
        &[
            ("readout", Some(0), 0),
            ("readout", Some(1), 0),
            ("submit", None, 280),
            ("answer", None, 352),
            ("drive", Some(0), 352),
            ("drive", Some(1), 352),
        ],
    );

    // [docs:answer_results]
    docs_snippets::region("answer_results"); // docs:hide
    let program: Value = serde_json::from_slice(&part)?;
    let instructions = program["events"].as_array().unwrap();
    for event in instructions {
        if let Some(conditions) = event["conditions"].as_array() {
            for condition in conditions {
                println!(
                    "line {}: answer {}, result {}",
                    event["line"], condition["answers"][0], condition["result"]
                );
            }
        }
    }
    // [/docs:answer_results]
    let feedline: Vec<_> = instructions
        .iter()
        .filter(|event| event["kind"] == "readout")
        .map(|event| (event["line"].as_i64(), event["tone_slot"].as_i64()))
        .collect();
    assert_eq!(feedline, [(Some(0), Some(0)), (Some(1), Some(1))]);

    // [docs:across]
    docs_snippets::region("across"); // docs:hide
    let correction = deadline_round(&qpu, &decode, 2)?;
    // [/docs:across]
    // [docs:across_listing]
    docs_snippets::region("across_listing"); // docs:hide
    let across = lower(&correction)?;
    for number in 0..2 {
        let part = across.export_v1(&options, Some(number))?;
        println!("; controller {number}");
        for line in toy_isa::lower(&part)?.code {
            println!("{line}");
        }
    }
    // [/docs:across_listing]
    check_timing(
        &events(&across)?,
        &[
            ("readout", Some(0), 0),
            ("readout", Some(1), 0),
            ("submit", None, 280),
            ("answer", None, 352),
            ("drive", Some(2), 352),
            ("drive", Some(1), 352),
        ],
    );

    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    #[kernel]
    fn rabi() {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        drive(&mut control, gaussian(40, &amplitude, 10)?)?;
    }
    let rabi = rabi(&single)?;
    let sweep = compile(&rabi, &CompileOptions::default())?;
    let mut shapes = Vec::new();
    for amplitude in [0.2, 0.4] {
        let program = sweep.lower(&[Argument::Float(amplitude)])?;
        let export = controller(&program, &single)?;
        let wave = export.events[0].waveform.unwrap();
        shapes.push(shape_key(export.waveforms.get(wave)).unwrap());
        assert_eq!(
            export.waveforms[wave].params.as_ref().unwrap()["amplitude"],
            Some(cudaq_pulse::export::Expression::Scalar(Scalar::Float(
                amplitude
            )))
        );
        println!("shape {wave}, amplitude {amplitude}");
    }
    assert_eq!(shapes[0], shapes[1]);
    // [/docs:sweep]

    docs_snippets::region("widths"); // docs:hide
    docs_snippets::region("hops"); // docs:hide
    // [docs:memory_checks]
    docs_snippets::region("memory_checks"); // docs:hide
    for kernel in [widths(&qpu)?, hops(&qpu)?] {
        let error = lower(&kernel).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ControllerLimit);
        let CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        } = error
        else {
            return Err(error.into());
        };
        for violation in &violations {
            show(violation);
        }
    }
    // [/docs:memory_checks]
    Ok(())
}
