// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, CompileOptions, IdleAlign, IdleFill, IdleReplacement,
    IdleWindowStatus, Schedule, Scheduled, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions, Expression},
};

#[path = "../../../examples/rust/src/idle_patch.rs"]
mod idle_patch;
use idle_patch::{
    HOLD, ROUND, enqueue_function, extraction_fill, held_by_answer, held_by_neighbour, target,
};

fn assert_patch(program: &Scheduled, target: &Target, schedule: Schedule, round_starts: &[i64]) {
    assert_eq!(program.duration_cycles().unwrap(), 8496);
    let mut export = ExportOptions::new("ladder:18", target);
    export.schedule = schedule;
    let controller = ControllerProgram::from_bytes(&program.export_v2(&export).unwrap()).unwrap();

    let line_events = |kind| {
        let mut events: Vec<_> = controller
            .events
            .iter()
            .filter(|event| event.kind == kind)
            .map(|event| {
                (
                    event.start_cycles.unwrap(),
                    event.duration_cycles.unwrap(),
                    controller.lines[event.line.unwrap()].qudits[0],
                )
            })
            .collect();
        events.sort_unstable();
        events
    };
    let expected_readouts: Vec<_> = round_starts
        .iter()
        .flat_map(|&start| [start, start + 1424])
        .flat_map(|start| (9..17).map(move |qudit| (start, 400, qudit)))
        .collect();
    assert_eq!(line_events(EventKind::Readout), expected_readouts);
    let mut expected_drives: Vec<_> = round_starts
        .iter()
        .flat_map(|&start| [start + 400, start + 480, start + 1344])
        .flat_map(|start| (9..17).map(move |qudit| (start, 80, qudit)))
        .collect();
    expected_drives.push((ROUND, HOLD, 17));
    expected_drives.sort_unstable();
    assert_eq!(line_events(EventKind::Drive), expected_drives);

    let calls: Vec<_> = controller
        .events
        .iter()
        .filter(|event| event.kind == EventKind::Call)
        .collect();
    assert_eq!(calls.len(), round_starts.len());
    assert_eq!(controller.calls.len(), round_starts.len());
    for (round, &start) in round_starts.iter().enumerate() {
        let call = &controller.calls[round];
        let submit = &calls[round];
        let submission = start + ROUND;
        assert_eq!(call.function, "enqueue");
        assert_eq!(call.link_name.as_deref(), Some("decoder"));
        assert_eq!(call.submit_cycles, Some(submission));
        assert_eq!(call.due_cycles, Some(submission + 300));
        assert_eq!(call.taken_cycles, None);
        let payload: Vec<_> = submit
            .operands
            .iter()
            .map(|operand| {
                let Expression::Readout { readout } = operand else {
                    panic!("an extraction request must send only readouts");
                };
                let event = &controller.events[*readout];
                assert_eq!(event.kind, EventKind::Readout);
                assert_eq!(event.start_cycles, Some(submission - 400));
                controller.lines[event.line.unwrap()].qudits[0]
            })
            .collect();
        assert_eq!(payload, (9..17).collect::<Vec<_>>());
    }
}

#[test]
fn handwritten_patch_rounds_match_python_schedule_and_syndrome_payloads() {
    // Reference: tests/test_idle_anchored_fills.py, held_by_a_neighbour.
    let target = target().unwrap();
    let enqueue = enqueue_function();
    for schedule in [Schedule::Asap, Schedule::Alap] {
        for (inserted_rounds, round_starts) in
            [(0, vec![0, 6472]), (2, vec![0, ROUND, 2 * ROUND, 6472])]
        {
            let kernel = held_by_neighbour(&target, &enqueue, inserted_rounds).unwrap();
            let options = CompileOptions {
                schedule,
                ..CompileOptions::default()
            };
            let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
            assert_patch(&program, &target, schedule, &round_starts);
        }
    }
}

#[test]
fn surface17_anchor_window_lies_between_the_two_authored_rounds() {
    let target = target().unwrap();
    let enqueue = enqueue_function();
    let rule = IdleReplacement {
        threshold_cycles: ROUND,
        qudits: Some(&[0]),
        ..IdleReplacement::default()
    };
    for schedule in [Schedule::Asap, Schedule::Alap] {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        let base = held_by_neighbour(&target, &enqueue, 0).unwrap();
        let plain = compile(&base, &options).unwrap().lower(&[]).unwrap();
        let outcome = plain.replace_idle(&target, &rule).unwrap();
        let [window] = outcome.windows.as_slice() else {
            panic!("one anchor window is long enough: {:?}", outcome.windows);
        };
        assert_eq!(window.interval.qudit, 0);
        assert_eq!(window.interval.start_cycles, ROUND);
        assert_eq!(window.interval.end_cycles, ROUND + HOLD);
        assert_eq!(window.status, IdleWindowStatus::NoFill);
    }
}

#[test]
fn surface17_anchored_rounds_match_the_handwritten_schedule() {
    let target = target().unwrap();
    let enqueue = enqueue_function();
    let fill: &IdleFill<'_> =
        &|target, carrier, window| extraction_fill(target, &enqueue, carrier, window);
    let rule = IdleReplacement {
        threshold_cycles: ROUND,
        qudits: Some(&[0]),
        fill: Some(fill),
        align: IdleAlign::Start,
        ..IdleReplacement::default()
    };
    for schedule in [Schedule::Asap, Schedule::Alap] {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        let base = held_by_neighbour(&target, &enqueue, 0).unwrap();
        let plain = compile(&base, &options).unwrap().lower(&[]).unwrap();
        let filled = plain.replace_idle(&target, &rule).unwrap();
        let [window] = filled.windows.as_slice() else {
            panic!(
                "one anchor window is long enough for extraction: {:?}",
                filled.windows
            );
        };
        assert_eq!(window.interval.qudit, 0);
        assert_eq!(window.interval.start_cycles, ROUND);
        assert_eq!(window.interval.end_cycles, ROUND + HOLD);
        assert_eq!(window.status, IdleWindowStatus::Filled);
        assert_eq!(window.fill_start_cycles, Some(ROUND));
        assert_patch(
            &filled.schedule,
            &target,
            schedule,
            &[0, ROUND, 2 * ROUND, 6472],
        );
    }
}

#[test]
fn surface17_fill_keeps_the_decoder_answer_and_correction_at_the_authored_cycles() {
    let target = target().unwrap();
    let enqueue = enqueue_function();
    let mut decode = ClassicalFunction::new("decode", 5000.0);
    decode.args = vec![ClassicalType::Bits(8)];
    decode.results = vec![ClassicalType::Bits(1)];
    let fill: &IdleFill<'_> =
        &|target, carrier, window| extraction_fill(target, &enqueue, carrier, window);
    let rule = IdleReplacement {
        threshold_cycles: ROUND,
        qudits: Some(&[0]),
        fill: Some(fill),
        align: IdleAlign::Start,
        ..IdleReplacement::default()
    };
    for schedule in [Schedule::Asap, Schedule::Alap] {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        let lower = |rounds| {
            let kernel = held_by_answer(&target, &decode, &enqueue, rounds).unwrap();
            compile(&kernel, &options).unwrap().lower(&[]).unwrap()
        };
        let plain = lower(0);
        let handwritten = lower(5);
        let outcome = plain.replace_idle(&target, &rule).unwrap();
        let [window] = outcome.windows.as_slice() else {
            panic!("one window before the answer: {:?}", outcome.windows);
        };
        assert_eq!(window.status, IdleWindowStatus::Filled);
        assert_eq!(
            (window.interval.start_cycles, window.interval.end_cycles),
            (ROUND, 12124)
        );
        let export = |program: &Scheduled| {
            let mut export = ExportOptions::new("ladder:18", &target);
            export.schedule = schedule;
            ControllerProgram::from_bytes(&program.export_v2(&export).unwrap()).unwrap()
        };
        let written = export(&handwritten);
        let filled = export(&outcome.schedule);
        let base = export(&plain);
        assert_eq!(outcome.schedule.duration_cycles().unwrap(), 14228);
        assert_eq!(filled.calls, written.calls);
        assert_eq!(filled.calls.last(), base.calls.last());
        let decode = &filled.calls[0];
        let mut authored_decode = base.calls[0].clone();
        assert_eq!(authored_decode.exposed_cycles, Some(10300));
        // The inserted rounds use part of the decoder's existing wait.
        authored_decode.exposed_cycles = Some(1660);
        assert_eq!(decode, &authored_decode);
        assert_eq!(decode.function, "decode");
        assert_eq!(decode.submit_cycles, Some(ROUND));
        assert_eq!(decode.due_cycles, Some(12124));
        assert_eq!(decode.taken_cycles, Some(12124));
        assert_eq!(decode.first_use_cycles, Some(12124));
        let pulses = |program: &ControllerProgram| {
            let mut pulses = program
                .events
                .iter()
                .filter(|event| matches!(event.kind, EventKind::Drive | EventKind::Readout))
                .map(|event| {
                    (
                        event.kind == EventKind::Readout,
                        event.line,
                        event.start_cycles,
                        event.duration_cycles,
                    )
                })
                .collect::<Vec<_>>();
            pulses.sort_unstable();
            pulses
        };
        assert_eq!(pulses(&filled), pulses(&written));
    }
}
