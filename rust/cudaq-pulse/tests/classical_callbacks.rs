// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::Cell, f64::consts::PI};

use cudaq_pulse::{
    ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Error,
    Kernel, Schedule, Scheduled, Target, compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{ClassicalHandler, CpuProgramOptions, SimOptions, simulate},
    wire::Value,
};

fn program() -> (Scheduled, Target) {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/t_state_injection.json"
    ))
    .unwrap();
    let mut target: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    target["control_system"] = reference["control_system"].clone();
    let target = Target::from_json(target.to_string()).unwrap();
    let kernel = Kernel::new("host_feed_forward", &target, |builder| {
        let mut negate = ClassicalFunction::new("negate", 60.0);
        negate.args = vec![ClassicalType::Bits(1)];
        negate.results = vec![ClassicalType::Bits(1)];
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let mut d0 = builder.drive_line(&q0)?;
        let mut d1 = builder.drive_line(&q1)?;
        let mut r0 = builder.readout_line(&q0)?;
        let mut r1 = builder.readout_line(&q1)?;
        let half = builder.square(40, PI / 40.0)?;
        let probe = builder.square(20, 0.05)?;
        builder.drive(&mut d0, half)?;
        builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
        let first = builder.readout(&mut r0, probe)?;
        let mut call =
            builder.submit_classical(&negate, &[ClassicalArgument::Measurements(&[first])])?;
        builder.drive(&mut d1, half)?;
        builder.wait(&mut d1, 40)?;
        builder.sync(&mut [(&mut d1).into(), (&mut r1).into()])?;
        builder.readout(&mut r1, probe)?;
        let reply = builder.wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Bit(accepted)] = reply.answers.as_slice() else {
            unreachable!("one-bit callback")
        };
        let flip = builder.square(40, PI / 20.0)?;
        builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
        builder.if_(*accepted, |builder, positive| {
            if positive {
                builder.drive(&mut d0, flip)?;
            }
            Ok(())
        })?;
        builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
        builder.readout(&mut r0, probe)?;
        Ok(())
    })
    .unwrap();
    let compiled = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap();
    (compiled.lower(&[]).unwrap(), target)
}

#[test]
fn bounded_callbacks_run_once_per_path_at_submit_and_record_typed_answers() {
    let (scheduled, target) = program();
    let bytes = scheduled
        .export_v2(&ExportOptions::new("host_feed_forward", &target))
        .unwrap();
    let exported = ControllerProgram::from_bytes(&bytes).unwrap();
    let [call] = exported.calls.as_slice() else {
        panic!("expected one call site")
    };
    let second = exported
        .events
        .iter()
        .find(|event| {
            event.kind == cudaq_pulse::export::EventKind::Readout
                && event
                    .line
                    .is_some_and(|line| exported.lines[line].qudits.contains(&1))
        })
        .expect("independent readout");
    let second_end = second.start_cycles.unwrap() + second.duration_cycles.unwrap();
    assert!(call.submit_cycles.unwrap() < second_end);
    assert!(second_end < call.due_cycles.unwrap());

    let invoked = Cell::new(0);
    let negate = |request: &[Value]| {
        invoked.set(invoked.get() + 1);
        let [Value::U8(bits)] = request else {
            panic!("unexpected request {request:?}")
        };
        assert_eq!(bits.len(), 1);
        Ok(vec![Value::U8(vec![1 - bits[0]])])
    };
    let handlers = [ClassicalHandler {
        function: "negate",
        handle: &negate,
    }];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 1],
            level_counts: &[2, 2],
            ..Default::default()
        },
        dt_ns: Some(0.025),
        handlers: &handlers,
        ..Default::default()
    };
    let result = simulate(&scheduled, &options).unwrap();
    // The independent readout divides each path after its call ran.
    assert_eq!(invoked.get(), 2);
    assert_eq!(result.branches.len(), 4);
    assert!((result.level_population(0, 1).unwrap() - 1.0).abs() < 1e-10);
    for branch in &result.branches {
        assert!((branch.probability - 0.25).abs() < 1e-10);
        let [record] = branch.calls.as_slice() else {
            panic!("expected one executed call")
        };
        let level = branch.levels[0] as u8;
        assert_eq!(record.arguments, vec![Value::U8(vec![level])]);
        assert_eq!(
            branch.answers("negate").last(),
            Some([Value::U8(vec![1 - level])].as_slice()),
        );
    }
    let accepted = result
        .postselect(|branch| branch.answers("negate").last() == Some(&[Value::U8(vec![1])]))
        .unwrap();
    assert!((accepted.acceptance - 0.5).abs() < 1e-10);

    let wrong_reply = |_: &[Value]| Ok(vec![Value::I64(vec![1])]);
    let wrong_handler = [ClassicalHandler {
        function: "negate",
        handle: &wrong_reply,
    }];
    assert!(matches!(
        simulate(
            &scheduled,
            &SimOptions {
                handlers: &wrong_handler,
                ..options
            },
        ),
        Err(Error::InvalidSimulationInput(_)),
    ));
}
