// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::Cell, collections::BTreeMap, f64::consts::PI};

use cudaq_pulse::{
    Argument, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, ExitWhen, Expr, LoopExit, LoopMode, Param, Schedule, Scheduled, Target,
    compile,
    export::{ControllerProgram, ExportOptions},
    kernel,
    simulation::{ClassicalHandler, CpuProgramOptions, ReadoutAssignment, SimOptions, simulate},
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
    #[kernel]
    fn host_feed_forward() -> BuildResult<()> {
        let mut negate = ClassicalFunction::new("negate", 60.0);
        negate.args = vec![ClassicalType::Bits(1)];
        negate.results = vec![ClassicalType::Bits(1)];
        let q0 = qudit(0)?;
        let q1 = qudit(1)?;
        let mut d0 = drive_line(&q0)?;
        let mut d1 = drive_line(&q1)?;
        let mut r0 = readout_line(&q0)?;
        let mut r1 = readout_line(&q1)?;
        let half = square(40, PI / 40.0)?;
        let probe = square(20, 0.05)?;
        drive(&mut d0, half)?;
        sync(&mut d0, &mut r0)?;
        let first = readout(&mut r0, probe)?;
        let mut call = submit_classical(&negate, &[ClassicalArgument::Measurements(&[first])])?;
        drive(&mut d1, half)?;
        wait(&mut d1, 40)?;
        sync(&mut d1, &mut r1)?;
        readout(&mut r1, probe)?;
        let reply = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Bit(accepted)] = reply.answers.as_slice() else {
            unreachable!("one-bit callback")
        };
        let flip = square(40, PI / 20.0)?;
        sync(&mut d0, &mut r0)?;
        if *accepted {
            drive(&mut d0, flip)?;
        }
        sync(&mut d0, &mut r0)?;
        readout(&mut r0, probe)?;
        Ok(())
    }
    let kernel = host_feed_forward(&target).unwrap();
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

#[cudaq_pulse::kernel]
fn run_until_zero(echo: &ClassicalFunction, cycles: Expr) {
    let carrier = qudit(0)?;
    let mut acquisition = readout_line(&carrier)?;
    let probe = square(cycles, 0.05)?;
    repeat(0..3, LoopMode::Recorded, {
        let result = readout(&mut acquisition, probe)?;
        let mut pending = submit_classical(echo, &[ClassicalArgument::Measurements(&[result])])?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Bit(continue_rounds)] = reply.answers.as_slice() else {
            panic!("the echo callback returns one bit");
        };
        leave_if(*continue_rounds, ExitWhen::False, LoopExit::RunOut)?;
    })?;
}

#[test]
fn bounded_replies_in_recorded_loops_keep_padding_and_per_round_calls() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/emulation_runs.json")).unwrap();
    let target_doc = &fixture["decoder"]["target"];
    let target = Target::from_json(target_doc.to_string()).unwrap();
    let mut echo = ClassicalFunction::new("echo_loop_bit__1", 200.0);
    let controller = target_doc["control_system"]["links"]
        .as_array()
        .unwrap()
        .iter()
        .find(|link| link["name"] == "controller")
        .unwrap();
    echo.link = u32::try_from(controller["id"].as_u64().unwrap()).unwrap();
    echo.args = vec![ClassicalType::Bits(1)];
    echo.results = vec![ClassicalType::Bits(1)];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        readout_assignments: &[ReadoutAssignment {
            qudit: 0,
            probabilities: &[&[0.5, 0.5], &[0.5, 0.5]],
        }],
        handlers: &[ClassicalHandler {
            function: &echo.name,
            handle: &|request| Ok(request.to_vec()),
        }],
        ..Default::default()
    };
    for (cycles, arguments) in [
        (Expr::from(40), &[][..]),
        (
            Param::<i64>::new(0, "cycles").expr(),
            &[Argument::Integer(40)][..],
        ),
    ] {
        let kernel = run_until_zero(&target, &echo, cycles).unwrap();
        let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
        let original = compiled.lower(arguments).unwrap().serialize().unwrap();
        // The numeric case must simulate from the callback source on a cache hit.
        let program = compiled.lower(arguments).unwrap();
        assert_eq!(program.serialize().unwrap(), original);
        let result = simulate(&program, &options).unwrap();
        assert_eq!(program.serialize().unwrap(), original);
        let mut weights = BTreeMap::new();
        for branch in result.branches {
            let executed = branch.levels.iter().filter(|&&level| level >= 0);
            assert_eq!(branch.calls.len(), executed.clone().count());
            for (level, record) in executed.zip(&branch.calls) {
                assert_eq!(record.answer, [Value::U8(vec![*level as u8])]);
            }
            *weights.entry(branch.levels).or_insert(0.0) += branch.probability;
        }
        assert_eq!(weights.len(), 4);
        for (levels, probability) in [
            (vec![0, -1, -1], 0.5),
            (vec![1, 0, -1], 0.25),
            (vec![1, 1, 0], 0.125),
            (vec![1, 1, 1], 0.125),
        ] {
            assert!((weights[&levels] - probability).abs() < 1e-10);
        }
    }
}
