// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalFunction, Comparison, CompileOptions,
    LoadOptions, LoadValue, NumericType, Param, Target,
    classical::{
        emulation::{EmulationOptions, Transport, emulate},
        random_index,
    },
    compile,
    export::{ControllerProgram, ExportOptions},
    kernel, load, load_with_classical,
    simulation::{BranchCoverage, CpuProgramOptions, SimOptions, simulate},
    wire::Value,
};

#[kernel]
fn choose(source: &ClassicalFunction) -> BuildResult<()> {
    let carrier = qudit(0)?;
    let mut line = readout_line(&carrier)?;
    let mut call = submit_classical(source, &[])?;
    let reply = wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Number(value)] = reply.answers.as_slice() else {
        return Err(BuildError::InvalidInput("expected an index"));
    };
    if compare_classical(Comparison::Equal, value.clone(), 1_i64, NumericType::I64)? {
        readout(&mut line, square(40, 0.05)?)?;
    }
    Ok(())
}

#[kernel]
fn send_and_wait(source: &ClassicalFunction) -> BuildResult<()> {
    let mut line = drive_line(&qudit(0)?)?;
    submit_classical(source, &[])?;
    let mut submitted = submit_classical(source, &[])?;
    let reply = wait_classical(&mut submitted, Some(80.0))?;
    let Some(in_time) = reply.in_time else {
        return Err(BuildError::InvalidInput("expected a timeout flag"));
    };
    if in_time {
        wait(&mut line, 40)?;
    }
    Ok(())
}

fn target() -> Target {
    Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap()
}

fn answer(values: &[Value]) -> i64 {
    let [Value::I64(index)] = values else {
        panic!("expected one i64 wire field, got {values:?}");
    };
    index[0]
}

#[test]
fn controller_random_index_manifest_and_cpu_paths_match_python()
-> Result<(), Box<dyn std::error::Error>> {
    assert!(random_index(1).is_err());
    let target = target();
    let source = random_index(4)?;
    let kernel = choose(&target, &source)?;
    // Python's PackedIRBuilder.classical_function encodes this wire declaration.
    let python_declaration = [
        3_620,
        0,
        2_231_547_981,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        12,
        0,
        3,
        7_592_907_821_963_698_546,
        14_696_525_408_330_862,
    ];
    assert!(
        kernel
            .packed_words()
            .windows(python_declaration.len())
            .any(|words| words == python_declaration)
    );
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let options = ExportOptions::new("transmon_surface17", &target);
    for bytes in [
        program.export_v1(&options, None)?,
        program.export_v2(&options)?,
        program.export_emulator(&options, None)?,
    ] {
        let document: serde_json::Value = serde_json::from_slice(&bytes)?;
        let entry = &document["manifest"]["functions"][0];
        assert_eq!(entry["name"], "random_index");
        assert_eq!(entry["random"], 4);
        assert_eq!(entry["dispatch_key"], 2_231_547_981_u32);
        assert_eq!(entry["argument_types"], serde_json::json!([]));
        assert_eq!(entry["result_types"], serde_json::json!(["i64"]));
        assert_eq!(entry["request_bytes"], 24);
        assert_eq!(entry["answer_bytes"], 32);
    }

    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        seed: Some(29),
        ..Default::default()
    };
    let exact = simulate(&program, &options)?;
    let mut weights = [0.0; 4];
    for branch in &exact.branches {
        let [call] = branch.calls.as_slice() else {
            panic!("expected one random source call on the branch");
        };
        assert_eq!(call.function, "random_index");
        assert!(call.in_time && call.arguments.is_empty());
        let value = answer(&call.answer) as usize;
        weights[value] += branch.probability;
        assert_eq!(branch.levels.len(), 1);
        assert_eq!(branch.levels[0] >= 0, value == 1);
    }
    assert!(
        weights
            .into_iter()
            .all(|weight| (weight - 0.25).abs() < 1e-12)
    );
    for branches in [BranchCoverage::All, BranchCoverage::Sampled] {
        let options = SimOptions {
            branches,
            shots_count: Some(256),
            ..options
        };
        let sampled = simulate(&program, &options)?;
        let again = simulate(&program, &options)?;
        assert_eq!(sampled, again);
        let records = sampled.records.unwrap();
        assert_eq!(records.len(), 256);
        let measured = records.iter().filter(|row| row[0] >= 0).count();
        assert!((32..96).contains(&measured), "{measured}");
        if branches == BranchCoverage::All {
            assert_eq!(sampled.branches, exact.branches);
        }
    }
    Ok(())
}

#[test]
fn controller_random_index_emulates_send_only_and_timed_calls_locally()
-> Result<(), Box<dyn std::error::Error>> {
    let target = target();
    let mut source = random_index(4)?;
    source.name = "gate_index".into();
    source.nominal_ns = 20.0;
    source.maximum_ns = 20.0;
    let program = compile(
        &send_and_wait(&target, &source)?,
        &CompileOptions::default(),
    )?
    .lower(&[])?;
    let options = EmulationOptions {
        shots_count: 256,
        seed: Some(29),
        transport: Transport {
            fixed_ns: 1_000.0,
            ..Transport::default()
        },
        ..Default::default()
    };
    let run = emulate(&program, &options)?;
    let again = emulate(&program, &options)?;
    assert_eq!(run.calls, again.calls);
    let mut counts = [0; 4];
    for shot in &run.calls {
        assert_eq!(shot.len(), 2);
        assert_eq!(shot.iter().filter(|call| call.waited).count(), 1);
        for call in shot {
            assert_eq!(call.function, "gate_index");
            assert_eq!(call.latency_ns, 20.0);
            assert!(call.in_time && call.inputs.is_empty());
            counts[answer(&call.answer) as usize] += 1;
        }
    }
    assert!(counts.iter().all(|&count| count > 96), "{counts:?}");
    Ok(())
}

#[test]
fn a_loaded_random_source_keeps_its_range_after_rebind() -> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn loaded_choice(source: &ClassicalFunction) -> BuildResult<()> {
        let carrier = runtime_qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let width = Param::<i64>::new(0, "width");
        let amplitude = Param::<f64>::new(1, "amplitude");
        let mut call = submit_classical(source, &[])?;
        let result = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(value)] = result.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected an index"));
        };
        if compare_classical(Comparison::Equal, value.clone(), 1_i64, NumericType::I64)? {
            drive(&mut line, square(width.expr(), amplitude.expr())?)?;
        }
        Ok(())
    }

    let target = target();
    let source = random_index(4)?;
    let kernel = loaded_choice(&target, &source)?;
    let bytes = compile(&kernel, &CompileOptions::default())?.mlir()?;
    let options = LoadOptions {
        schedule: Some("alap"),
        values: &[
            ("width", LoadValue::Integer(16)),
            ("amplitude", LoadValue::Float(0.1)),
        ],
        link_ids: &[(0, 0)],
        ..LoadOptions::new("main", target.clock_ghz(), 1)
    };
    let export = ExportOptions::new("transmon_surface17", &target);
    let unadorned = load(bytes.as_bytes(), &target, &[0], &options)?;
    let read_manifest =
        |program: &cudaq_pulse::Scheduled| -> Result<_, Box<dyn std::error::Error>> {
            Ok(ControllerProgram::from_bytes(&program.export_v2(&export)?)?.manifest)
        };
    assert_eq!(read_manifest(&unadorned)?.functions[0].random, None);

    let mut source = source;
    source.maximum_ns = 20.0;
    source.nominal_ns = 20.0;
    let program = load_with_classical(
        bytes.as_bytes(),
        &target,
        &[0],
        &options,
        std::slice::from_ref(&source),
    )?;
    let rebound = program.rebind(&[("amplitude", LoadValue::Float(0.3))])?;
    let longer = rebound.rebind(&[("width", LoadValue::Integer(24))])?;
    assert_eq!(program.duration_cycles()?, rebound.duration_cycles()?);
    assert_eq!(longer.duration_cycles()? - program.duration_cycles()?, 8);
    for program in &[program, rebound, longer] {
        let manifest = read_manifest(program)?;
        let entry = &manifest.functions[0];
        assert_eq!(entry.random, Some(4));
        assert_eq!(entry.latency_ns.unwrap().nominal, 20.0);
        let result = emulate(
            program,
            &EmulationOptions {
                shots_count: 1,
                seed: Some(29),
                ..Default::default()
            },
        )?;
        assert!((0..4).contains(&answer(&result.calls[0][0].answer)));
        assert_eq!(result.calls[0][0].latency_ns, 20.0);
    }

    let unknown = ClassicalFunction::new("missing_random_source", 0.0);
    let wrong_results = ClassicalFunction::new("random_index", 0.0);
    for (function, diagnostic) in [
        (unknown, "no classical function with this name"),
        (wrong_results, "different wire signature"),
    ] {
        let error = load_with_classical(bytes.as_bytes(), &target, &[0], &options, &[function])
            .unwrap_err();
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    Ok(())
}

#[test]
fn a_classical_override_loads_without_selecting_a_controller()
-> Result<(), Box<dyn std::error::Error>> {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/line_delays.json"))?;
    let target = Target::from_json(cases["mixed"]["target"].to_string())?;
    let mlir = include_str!("../../../tests/parity/fixtures/load_width.mlir").replacen(
        "  func.func @shot",
        r#"  classical.callable @random_index {args = [], device = 0 : i64,
    dispatch_key = 2231547981 : i64, latency_max_ns = 0.0 : f64,
    latency_min_ns = 0.0 : f64, latency_nominal_ns = 0.0 : f64,
    mode = "bounded", results = ["i64"], submit = "eager"}
  func.func @shot"#,
        1,
    );
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &[("width", LoadValue::Integer(16))],
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let plain = load(mlir.as_bytes(), &target, &[0, 1], &options)?;
    let program = load_with_classical(
        mlir.as_bytes(),
        &target,
        &[0, 1],
        &options,
        &[random_index(4)?],
    )?;
    assert_eq!(plain.events(10)?, program.events(10)?);
    let error = program
        .export_emulator(&ExportOptions::new("transmon_surface17", &target), None)
        .unwrap_err();
    assert!(error.to_string().contains("pass controller="), "{error}");
    Ok(())
}
