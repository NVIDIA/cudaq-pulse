// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, Target,
    classical::emulation::{EmulationOptions, ServiceTime, emulate},
    compile,
    export::ExportOptions,
    kernel,
    simulation::{ClassicalHandler, CpuProgramOptions, SimOptions, simulate},
    wire::Value,
};
use serde::Deserialize;
use serde_json::{Value as Json, json};

#[derive(Deserialize)]
struct Fixture {
    target: Json,
    versions: Vec<Json>,
    calls: Vec<RecordedCall>,
    argument_error: ArgumentError,
    answer_errors: AnswerErrors,
}

#[derive(Deserialize)]
struct RecordedCall {
    name: String,
    inputs: Vec<Json>,
    answer: Json,
}

#[derive(Deserialize)]
struct ArgumentError {
    code: String,
    message: String,
}

#[derive(Deserialize)]
struct AnswerErrors {
    simulation: String,
    emulation: String,
}

fn decode_slice(length: usize) -> ClassicalFunction {
    let mut declaration = ClassicalFunction::new(format!("decode_slice__{length}"), 20.0);
    declaration.args = vec![ClassicalType::Bits(length)];
    declaration.results = vec![ClassicalType::F64, ClassicalType::Bits(length - 1)];
    declaration
}

#[kernel]
fn list_calls(
    two: &ClassicalFunction,
    three: &ClassicalFunction,
    fixed: &ClassicalFunction,
    wrong_length: bool,
) -> BuildResult<()> {
    let q = qudit(0)?;
    let mut acquisition = readout_line(&q)?;
    let measurement = readout(&mut acquisition, square(40, 0.05)?)?;
    let mut first = submit_classical(two, &[ClassicalArgument::Measurements(&[measurement; 2])])?;
    let first = wait_classical(&mut first, None)?;
    let mut second =
        submit_classical(three, &[ClassicalArgument::Measurements(&[measurement; 3])])?;
    let second = wait_classical(&mut second, None)?;
    let outcomes = [measurement; 2];
    let count = if wrong_length { 1 } else { 2 };
    let mut third = submit_classical(
        fixed,
        &[
            ClassicalArgument::Measurements(&outcomes[..count]),
            ClassicalArgument::Numbers(&[7.into(), 11.into()]),
        ],
    )?;
    let third = wait_classical(&mut third, None)?;
    let [ClassicalAnswer::Number(_), ClassicalAnswer::Bit(accept)] = first.answers.as_slice()
    else {
        return Err(BuildError::InvalidInput(
            "decode_slice__2 must return a number and one bit",
        ));
    };
    let [
        ClassicalAnswer::Number(_),
        ClassicalAnswer::Bit(_),
        ClassicalAnswer::Bit(_),
    ] = second.answers.as_slice()
    else {
        return Err(BuildError::InvalidInput(
            "decode_slice__3 must return a number and two bits",
        ));
    };
    let [ClassicalAnswer::Bit(_), ClassicalAnswer::Bit(_)] = third.answers.as_slice() else {
        return Err(BuildError::InvalidInput("fixed_pair must return two bits"));
    };
    let mut output = drive_line(&q)?;
    sync(&mut output, &mut acquisition)?;
    if *accept {
        drive(&mut output, square(40, 0.1)?)?;
    }
    Ok(())
}

fn field(value: &Value) -> Json {
    match value {
        Value::U8(bits) => json!(bits),
        Value::I32(counts) => json!(counts),
        Value::F64(score) if score.len() == 1 => json!(score[0]),
        _ => panic!("unexpected wire field {value:?}"),
    }
}

fn check_short_answer(error: Error, python: &str) {
    assert!(python.contains("decode_slice__3 returned 1 bit"));
    assert!(python.contains("pulse.Bits, 2"));
    let Error::InvalidSimulationInput(message) = error else {
        panic!("unexpected short reply error {error:?}");
    };
    assert!(message.contains("decode_slice__3 returned 1 bit for result 2"));
    assert!(message.contains("declared length is 2"));
}

#[test]
fn external_list_versions_and_length_diagnostics_match_python()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/classical_list_versions.json"
    ))?;
    let target = Target::from_json(fixture.target.to_string())?;
    let two = decode_slice(2);
    let three = decode_slice(3);
    let mut fixed = ClassicalFunction::new("fixed_pair", 20.0);
    fixed.args = vec![ClassicalType::Bits(2), ClassicalType::I32Array(2)];
    fixed.results = vec![ClassicalType::Bits(2)];
    let error = list_calls(&target, &two, &three, &fixed, true)
        .err()
        .expect("a short argument must be refused");
    assert_eq!(fixture.argument_error.code, "wrong_argument");
    assert!(fixture.argument_error.message.contains("takes 2 bits"));
    assert!(fixture.argument_error.message.contains("got 1"));
    assert_eq!(
        error,
        BuildError::ClassicalArgumentLength {
            function: "fixed_pair".into(),
            argument: 1,
            expected: ClassicalType::Bits(2),
            actual: 1,
        }
    );
    let message = error.to_string();
    assert!(message.contains("fixed_pair argument 1 takes 2 bits"));
    assert!(message.contains("got 1"));

    let kernel = list_calls(&target, &two, &three, &fixed, false)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let exported: Json = serde_json::from_slice(&program.export_emulator(
        &ExportOptions::new("classical_list_versions", &target),
        None,
    )?)?;
    let manifest = exported["manifest"]["functions"]
        .as_array()
        .expect("function versions");
    assert_eq!(manifest.len(), fixture.versions.len());
    for expected in &fixture.versions {
        let actual = manifest
            .iter()
            .find(|function| function["name"] == expected["name"])
            .expect("the reference version must be declared");
        for (key, value) in expected.as_object().expect("version fields") {
            assert_eq!(&actual[key], value, "{} {key}", expected["name"]);
        }
    }

    let answer_two = |_: &[Value]| Ok(vec![Value::F64(vec![0.25]), Value::U8(vec![1])]);
    let answer_three = |_: &[Value]| Ok(vec![Value::F64(vec![0.5]), Value::U8(vec![0, 1])]);
    let answer_fixed = |_: &[Value]| Ok(vec![Value::U8(vec![1, 0])]);
    let handlers = [
        ClassicalHandler {
            function: &two.name,
            handle: &answer_two,
        },
        ClassicalHandler {
            function: &three.name,
            handle: &answer_three,
        },
        ClassicalHandler {
            function: &fixed.name,
            handle: &answer_fixed,
        },
    ];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        handlers: &handlers,
        ..Default::default()
    };
    let simulation = simulate(&program, &options)?;
    let [branch] = simulation.branches.as_slice() else {
        panic!("one ground-state readout path");
    };
    assert_eq!(branch.calls.len(), fixture.calls.len());
    for (actual, expected) in branch.calls.iter().zip(&fixture.calls) {
        assert_eq!(actual.function, expected.name);
        assert_eq!(
            actual.arguments.iter().map(field).collect::<Vec<_>>(),
            expected.inputs
        );
        let answer = match actual.answer.as_slice() {
            [one] => field(one),
            many => Json::Array(many.iter().map(field).collect()),
        };
        assert_eq!(answer, expected.answer);
    }

    let short_reply = |_: &[Value]| Ok(vec![Value::F64(vec![0.5]), Value::U8(vec![1])]);
    let wrong_handlers = [
        handlers[0],
        ClassicalHandler {
            function: &three.name,
            handle: &short_reply,
        },
        handlers[2],
    ];
    check_short_answer(
        simulate(
            &program,
            &SimOptions {
                handlers: &wrong_handlers,
                ..options
            },
        )
        .expect_err("simulation must reject the short reply"),
        &fixture.answer_errors.simulation,
    );
    check_short_answer(
        emulate(
            &program,
            &EmulationOptions {
                handlers: &wrong_handlers,
                service_time: ServiceTime::None,
                ..Default::default()
            },
        )
        .expect_err("emulation must reject the short reply"),
        &fixture.answer_errors.emulation,
    );
    Ok(())
}

#[test]
fn classical_list_and_fixed_external_signatures_match_python() -> BuildResult<()> {
    #[kernel]
    fn classical_signatures(
        flip_one: &ClassicalFunction,
        flip_three: &ClassicalFunction,
        external: &ClassicalFunction,
        wrong_length: bool,
    ) -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let probe = square(40, 0.05)?;
        let first = readout(&mut line, probe)?;
        let second = readout(&mut line, probe)?;
        let third = readout(&mut line, probe)?;
        submit_classical(flip_one, &[ClassicalArgument::Measurements(&[first])])?;
        let mut flip = submit_classical(
            flip_three,
            &[ClassicalArgument::Measurements(&[first, second, third])],
        )?;
        wait_classical(&mut flip, None)?;
        let measurements = [first, second];
        let length = usize::from(wrong_length) + 1;
        let mut remote = submit_classical(
            external,
            &[
                ClassicalArgument::Measurements(&measurements[..length]),
                ClassicalArgument::Numbers(&[7.into(), 11.into()]),
            ],
        )?;
        wait_classical(&mut remote, None)?;
        Ok(())
    }

    let [flip_one, flip_three] = [1, 3].map(|length| {
        let mut function = ClassicalFunction::new(format!("flip__{length}"), 100.0);
        function.args = vec![ClassicalType::Bits(length)];
        function.results = vec![ClassicalType::Bits(length)];
        function
    });
    let mut external = ClassicalFunction::new("external_pair", 80.0);
    external.args = vec![ClassicalType::Bits(1), ClassicalType::I32Array(2)];
    external.results = vec![ClassicalType::F64, ClassicalType::Bits(1)];
    assert_eq!(flip_one.dispatch_key()?, 1_448_911_591);
    assert_eq!(flip_three.dispatch_key()?, 1_482_466_829);
    assert_eq!(external.dispatch_key()?, 1_331_398_431);

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .expect("Surface-17 target");
    let oracle: Json = serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    let kernel = classical_signatures(&target, &flip_one, &flip_three, &external, false)?;
    assert_eq!(
        json!(kernel.packed_words()),
        oracle["classical_signatures"]["packed_words"]
    );
    let error = classical_signatures(&target, &flip_one, &flip_three, &external, true).err();
    assert_eq!(
        oracle["classical_signature_wrong_length"]["error"]["code"],
        "wrong_argument"
    );
    assert_eq!(
        error,
        Some(BuildError::ClassicalArgumentLength {
            function: "external_pair".into(),
            argument: 1,
            expected: ClassicalType::Bits(1),
            actual: 2,
        })
    );
    Ok(())
}
