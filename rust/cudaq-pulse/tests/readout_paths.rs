// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions,
    ErrorKind, Kernel, Module, ReadOptions, Target, compile, simulation::Complex64,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Oracle {
    mlir: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    path: Vec<Vec<i64>>,
    signals: Vec<Signal>,
}

#[derive(Deserialize)]
struct Signal {
    readout: i64,
    iteration: Vec<i64>,
    frequency_hz: Option<f64>,
    peak_amplitude: Option<f64>,
    initial_frequency_hz: Option<f64>,
    envelope: Vec<[f64; 2]>,
    offset_cycles: i64,
    window_cycles: i64,
    weights: Vec<[f64; 2]>,
    acquisition: bool,
}

fn compare_samples(actual: &[Complex64], expected: &[[f64; 2]]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, [re, im]) in actual.iter().zip(expected) {
        assert!((actual.real - re).hypot(actual.imaginary - im) < 1e-14);
    }
}

#[test]
fn readout_signal_paths_match_the_python_binding() {
    let oracle: Oracle =
        serde_json::from_str(include_str!("../../../tests/parity/readout_paths.json")).unwrap();
    let module = Module::read(oracle.mlir.as_bytes(), &ReadOptions::default()).unwrap();
    for case in oracle.cases {
        let path = case.path.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let signals = module.readout_signals(&path).unwrap();
        assert_eq!(signals.len(), case.signals.len());
        for (actual, expected) in signals.iter().zip(&case.signals) {
            assert_eq!(actual.readout, expected.readout);
            assert_eq!(actual.iteration, expected.iteration);
            assert_eq!(actual.qudit, Some(0));
            assert_eq!(actual.frequency_hz, expected.frequency_hz);
            assert_eq!(actual.initial_frequency_hz, expected.initial_frequency_hz);
            assert_eq!(actual.peak_amplitude, expected.peak_amplitude);
            assert_eq!(actual.offset_cycles, expected.offset_cycles);
            assert_eq!(actual.window_cycles, expected.window_cycles);
            assert_eq!(actual.acquisition, expected.acquisition);
            compare_samples(&actual.envelope, &expected.envelope);
            compare_samples(&actual.weights, &expected.weights);
        }
    }
}

#[test]
fn classical_iq_stop_identifies_each_wire_pair_and_binds_iq_results() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/t_state_injection.json"
    ))
    .unwrap();
    let mut data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    data["control_system"] = reference["control_system"].clone();
    let target = Target::from_json(data.to_string()).unwrap();
    let kernel = Kernel::new("iq_classical_stop", &target, |builder| {
        let mut receive = ClassicalFunction::new("receive", 70.0);
        receive.args = vec![
            ClassicalType::F64,
            ClassicalType::Iq(2),
            ClassicalType::Bits(1),
        ];
        receive.results = vec![ClassicalType::Iq(1)];
        let q = builder.qudit(0)?;
        let mut readout = builder.readout_line(&q)?;
        let mut drive = builder.drive_line(&q)?;
        let envelope = builder.square(20, 0.05)?;
        let first = builder.readout(&mut readout, envelope)?;
        let second = builder.readout(&mut readout, envelope)?;
        let mut call = builder.submit_classical(
            &receive,
            &[
                ClassicalArgument::Numbers(&[2.5.into()]),
                ClassicalArgument::Measurements(&[second, first]),
                ClassicalArgument::Measurements(&[second]),
            ],
        )?;
        let reply = builder.wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(i), ClassicalAnswer::Number(q)] = reply.answers.as_slice()
        else {
            unreachable!("a single IQ result is two numbers")
        };
        let pulse = builder.square_complex(20, i.clone(), q.clone())?;
        builder.drive(&mut drive, pulse)?;
        Ok(())
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let module = Module::read(&scheduled.serialize().unwrap(), &ReadOptions::default()).unwrap();
    assert!(
        module
            .next_classical_call_with_iq(&[&[0, 0]])
            .unwrap()
            .is_none()
    );
    let path: &[&[i64]] = &[&[0, 0], &[1, 1]];
    let call = module.next_classical_call_with_iq(path).unwrap().unwrap();
    assert_eq!(call.function, "receive");
    assert_eq!(call.input_types, ["f64", "iq:2", "bits:1"]);
    assert_eq!(call.result_types, ["iq:1"]);
    assert_eq!(call.input_values, [2.5, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(call.iq_inputs.len(), 2);
    assert_eq!(
        (call.iq_inputs[0].value_offset, call.iq_inputs[0].readout),
        (1, 1)
    );
    assert_eq!(
        (call.iq_inputs[1].value_offset, call.iq_inputs[1].readout),
        (3, 0)
    );
    assert!(
        call.iq_inputs
            .iter()
            .all(|source| source.iteration.is_empty())
    );
    assert_eq!(
        module
            .bind_classical_call(call.index, &[0.1])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidValue
    );
    let bound = module
        .bind_classical_call(call.index, &[0.1, -0.25])
        .unwrap();
    assert!(bound.next_classical_call_with_iq(path).unwrap().is_none());
    assert!(module.next_classical_call_with_iq(path).unwrap().is_some());
}
