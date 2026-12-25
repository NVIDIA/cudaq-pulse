// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::RefCell, collections::BTreeMap, f64::consts::FRAC_1_SQRT_2};

use cudaq_pulse::{
    ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Kernel,
    Target, compile,
    simulation::{
        BranchCoverage, ClassicalHandler, Complex64, CpuProgramOptions, IqCallbackModel,
        IqResonator, SimOptions, simulate,
    },
    wire::Value,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    shots: usize,
    mean: [f64; 2],
    variance: [f64; 2],
    groups: Vec<(i64, i64, f64, f64, f64)>,
}

#[test]
fn sampled_iq_callback_retimes_the_following_readout() {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/iq_callback.json")).unwrap();
    let calibration: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/adaptive_calibration.json"
    ))
    .unwrap();
    let mut data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    data["control_system"] = calibration["control_system"].clone();
    let target = Target::from_json(data.to_string()).unwrap();
    let kernel = Kernel::new("track_with_iq", &target, |builder| {
        let mut choose_wait = ClassicalFunction::new("choose_wait", 50.0);
        choose_wait.args = vec![ClassicalType::Iq(1)];
        choose_wait.results = vec![ClassicalType::F64];
        let mut audit = ClassicalFunction::new("audit", 50.0);
        audit.args = vec![ClassicalType::Bits(1)];
        audit.results = vec![ClassicalType::F64];
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut receiver = builder.readout_line(&qudit)?;
        let envelope = builder.square(400, 0.08)?;
        let first = builder.readout(&mut receiver, envelope)?;
        builder.sync(&mut [(&mut drive).into(), (&mut receiver).into()])?;
        let mut request =
            builder.submit_classical(&choose_wait, &[ClassicalArgument::Measurements(&[first])])?;
        let reply = builder.wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Number(wait)] = reply.answers.as_slice() else {
            unreachable!("one delay")
        };
        builder.variable_wait(&mut drive, wait.clone(), 100, Some(240))?;
        builder.sync(&mut [(&mut drive).into(), (&mut receiver).into()])?;
        let envelope = builder.square(80, 0.02)?;
        let second = builder.readout(&mut receiver, envelope)?;
        let mut request =
            builder.submit_classical(&audit, &[ClassicalArgument::Measurements(&[second])])?;
        builder.wait_classical(&mut request, None)?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let seen = RefCell::new(Vec::new());
    let choose_wait = |arguments: &[Value]| {
        let [Value::F32(point)] = arguments else {
            panic!("expected an IQ field in wire order")
        };
        let [i, q] = point.as_slice() else {
            panic!("expected exactly one interleaved IQ pair")
        };
        seen.borrow_mut().push([f64::from(*i), f64::from(*q)]);
        Ok(vec![Value::F64(vec![if *q > 0.0 { 240.0 } else { 100.0 }])])
    };
    let audit = |arguments: &[Value]| {
        let [Value::U8(bits)] = arguments else {
            panic!("expected bits")
        };
        Ok(vec![Value::F64(vec![f64::from(bits[0])])])
    };
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            initial_state_vector: Some(&[Complex64::new(FRAC_1_SQRT_2, 0.0); 2]),
            shots_count: Some(reference.shots),
            seed: Some(23),
            branches: BranchCoverage::Sampled,
            handlers: &[
                ClassicalHandler {
                    function: "choose_wait",
                    handle: &choose_wait,
                },
                ClassicalHandler {
                    function: "audit",
                    handle: &audit,
                },
            ],
            iq_callbacks: &[IqCallbackModel {
                qudit: 0,
                resonator: IqResonator {
                    dispersive_shift_hz: 2.0e6,
                    linewidth_hz: 6.3e6,
                    photons_at_unit_amplitude: 100.0,
                    efficiency: 0.5,
                },
                receiver: Default::default(),
            }],
            ..Default::default()
        },
    )
    .unwrap();
    let points = seen.into_inner();
    assert_eq!(points.len(), reference.shots);
    assert_eq!(result.records.as_ref().unwrap().len(), reference.shots);
    for component in 0..2 {
        let mean = points.iter().map(|z| z[component]).sum::<f64>() / points.len() as f64;
        let variance = points
            .iter()
            .map(|z| (z[component] - mean).powi(2))
            .sum::<f64>()
            / points.len() as f64;
        assert!(
            (mean - reference.mean[component]).abs() < 0.07,
            "IQ mean {mean}"
        );
        assert!(
            (variance - reference.variance[component]).abs() < 0.08,
            "IQ variance {variance}"
        );
    }
    let mut groups = BTreeMap::new();
    for branch in &result.branches {
        let [choose, report] = branch.calls.as_slice() else {
            panic!("expected two calls")
        };
        let [Value::F64(delay)] = choose.answer.as_slice() else {
            panic!("expected a delay")
        };
        assert_eq!(report.arguments, [Value::U8(vec![branch.levels[1] as u8])]);
        let key = (
            branch.levels[0],
            delay[0] as i64,
            choose.start_ns.to_bits(),
            report.start_ns.to_bits(),
        );
        *groups.entry(key).or_insert(0.0) += branch.probability;
    }
    assert_eq!(groups.len(), reference.groups.len());
    for (level, delay, choose_ns, report_ns, probability) in reference.groups {
        let key = (level, delay, choose_ns.to_bits(), report_ns.to_bits());
        let actual = groups.get(&key).unwrap_or_else(|| {
            panic!("missing timing for {level}, {delay}, {choose_ns}, {report_ns}: {groups:?}")
        });
        assert!((actual - probability).abs() < 0.04);
    }
}
