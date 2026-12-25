// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::RefCell, collections::BTreeMap, f64::consts::FRAC_1_SQRT_2};

use cudaq_pulse::{
    ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Kernel,
    Target, compile,
    simulation::{
        BranchCoverage, ClassicalHandler, Complex64, CpuProgramOptions, IqAmplifier,
        IqCallbackModel, IqResonator, ReadoutAssignment, SimOptions, simulate,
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
    correlations: Vec<(i64, i64, f64, f64, f64)>,
}

fn target() -> Target {
    let calibration: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/adaptive_calibration.json"
    ))
    .unwrap();
    let mut data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    data["control_system"] = calibration["control_system"].clone();
    Target::from_json(data.to_string()).unwrap()
}

fn iq_model() -> IqCallbackModel<'static> {
    IqCallbackModel {
        qudit: 0,
        resonator: IqResonator {
            dispersive_shift_hz: 2.0e6,
            linewidth_hz: 6.3e6,
            photons_at_unit_amplitude: 100.0,
            efficiency: 0.5,
        },
        receiver: Default::default(),
    }
}

#[test]
fn sampled_iq_callback_retimes_the_following_readout() {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/iq_callback.json")).unwrap();
    let target = target();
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
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        initial_state_vector: Some(&[Complex64::new(FRAC_1_SQRT_2, 0.0); 2]),
        shots_count: Some(reference.shots),
        seed: Some(23),
        branches: BranchCoverage::Sampled,
        readout_assignments: &[ReadoutAssignment {
            qudit: 0,
            probabilities: &[&[0.78, 0.22], &[0.35, 0.65]],
        }],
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
        iq_callbacks: &[iq_model()],
        ..Default::default()
    };
    let plain = simulate(&program, &options).unwrap();
    assert!(plain.callback_iq().is_none());
    let plain_points = seen.take();
    let options = SimOptions {
        retain_callback_iq: true,
        iq: true,
        ..options
    };
    let result = simulate(&program, &options).unwrap();
    let mut points = seen.take();
    assert_eq!(points, plain_points);
    assert_eq!(result.records, plain.records);
    assert_eq!(result.true_records(), plain.true_records());
    assert_eq!(result.branches, plain.branches);
    assert_eq!(result.density, plain.density);
    assert_eq!(result, simulate(&program, &options).unwrap());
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

    let reported = result.records.as_ref().unwrap();
    let actual = result.true_records().unwrap();
    let shots = result.callback_iq().unwrap();
    let iq = result.iq().unwrap();
    assert_eq!(shots.len(), reference.shots);
    let mut retained = Vec::new();
    let mut correlations: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (((shot, actual), reported), iq) in shots.iter().zip(actual).zip(reported).zip(iq) {
        let [sample] = shot.samples.as_slice() else {
            panic!("expected one stored callback IQ argument per shot")
        };
        assert_eq!(
            (sample.measurement, sample.call, sample.value_offset),
            (0, 0, 0)
        );
        let branch = &result.branches[shot.branch];
        assert_eq!(&branch.levels, reported);
        assert_eq!(branch.true_levels(), actual);
        let [i, q] = sample.point.map(f64::from);
        assert_eq!(iq[0], Some(Complex64::new(i, q)));
        assert!(iq[1].is_some());
        let delay = if q > 0.0 { 240.0 } else { 100.0 };
        assert_eq!(branch.calls[0].answer, [Value::F64(vec![delay])]);
        retained.push([i, q]);
        correlations
            .entry((actual[0], reported[0]))
            .or_default()
            .push([i, q]);
    }
    points.sort_unstable_by_key(|point| point.map(f64::to_bits));
    retained.sort_unstable_by_key(|point| point.map(f64::to_bits));
    assert_eq!(retained, points);
    for (actual, reported, mean_i, mean_q, positive) in reference.correlations {
        let samples = &correlations[&(actual, reported)];
        assert!(samples.len() > 250);
        let count = samples.len() as f64;
        let rust_i = samples.iter().map(|sample| sample[0]).sum::<f64>() / count;
        let rust_q = samples.iter().map(|sample| sample[1]).sum::<f64>() / count;
        let rust_positive = samples.iter().filter(|sample| sample[1] > 0.0).count() as f64 / count;
        assert!(
            (rust_i - mean_i).abs() < 0.13,
            "mean I for ({actual}, {reported}): {rust_i} versus {mean_i}"
        );
        assert!(
            (rust_q - mean_q).abs() < 0.13,
            "mean Q for ({actual}, {reported}): {rust_q} versus {mean_q}"
        );
        assert!(
            (rust_positive - positive).abs() < 0.09,
            "positive Q for ({actual}, {reported}): {rust_positive} versus {positive}"
        );
    }

    let keep = |branch: &cudaq_pulse::simulation::Branch| {
        branch.calls[0].answer == [Value::F64(vec![240.0])]
    };
    assert!(plain.postselect(keep).unwrap().records.is_none());
    let postselected = result.postselect(keep).unwrap();
    let kept_rows: Vec<_> = shots
        .iter()
        .enumerate()
        .filter(|(_, shot)| shot.samples[0].point[1] > 0.0)
        .collect();
    let postselected_iq = postselected.callback_iq().unwrap();
    assert_eq!(postselected_iq.len(), kept_rows.len());
    for (index, (original, shot)) in kept_rows.into_iter().enumerate() {
        let selected = &postselected_iq[index];
        assert_eq!(selected.samples, shot.samples);
        assert_eq!(
            postselected.branches[selected.branch].calls,
            result.branches[shot.branch].calls
        );
        assert_eq!(
            postselected.records.as_ref().unwrap()[index],
            reported[original]
        );
        assert_eq!(
            postselected.true_records().unwrap()[index],
            actual[original]
        );
        assert_eq!(postselected.iq().unwrap()[index], iq[original]);
        if index < 8 {
            assert_eq!(
                postselected.iq_trace(0).unwrap().nth(index),
                result.iq_trace(0).unwrap().nth(original),
            );
        }
    }
}

#[test]
fn timed_out_callbacks_keep_each_iq_argument() {
    let target = target();
    let kernel = Kernel::new("two_iq_arguments", &target, |builder| {
        let mut check = ClassicalFunction::new("check", 50.0);
        check.nominal_ns = 25.0;
        check.args = vec![ClassicalType::Iq(2)];
        check.results = vec![ClassicalType::F64];
        let qudit = builder.qudit(0)?;
        let mut receiver = builder.readout_line(&qudit)?;
        let envelope = builder.square(400, 0.08)?;
        let first = builder.readout(&mut receiver, envelope)?;
        let mut request = builder
            .submit_classical(&check, &[ClassicalArgument::Measurements(&[first, first])])?;
        builder.wait_classical(&mut request, Some(25.0))?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let seen = RefCell::new(Vec::new());
    let check = |arguments: &[Value]| {
        let [Value::F32(points)] = arguments else {
            panic!("expected two interleaved IQ pairs")
        };
        let pair: [f32; 4] = points.as_slice().try_into().unwrap();
        seen.borrow_mut().push(pair.map(f32::to_bits));
        Ok(vec![Value::F64(vec![1.0])])
    };
    let mut amplified = iq_model();
    amplified.receiver.loss_db = 1.0;
    amplified.receiver.amplifiers = &[IqAmplifier {
        gain_db: 20.0,
        noise_temperature_k: 0.3,
    }];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        shots_count: Some(64),
        seed: Some(17),
        branches: BranchCoverage::Sampled,
        handlers: &[ClassicalHandler {
            function: "check",
            handle: &check,
        }],
        iq_callbacks: &[amplified],
        retain_callback_iq: true,
        iq: true,
        ..Default::default()
    };
    let result = simulate(&program, &options).unwrap();
    assert_eq!(result.branches.len(), 2);
    let mut retained = Vec::new();
    for (shot, measurement) in result
        .callback_iq()
        .unwrap()
        .iter()
        .zip(result.iq().unwrap())
    {
        let [first, second] = shot.samples.as_slice() else {
            panic!("expected a stored pair for both positions of the repeated readout")
        };
        assert_eq!(
            (first.measurement, first.call, first.value_offset),
            (0, 0, 0)
        );
        assert_eq!(
            (second.measurement, second.call, second.value_offset),
            (0, 0, 2)
        );
        let [i0, q0] = first.point;
        let [i1, q1] = second.point;
        assert_eq!(
            measurement[0],
            Some(Complex64::new(f64::from(i1), f64::from(q1)))
        );
        retained.push([i0, q0, i1, q1].map(f32::to_bits));
    }
    let mut points = seen.take();
    assert_eq!(points.len(), 64);
    points.sort_unstable();
    retained.sort_unstable();
    assert_eq!(retained, points);
    let late = result
        .postselect(|branch| !branch.calls[0].in_time)
        .unwrap();
    let shots = late.callback_iq().unwrap();
    assert!((16..48).contains(&shots.len()));
    assert!(
        shots
            .iter()
            .all(|shot| shot.branch == 0 && shot.samples.len() == 2)
    );
    assert_eq!(late.records.as_ref().unwrap().len(), shots.len());
}
