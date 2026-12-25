// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction,
    ClassicalType, CompileOptions, Error, Expr, Gate, Kernel, NumericType, Param, S, Target,
    compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{ClassicalHandler, CpuProgramOptions, SimOptions, simulate},
    system::drift::{OrnsteinUhlenbeck, QuditParameter, Telegraph},
    wire::Value as WireValue,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Reference {
    control_system: Value,
    calls: Vec<CallTiming>,
    one_update: [[f64; 3]; 2],
    aged_points: Vec<AgedPoint>,
    branches: Vec<BranchReference>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct CallTiming {
    submit_cycles: Option<i64>,
    due_cycles: Option<i64>,
    taken_cycles: Option<i64>,
}

#[derive(Deserialize)]
struct AgedPoint {
    hour: usize,
    frequency_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    population: f64,
}

#[derive(Deserialize)]
struct BranchReference {
    levels: Vec<i64>,
    probability: f64,
    calls: Vec<AnswerReference>,
}

#[derive(Deserialize)]
struct AnswerReference {
    start_ns: f64,
    answer: [f64; 3],
}

// [docs:estimator]
fn estimator() -> ClassicalFunction {
    let mut update = ClassicalFunction::new("update_t1__1", 500.0);
    update.args = vec![
        ClassicalType::Bits(1),
        ClassicalType::F64,
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    update.results = vec![ClassicalType::F64; 3];
    update
}

fn update_t1(bit: bool, shape: f64, rate: f64, wait_ns: f64) -> [f64; 3] {
    let (after_decay, still_excited) = if bit { (0.14, 0.89) } else { (0.86, 0.11) };
    let ratio = wait_ns / rate;
    let exponent = -shape * ratio.ln_1p();
    let survival = exponent.exp();
    let decay = -exponent.exp_m1();
    let norm = after_decay * decay + still_excited * survival;
    let r = 1.0 / (1.0 + ratio);
    let s = ratio * r;
    let first = after_decay * (s + r * decay) + still_excited * survival * r;
    let second =
        after_decay * (s * (2.0 * r + s) + r * r * decay) + still_excited * survival * r * r;
    let inverse = norm / (shape * first);
    let shape = 1.0 / ((shape + 1.0) * (second / first) * inverse - 1.0).max(1e-12);
    let rate = shape * rate * inverse;
    [shape, rate, (0.51 * rate / shape).clamp(100.0, 200_000.0)]
}
// [/docs:estimator]

// [docs:tracking_kernel]
fn track_t1<'target>(
    target: &'target Target,
    shots: usize,
    estimator: &ClassicalFunction,
) -> BuildResult<Kernel<'target>> {
    let clock = target.clock_ghz();
    Kernel::new("track_t1", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        let measurement = readout.calibration(builder, [0, 1])?;

        let mut shape = Expr::from(&Param::<f64>::new(0, "shape"));
        let mut rate = Expr::from(&Param::<f64>::new(1, "rate"));
        let mut wait = Expr::from(&Param::<f64>::new(2, "wait_ns"));
        let min_cycles = (100.0 * clock).round() as i64;
        let max_cycles = (200_000.0 * clock).round() as i64;
        for _ in 0..shots {
            builder.drive_calibrated(&mut drive, flip)?;
            builder.variable_wait(
                &mut drive,
                wait.clone() * clock,
                min_cycles,
                Some(max_cycles),
            )?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let bit = builder.readout_calibrated(&mut readout, measurement)?;
            let mut request = builder.submit_classical(
                estimator,
                &[
                    ClassicalArgument::Measurements(&[bit]),
                    ClassicalArgument::Numbers(&[shape]),
                    ClassicalArgument::Numbers(&[rate]),
                    ClassicalArgument::Numbers(&[wait]),
                ],
            )?;
            let reply = builder.wait_classical(&mut request, None)?;
            let [
                ClassicalAnswer::Number(next_shape),
                ClassicalAnswer::Number(next_rate),
                ClassicalAnswer::Number(next_wait),
            ] = reply.answers.as_slice()
            else {
                return Err(BuildError::InvalidInput(
                    "the estimator returns three numbers",
                ));
            };
            shape = next_shape.clone();
            rate = next_rate.clone();
            wait = next_wait.clone();

            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            builder.if_(bit, |builder, excited| {
                if excited {
                    builder.drive_calibrated(&mut drive, flip)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}
// [/docs:tracking_kernel]

fn handle_update(arguments: &[WireValue]) -> Result<Vec<WireValue>, Error> {
    let [
        WireValue::U8(bits),
        WireValue::F64(shape),
        WireValue::F64(rate),
        WireValue::F64(wait),
    ] = arguments
    else {
        return Err(Error::InvalidSimulationInput(
            "invalid estimator request".into(),
        ));
    };
    match (
        bits.as_slice(),
        shape.as_slice(),
        rate.as_slice(),
        wait.as_slice(),
    ) {
        ([bit], [shape], [rate], [wait]) => Ok(update_t1(*bit != 0, *shape, *rate, *wait)
            .map(|value| WireValue::F64(vec![value]))
            .into()),
        _ => Err(Error::InvalidSimulationInput(
            "invalid estimator field length".into(),
        )),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/adaptive_calibration.json"))?;
    docs_snippets::region("estimator"); // docs:hide
    let estimator = estimator();
    for (bit, expected) in [0, 1].into_iter().zip(reference.one_update) {
        let reply = handle_update(&[
            WireValue::U8(vec![bit]),
            WireValue::F64(vec![3.0]),
            WireValue::F64(vec![450_000.0]),
            WireValue::F64(vec![50_000.0]),
        ])?;
        for (actual, expected) in reply.into_iter().zip(expected) {
            let WireValue::F64(actual) = actual else {
                unreachable!()
            };
            assert!((actual[0] - expected).abs() <= 1e-12 * expected.abs().max(1.0));
        }
    }

    docs_snippets::region("tracking_kernel"); // docs:hide
    // [docs:compile]
    docs_snippets::region("compile"); // docs:hide
    let mut data: Value = serde_json::from_str(include_str!("../targets/transmon_surface17.json"))?;
    data["control_system"] = reference.control_system;
    let target = Target::from_json(data.to_string())?;
    let kernel = track_t1(&target, 50, &estimator)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    // [/docs:compile]

    // [docs:count_calls]
    docs_snippets::region("count_calls"); // docs:hide
    let prior = [3.0, 450_000.0, 50_000.0].map(Argument::Float);
    let scheduled = compiled.lower(&prior)?;
    let bytes = scheduled.export_v2(&ExportOptions::new("track_t1", &target))?;
    let controller = ControllerProgram::from_bytes(&bytes)?;
    println!("calls to the estimator: {}", controller.calls.len());
    // [/docs:count_calls]
    assert!(
        controller
            .calls
            .iter()
            .all(|call| call.function == estimator.name)
    );
    let timings: Vec<_> = controller
        .calls
        .iter()
        .map(|call| CallTiming {
            submit_cycles: call.submit_cycles,
            due_cycles: call.due_cycles,
            taken_cycles: call.taken_cycles,
        })
        .collect();
    assert_eq!(timings, reference.calls);

    // [docs:simulate_three]
    docs_snippets::region("simulate_three"); // docs:hide
    let short = track_t1(&target, 3, &estimator)?;
    let short = compile(&short, &CompileOptions::default())?.lower(&prior)?;
    let model = &reference.aged_points[0];
    let result = simulate(
        &short,
        &SimOptions {
            handlers: &[ClassicalHandler {
                function: &estimator.name,
                handle: &handle_update,
            }],
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                qudit_frequency_hz: &[model.frequency_hz],
                t1_ns: &[model.t1_ns],
                t2_ns: &[model.t2_ns],
                thermal_populations: &[model.thermal],
                ..Default::default()
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    println!("branches: {}", result.branches.len());
    // [/docs:simulate_three]

    // [docs:likeliest_branch]
    docs_snippets::region("likeliest_branch"); // docs:hide
    let likeliest = result
        .branches
        .iter()
        .max_by(|a, b| a.probability.total_cmp(&b.probability))
        .unwrap();
    println!("{:>11}  {:>10}", "T1 estimate", "next wait");
    for answer in likeliest.answers(&estimator.name) {
        let [
            WireValue::F64(shape),
            WireValue::F64(rate),
            WireValue::F64(wait),
        ] = answer
        else {
            unreachable!("the estimator returns three numbers");
        };
        let t1_us = rate[0] / shape[0] / 1000.0;
        let wait_us = wait[0] / 1000.0;
        println!("{t1_us:8.1} µs  {wait_us:7.1} µs");
    }
    // [/docs:likeliest_branch]
    assert_eq!(result.branches.len(), reference.branches.len());
    for expected in &reference.branches {
        let branch = result
            .branches
            .iter()
            .find(|branch| branch.levels == expected.levels)
            .unwrap();
        assert!((branch.probability - expected.probability).abs() < 1e-5);
        assert_eq!(branch.calls.len(), expected.calls.len());
        for (call, expected) in branch.calls.iter().zip(&expected.calls) {
            assert_eq!(call.start_ns, expected.start_ns);
            for (actual, expected) in call.answer.iter().zip(expected.answer) {
                let WireValue::F64(actual) = actual else {
                    unreachable!()
                };
                assert!((actual[0] - expected).abs() <= 1e-12 * expected.abs().max(1.0));
            }
        }
    }

    // [docs:drift_laws]
    docs_snippets::region("drift_laws"); // docs:hide
    let hour = S.checked_scale(3600.0)?;
    let t1 = Telegraph::seeded(11, 0, QuditParameter::T1Us, 0.25, S.checked_scale(600.0)?)?;
    let frequency =
        OrnsteinUhlenbeck::seeded(11, 0, QuditParameter::FrequencyHz, 20e3, hour.clone())?;
    let calibrated_t1 = reference.aged_points[0].t1_ns / 1000.0;
    for hours in [0, 1, 2, 1] {
        let age = hour.checked_scale(f64::from(hours))?;
        let t1_us = t1.at(calibrated_t1, &age)?;
        let offset_khz = frequency.at(0.0, &age)? / 1e3;
        println!("{hours} h: T1 {t1_us:5.1} µs, frequency {offset_khz:+5.1} kHz");
    }
    // [/docs:drift_laws]

    // [docs:aged_playback]
    docs_snippets::region("aged_playback"); // docs:hide
    let point = Kernel::new("t1_point", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        let wait = Param::<f64>::new(0, "wait_ns");
        let cycles = (Expr::from(&wait) * target.clock_ghz() + 0.5).cast(NumericType::I64);
        builder.drive_calibrated(&mut drive, flip)?;
        builder.wait(&mut drive, cycles)
    })?;
    let point = compile(&point, &CompileOptions::default())?.lower(&[Argument::Float(20_000.0)])?;
    let calibrated = point.serialize()?;
    let mut populations = Vec::new();
    for aged in &reference.aged_points {
        let age = hour.checked_scale(aged.hour as f64)?;
        let t1_ns = t1.at(calibrated_t1, &age)? * 1000.0;
        assert_eq!(t1_ns, aged.t1_ns); // docs:hide
        let result = simulate(
            &point,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    qudit_frequency_hz: &[aged.frequency_hz],
                    t1_ns: &[t1_ns],
                    t2_ns: &[aged.t2_ns],
                    thermal_populations: &[aged.thermal],
                    ..Default::default()
                },
                dt_ns: Some(0.25),
                ..Default::default()
            },
        )?;
        populations.push((aged.hour, result.level_population(0, 1).unwrap()));
    }
    println!(
        "same calibrated program at both ages: {}",
        point.serialize()? == calibrated
    );
    for (hour, population) in &populations {
        println!("P(1) after 20 µs at {hour} h: {population:.3}");
    }
    // [/docs:aged_playback]
    for ((_, population), expected) in populations.into_iter().zip(&reference.aged_points) {
        assert!((population - expected.population).abs() < 1e-5);
    }
    Ok(())
}
