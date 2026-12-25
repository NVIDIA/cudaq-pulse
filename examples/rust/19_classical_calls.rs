// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode a readout with a timeout, track T1, and emulate the decoder link.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use cudaq_pulse::{
    BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, Expr, Kernel, NS, NumericType, RoundDirection, Scheduled, SimOptions,
    Target, US,
    classical::emulation::{EmulationOptions, ServiceTime, Transport, emulate},
    compile,
    export::{CallManifest, ControllerCall, ExportOptions},
    simulate,
    simulation::{ClassicalHandler, Complex64, CpuProgramOptions},
    wire::Value,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

const SYSTEM: &str = "classical-demo";
const DECODE: &str = "decode__1";
const UPDATE_T1: &str = "update_t1__1";
const ROUNDS: usize = 3;
const WAIT_BOUNDS_NS: [f64; 2] = [100.0, 20_000.0];

fn decoded_feed_forward(target: &Target) -> ExampleResult<Scheduled> {
    let mut decoder = ClassicalFunction::new(DECODE, 4_500.0);
    decoder.minimum_ns = 3_000.0;
    decoder.nominal_ns = 3_500.0;
    decoder.args = vec![ClassicalType::Bits(1)];
    decoder.results = vec![ClassicalType::Bits(1)];
    let kernel = Kernel::new("decoded_feed_forward", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        let measured = builder.readout(&mut readout, probe)?;
        let mut call =
            builder.submit_classical(&decoder, &[ClassicalArgument::Measurements(&[measured])])?;
        let reply = builder.wait_classical(&mut call, Some(4_000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(correct)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput("decoder must return one bit"));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let flip = builder.square(NS.checked_scale(20.0)?, PI / 20.0)?;
        builder.if_(in_time, |builder, timely| {
            if timely {
                builder.if_(*correct, |builder, needed| {
                    if needed {
                        builder.drive(&mut drive, flip)?;
                    }
                    Ok(())
                })
            } else {
                builder.if_(measured, |builder, excited| {
                    if excited {
                        builder.drive(&mut drive, flip)?;
                    }
                    Ok(())
                })
            }
        })
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn track_t1(target: &Target) -> ExampleResult<Scheduled> {
    let mut update = ClassicalFunction::new(UPDATE_T1, 200.0);
    update.link = 1;
    update.args = vec![
        ClassicalType::Bits(1),
        ClassicalType::F64,
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    update.results = vec![ClassicalType::F64; 3];
    let kernel = Kernel::new("track_t1", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = builder.square(NS.checked_scale(20.0)?, PI / 20.0)?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        let step = builder.round_duration((&mut drive).into(), 1_i64, RoundDirection::Up)?;
        let cycles_per_us = builder.round_duration((&mut drive).into(), US, RoundDirection::Up)?;
        let [low, high] = WAIT_BOUNDS_NS.map(|ns| (target.clock_ghz() * ns) as i64);

        builder.drive(&mut drive, flip)?;
        builder.wait(&mut drive, US.checked_scale(5.0)?)?;
        let mut alpha = Expr::from(1.0);
        let mut beta = Expr::from(5_000.0);
        let mut wait_ns = Expr::from(5_000.0);
        for _ in 0..ROUNDS {
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let survived = builder.readout(&mut readout, probe)?;
            let mut call = builder.submit_classical(
                &update,
                &[
                    ClassicalArgument::Measurements(&[survived]),
                    ClassicalArgument::Numbers(&[alpha]),
                    ClassicalArgument::Numbers(&[beta]),
                    ClassicalArgument::Numbers(&[wait_ns]),
                ],
            )?;
            let reply = builder.wait_classical(&mut call, None)?;
            let [
                ClassicalAnswer::Number(next_alpha),
                ClassicalAnswer::Number(next_beta),
                ClassicalAnswer::Number(next_wait),
            ] = reply.answers.as_slice()
            else {
                return Err(BuildError::InvalidInput(
                    "T1 update must return three numbers",
                ));
            };
            alpha = next_alpha.clone();
            beta = next_beta.clone();
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            builder.if_(survived, |builder, excited| {
                if excited {
                    builder.drive(&mut drive, flip)?;
                }
                Ok(())
            })?;
            builder.drive(&mut drive, flip)?;

            // The estimator returns nanoseconds. Play the nearest whole timestep
            // and pass that actual wait to the next update.
            let cycles = (next_wait.clone() * cycles_per_us)
                .floor_div(1000)
                .cast(NumericType::I64);
            let wait = ((cycles + step / 2).floor_div(step) * step).cast(NumericType::F64);
            builder.variable_wait(&mut drive, wait.clone(), low, Some(high))?;
            wait_ns = wait * 1000.0 / cycles_per_us as f64;
        }
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.readout(&mut readout, probe)?;
        Ok(())
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn decode(values: &[Value]) -> Result<Vec<Value>, Error> {
    let [Value::U8(syndrome)] = values else {
        return Err(Error::InvalidSimulationInput(
            "expected a syndrome bit".into(),
        ));
    };
    Ok(vec![Value::U8(vec![u8::from(syndrome[0] != 0)])])
}

fn update_t1(values: &[Value]) -> Result<Vec<Value>, Error> {
    let [
        Value::U8(survived),
        Value::F64(alpha),
        Value::F64(beta),
        Value::F64(last_wait),
    ] = values
    else {
        return Err(Error::InvalidSimulationInput(
            "expected a bit and three numbers".into(),
        ));
    };
    let mut alpha = alpha[0];
    let mut beta = beta[0];
    if survived[0] == 0 {
        alpha += 1.0;
    } else {
        beta += last_wait[0];
    }
    let next_wait_ns = (beta / alpha).clamp(WAIT_BOUNDS_NS[0], WAIT_BOUNDS_NS[1]);
    Ok(vec![
        Value::F64(vec![alpha]),
        Value::F64(vec![beta]),
        Value::F64(vec![next_wait_ns]),
    ])
}

#[derive(Deserialize)]
struct EmulatorArtifact {
    format: String,
    clock_ghz: f64,
    events: Vec<serde_json::Value>,
    segments: Vec<serde_json::Value>,
    calls: Vec<ControllerCall>,
    manifest: CallManifest,
}

fn print_report(artifact: &EmulatorArtifact) {
    println!(
        "  {:<13} {:>10} {:>9} {:>9} {:>9}",
        "function", "link", "issue ns", "ready ns", "slack ns"
    );
    for call in &artifact.calls {
        let issue = call.submit_cycles.expect("placed submission") as f64 / artifact.clock_ghz;
        let due = call.due_cycles.expect("bounded reply");
        let slack = call
            .first_use_cycles
            .map(|used| (used - due) as f64 / artifact.clock_ghz);
        let slack = slack.map_or_else(|| "-".into(), |slack| format!("{slack:.1}"));
        println!(
            "  {:<13} {:>10} {:>9.1} {:>9.1} {:>9}",
            call.function,
            call.link_name.as_deref().unwrap_or("-"),
            issue,
            due as f64 / artifact.clock_ghz,
            slack
        );
    }
}

fn print_artifact(artifact: &EmulatorArtifact, size: usize) {
    println!(
        "  {}: events {}, segments {}, calls {} ({} bytes)",
        artifact.format,
        artifact.events.len(),
        artifact.segments.len(),
        artifact.calls.len(),
        size
    );
    for decl in &artifact.manifest.functions {
        println!(
            "    {}: dispatch key 0x{:08x} on {}, request {} B, answer {} B",
            decl.name,
            decl.dispatch_key,
            decl.link_name.as_deref().unwrap_or("-"),
            decl.request_bytes,
            decl.answer_bytes
        );
    }
}

fn main() -> ExampleResult {
    let target = Target::from_json(include_str!("targets/classical_calls.json"))?;
    let export = ExportOptions::new(SYSTEM, &target);
    let decoded = decoded_feed_forward(&target)?;
    let tracker = track_t1(&target)?;
    let decoded_bytes = decoded.export_emulator(&export, None)?;
    let tracker_bytes = tracker.export_emulator(&export, None)?;
    #[cfg(test)]
    {
        let decoder_reference =
            include_str!("../../tests/parity/classical_calls_example_decoder.json");
        let tracker_reference =
            include_str!("../../tests/parity/classical_calls_example_tracker.json");
        assert_eq!(decoded_bytes, decoder_reference.trim_end().as_bytes());
        assert_eq!(tracker_bytes, tracker_reference.trim_end().as_bytes());
    }
    let decoded_artifact: EmulatorArtifact = serde_json::from_slice(&decoded_bytes)?;
    let tracker_artifact: EmulatorArtifact = serde_json::from_slice(&tracker_bytes)?;
    assert_eq!(
        (decoded_artifact.events.len(), decoded_artifact.calls.len()),
        (5, 1)
    );
    assert_eq!(
        (tracker_artifact.events.len(), tracker_artifact.calls.len()),
        (21, 3)
    );

    let simulation = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[-2e8],
        t1_ns: &[10_000.0],
        ..CpuProgramOptions::default()
    };
    let decoder = [ClassicalHandler {
        function: DECODE,
        handle: &decode,
    }];
    println!("=== 1. Decoding with feed-forward ===");
    print_report(&decoded_artifact);
    let result = simulate(
        &decoded,
        &SimOptions {
            program: simulation,
            initial_state_vector: Some(&[
                Complex64::new(FRAC_1_SQRT_2, 0.0),
                Complex64::new(FRAC_1_SQRT_2, 0.0),
                Complex64::default(),
            ]),
            dt_ns: Some(0.25),
            latency_branching: true,
            handlers: &decoder,
            ..SimOptions::default()
        },
    )?;
    let in_time: f64 = result
        .branches
        .iter()
        .filter(|branch| branch.calls[0].in_time)
        .map(|branch| branch.probability)
        .sum();
    let ground = result
        .level_population(0, 0)
        .expect("ground state population");
    assert!((in_time - 5.0 / 6.0).abs() < 1e-10);
    assert!((ground - 0.835_334_449_3).abs() < 1e-5);
    println!("  answer in time with p = {in_time:.3}");
    println!("  final |0> population: {ground:.4}");

    println!("\n=== 2. Adaptive T1 tracking (3 rounds, true T1 = 10 us) ===");
    print_report(&tracker_artifact);
    let segments: Vec<_> = tracker
        .segments()?
        .into_iter()
        .map(|part| part.opened_by)
        .collect();
    assert_eq!(segments, ["start", "wait", "wait", "wait"]);
    println!("  {} segments, opened by: {segments:?}", segments.len());
    let result = simulate(
        &tracker,
        &SimOptions {
            program: simulation,
            handlers: &[ClassicalHandler {
                function: UPDATE_T1,
                handle: &update_t1,
            }],
            dt_ns: Some(0.25),
            ..SimOptions::default()
        },
    )?;
    assert_eq!(result.branches.len(), 81);
    println!("  {} measurement branches", result.branches.len());
    let likeliest = result
        .branches
        .iter()
        .max_by(|left, right| left.probability.total_cmp(&right.probability))
        .expect("at least one measurement path");
    assert_eq!(likeliest.levels, [1, 0, 1, 0]);
    assert!((likeliest.probability - 0.120_376_038_7).abs() < 1e-5);
    println!(
        "  most likely path {:?} (p = {:.3}):",
        likeliest.levels, likeliest.probability
    );
    let estimate = |answer: &[Value]| {
        let [Value::F64(alpha), Value::F64(beta), Value::F64(wait_ns)] = answer else {
            unreachable!("the estimator returns three numbers");
        };
        (beta[0] / alpha[0] / 1000.0, wait_ns[0] / 1000.0)
    };
    let estimates: Vec<_> = likeliest
        .calls
        .iter()
        .map(|call| estimate(&call.answer))
        .collect();
    assert_eq!(estimates, [(10.0, 10.0), (5.0, 5.0), (7.5, 7.5)]);
    for (t1, next_wait) in estimates {
        println!("    T1 estimate {t1:5.2} us, next wait {next_wait:5.2} us");
    }
    let mean_t1: f64 = result
        .branches
        .iter()
        .map(|branch| {
            let (t1, _) = estimate(&branch.calls.last().expect("three updates").answer);
            branch.probability * t1
        })
        .sum();
    assert!((mean_t1 - 6.830_100_099).abs() < 1e-4);
    println!("  T1 estimate after {ROUNDS} rounds, averaged over branches: {mean_t1:.2} us");

    println!("\n=== 3. Emulation artifact and call manifest ===");
    print_artifact(&decoded_artifact, decoded_bytes.len());
    print_artifact(&tracker_artifact, tracker_bytes.len());
    let run = emulate(
        &decoded,
        &EmulationOptions {
            shots_count: 200,
            handlers: &decoder,
            transport: Transport {
                fixed_ns: 1_500.0,
                jitter_ns: 300.0,
                ..Transport::default()
            },
            service_time: ServiceTime::None,
            seed: Some(1),
            ..EmulationOptions::default()
        },
    )?;
    assert_eq!(run.calls.len(), 200);
    assert!(run.calls.iter().all(|shot| {
        let [call] = shot.as_slice() else {
            return false;
        };
        call.waited
            && call.budget_ns == 4_102.5
            && call.in_time == (call.latency_ns <= call.budget_ns)
    }));
    println!(
        "  emulated 200 shots: {:.1}% of answers late",
        100.0 * run.late_fraction()
    );
    Ok(())
}
