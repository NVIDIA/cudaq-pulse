// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::PI, slice::Iter};

use cudaq_pulse::{
    BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Condition, Error, Kernel, NS, Scheduled, Target,
    classical::emulation::{
        EmulationOptions, EmulationRandom, InProcess, LinkSelector, ServiceTime, Transport,
        emulate, emulate_with,
    },
    compile,
    simulation::{ClassicalHandler, Measurement},
    wire::Value,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    decoder: Oracle,
    wait: Oracle,
}

#[derive(Deserialize)]
struct Oracle {
    target: serde_json::Value,
    shots_count: usize,
    levels: Vec<i64>,
    jitters: Vec<f64>,
    outcomes: Vec<Vec<i64>>,
    calls: Vec<Vec<Trace>>,
    ends_ns: Vec<f64>,
    late_fraction: f64,
}

#[derive(Deserialize)]
struct Trace {
    function: String,
    submit_ns: f64,
    latency_ns: f64,
    budget_ns: f64,
    in_time: bool,
    inputs: Vec<Vec<u8>>,
    answer: f64,
}

struct Replay<'a> {
    levels: Iter<'a, i64>,
    jitters: Iter<'a, f64>,
}

impl EmulationRandom for Replay<'_> {
    fn outcome(&mut self, _measurement: &Measurement) -> Result<i64, Error> {
        Ok(*self.levels.next().expect("unexpected measurement"))
    }

    fn exponential(&mut self, mean_ns: f64) -> Result<f64, Error> {
        assert_eq!(mean_ns, 300.0);
        Ok(*self.jitters.next().expect("unexpected jitter draw"))
    }
}

fn oracle() -> Reference {
    serde_json::from_str(include_str!("../../../tests/parity/emulation_runs.json")).unwrap()
}

fn decoded_feed_forward(reference: &Oracle) -> Scheduled {
    let target = Target::from_json(reference.target.to_string()).unwrap();
    let links = reference.target["control_system"]["links"]
        .as_array()
        .unwrap();
    let mut decode = ClassicalFunction::new("decode__1", 4500.0);
    decode.minimum_ns = 3000.0;
    decode.nominal_ns = 3500.0;
    decode.link = links.iter().find(|link| link["name"] == "gpu").unwrap()["id"]
        .as_u64()
        .unwrap() as u32;
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    let program = Kernel::new("decoded_feed_forward", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = builder.readout(&mut readout, probe)?;
        let mut submitted = builder
            .submit_classical(&decode, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = builder.wait_classical(&mut submitted, Some(4000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(correction)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "expected a correction and a timeout flag",
            ));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let flip = builder.square(NS.checked_scale(20.0)?, PI / 20.0)?;
        builder.if_(in_time, |builder, arrived| {
            let condition: Condition = if arrived {
                (*correction).into()
            } else {
                measurement.into()
            };
            builder.if_(condition, |builder, correct| {
                if correct {
                    builder.drive(&mut drive, flip)?;
                }
                Ok(())
            })
        })
    })
    .unwrap();
    compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn bounded_wait(reference: &Oracle) -> Scheduled {
    let target = Target::from_json(reference.target.to_string()).unwrap();
    let mut gap = ClassicalFunction::new("gap__1", 20.0);
    gap.args = vec![ClassicalType::Bits(1)];
    gap.results = vec![ClassicalType::F64];
    let program = Kernel::new("bounded_wait", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let readout_pulse = builder.square(40, 0.05)?;
        let measurement = builder.readout(&mut readout, readout_pulse)?;
        let mut submitted =
            builder.submit_classical(&gap, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = builder.wait_classical(&mut submitted, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a wait length"));
        };
        let wave = builder.square(20, 0.2)?;
        builder.drive(&mut drive, wave)?;
        builder.variable_wait(&mut drive, cycles.clone(), 0, Some(200))?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.readout(&mut readout, readout_pulse)?;
        Ok(())
    })
    .unwrap();
    compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn check(
    reference: &Oracle,
    program: &Scheduled,
    options: &EmulationOptions<'_>,
    answer: impl Fn(f64) -> Value,
) {
    let mut replay = Replay {
        levels: reference.levels.iter(),
        jitters: reference.jitters.iter(),
    };
    let mut channel = InProcess::new(options.handlers).unwrap();
    let result = emulate_with(program, options, &mut channel, &mut replay).unwrap();
    assert_eq!(replay.levels.len(), 0);
    assert_eq!(replay.jitters.len(), 0);
    assert_eq!(result.outcomes, reference.outcomes);
    assert_eq!(result.ends_ns, reference.ends_ns);
    assert_eq!(result.late_fraction(), reference.late_fraction);
    assert_eq!(result.calls.len(), reference.calls.len());
    assert!(result.calls_per_second().is_finite());
    for (actual, expected) in result.calls.iter().zip(&reference.calls) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.function, expected.function);
            assert_eq!(actual.submit_ns, expected.submit_ns);
            assert_eq!(actual.latency_ns, expected.latency_ns);
            assert_eq!(actual.budget_ns, expected.budget_ns);
            assert_eq!(actual.in_time, expected.in_time);
            assert_eq!(
                actual.inputs,
                expected
                    .inputs
                    .iter()
                    .cloned()
                    .map(Value::U8)
                    .collect::<Vec<_>>()
            );
            assert_eq!(actual.answer, [answer(expected.answer)]);
            assert!(actual.waited);
        }
    }
}

#[test]
fn decoder_emulation_matches_two_hundred_python_shots() {
    let reference = &oracle().decoder;
    let program = decoded_feed_forward(reference);
    let decode = |inputs: &[Value]| Ok(inputs.to_vec());
    let options = EmulationOptions {
        shots_count: reference.shots_count,
        handlers: &[ClassicalHandler {
            function: "decode__1",
            handle: &decode,
        }],
        transport: Transport {
            fixed_ns: 1500.0,
            jitter_ns: 300.0,
            ..Transport::default()
        },
        service_time: ServiceTime::None,
        ..EmulationOptions::default()
    };
    check(reference, &program, &options, |answer| {
        Value::U8(vec![answer as u8])
    });
    let options = EmulationOptions {
        seed: Some(1),
        shots_count: 4,
        ..options
    };
    let first = emulate(&program, &options).unwrap();
    let second = emulate(&program, &options).unwrap();
    assert_eq!(first.outcomes, second.outcomes);
    assert_eq!(first.calls, second.calls);
}

#[test]
fn bounded_reply_moves_the_rest_of_the_shot_as_in_python() {
    let reference = &oracle().wait;
    let program = bounded_wait(reference);
    let gap = |inputs: &[Value]| {
        let [Value::U8(bits)] = inputs else {
            return Err(Error::InvalidWireInput("expected the measured bit"));
        };
        Ok(vec![Value::F64(vec![f64::from(bits[0]) * 100.0])])
    };
    let ignored = Transport {
        fixed_ns: 100.0,
        ..Transport::default()
    };
    let transport = Transport {
        fixed_ns: 2.0,
        bytes_per_ns: 10.0,
        ..Transport::default()
    };
    let options = EmulationOptions {
        shots_count: reference.shots_count,
        handlers: &[ClassicalHandler {
            function: "gap__1",
            handle: &gap,
        }],
        transport: ignored,
        link_transports: &[
            (LinkSelector::Name("decoder"), ignored),
            (LinkSelector::Id(0), transport),
        ],
        service_time: ServiceTime::None,
        ..EmulationOptions::default()
    };
    check(reference, &program, &options, |answer| {
        Value::F64(vec![answer])
    });
}
