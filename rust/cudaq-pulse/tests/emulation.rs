// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::PI, slice::Iter};

use cudaq_pulse::{
    BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Condition, Error, ErrorKind, Kernel, LatencyMode, NS, Scheduled, Target,
    classical::emulation::{
        EmulationOptions, EmulationRandom, InProcess, LinkSelector, ServiceTime, Transport,
        emulate, emulate_with,
    },
    classical::qec::{self, DecoderEndpoint},
    compile,
    simulation::{ClassicalHandler, Measurement},
    wire::Value,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    blocking: Vec<BlockingOracle>,
    decoder: Oracle,
    wait: Oracle,
}

#[derive(Deserialize)]
struct BlockingOracle {
    fixed_ns: f64,
    outcomes: Vec<i64>,
    calls: Vec<Trace>,
    end_ns: f64,
    late_fraction: f64,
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

#[test]
fn blocking_replies_and_discarded_answers_match_python() {
    let reference = oracle();
    let target = Target::from_json(reference.decoder.target.to_string()).unwrap();
    let mut decide = ClassicalFunction::new("decide__1", 200.0);
    decide.mode = LatencyMode::Blocking;
    decide.args = vec![ClassicalType::Bits(1)];
    decide.results = vec![ClassicalType::Bits(1)];
    let mut log = ClassicalFunction::new("log__1", 200.0);
    log.link = 1;
    log.args.clone_from(&decide.args);
    log.results.clone_from(&decide.results);
    let kernel = Kernel::new("blocking_reply", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(300, 0.05)?;
        let measured = builder.readout(&mut readout, probe)?;
        let args = [ClassicalArgument::Measurements(&[measured])];
        builder.submit_classical(&log, &args)?;
        let mut pending = builder.submit_classical(&decide, &args)?;
        let reply = builder.wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Bit(flip)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected one answer bit"));
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let pulse = builder.square(40, 0.1)?;
        builder.if_(*flip, |builder, apply| {
            if apply {
                builder.drive(&mut drive, pulse)?;
            }
            Ok(())
        })?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let measured = builder.readout(&mut readout, probe)?;
        let mut pending =
            builder.submit_classical(&log, &[ClassicalArgument::Measurements(&[measured])])?;
        builder.wait_classical(&mut pending, None)?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let echo = |inputs: &[Value]| Ok(inputs.to_vec());
    let mut channel = InProcess::new(&[
        ClassicalHandler {
            function: "decide__1",
            handle: &echo,
        },
        ClassicalHandler {
            function: "log__1",
            handle: &echo,
        },
    ])
    .unwrap();
    for expected in &reference.blocking {
        let transport = Transport {
            fixed_ns: expected.fixed_ns,
            ..Transport::default()
        };
        let logger = Transport {
            fixed_ns: 120.0,
            ..Transport::default()
        };
        let options = EmulationOptions {
            link_transports: &[
                (LinkSelector::Name("gpu"), transport),
                (LinkSelector::Name("controller"), logger),
            ],
            service_time: ServiceTime::None,
            ..EmulationOptions::default()
        };
        let mut replay = Replay {
            levels: expected.outcomes.iter(),
            jitters: [].iter(),
        };
        let result = emulate_with(&program, &options, &mut channel, &mut replay).unwrap();
        assert_eq!(result.outcomes, std::slice::from_ref(&expected.outcomes));
        assert_eq!(result.ends_ns, [expected.end_ns]);
        assert_eq!(result.late_fraction(), expected.late_fraction);
        assert_eq!(result.calls[0].len(), expected.calls.len());
        for (index, (actual, expected)) in result.calls[0].iter().zip(&expected.calls).enumerate() {
            assert_eq!(actual.waited, index != 0);
            assert_eq!(actual.function, expected.function);
            assert_eq!(actual.in_time, expected.in_time);
            assert_eq!(actual.submit_ns, expected.submit_ns);
            assert_eq!(actual.budget_ns, expected.budget_ns);
            assert_eq!(actual.latency_ns, expected.latency_ns);
            assert_eq!(actual.answer, [Value::U8(vec![1])]);
        }
    }
}

#[test]
fn decoder_not_ready_uses_timeout_and_requires_one_for_an_answer() {
    let target = Target::from_json(oracle().wait.target.to_string()).unwrap();
    let not_ready = |_: &[Value]| Err(Error::ClassicalNotReady);
    let options = EmulationOptions {
        handlers: &[ClassicalHandler {
            function: "get_corrections__0_1",
            handle: &not_ready,
        }],
        service_time: ServiceTime::None,
        seed: Some(1),
        ..EmulationOptions::default()
    };
    for timeout in [Some(20.0), None] {
        let kernel = Kernel::new("not_ready", &target, |builder| {
            let qudit = builder.qudit(0)?;
            let mut readout = builder.readout_line(&qudit)?;
            let pulse = builder.square(40, 0.05)?;
            let endpoint = DecoderEndpoint::new(0, 0)?;
            let mut call = qec::get_corrections(builder, endpoint, 1, false, 100.0)?;
            let reply = builder.wait_classical(&mut call, timeout)?;
            if let Some(in_time) = reply.in_time {
                builder.if_(in_time, |builder, ready| {
                    if ready {
                        builder.readout(&mut readout, pulse)?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
        .unwrap();
        let program = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let result = emulate(&program, &options);
        if timeout.is_some() {
            let result = result.unwrap();
            assert!(result.outcomes[0].is_empty());
            assert_eq!(result.late_fraction(), 1.0);
            let call = &result.calls[0][0];
            assert!(call.answer.is_empty());
            assert!(!call.in_time);
        } else {
            let error = result.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(error.to_string().contains("NOT_READY and has no timeout"));
        }
    }
}

#[test]
#[ignore = "requires permission to bind a UDP loopback socket"]
fn udp_replies_use_the_service_time_footer_and_ignore_padding() {
    use std::{net::UdpSocket, thread, time::Duration};

    use cudaq_pulse::{
        classical::emulation::UdpChannel,
        wire::{Request, Response},
    };

    let server = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = server.local_addr().unwrap();
    server
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let service = thread::spawn(move || {
        let mut buffer = [0; 128];
        let (len, peer) = server.recv_from(&mut buffer).unwrap();
        let packet = Request::decode(&buffer[..len], None).unwrap();
        assert_eq!(packet.request_id, 0);
        assert_eq!(packet.payload, &[1]);
        let mut answer = Response {
            status: 0,
            request_id: packet.request_id,
            timestamp: packet.timestamp,
            payload: packet.payload,
        }
        .encode()
        .unwrap();
        answer.extend_from_slice(&0x4355_5154u32.to_le_bytes());
        answer.extend_from_slice(&25u64.to_le_bytes());
        answer.resize(128, 0);
        server.send_to(&answer, peer).unwrap();
    });

    let program = decoded_feed_forward(&oracle().decoder);
    let options = EmulationOptions {
        transport: Transport {
            fixed_ns: 3.0,
            bytes_per_ns: 1.0,
            ..Transport::default()
        },
        ..EmulationOptions::default()
    };
    let mut channel = UdpChannel::connect(address, 128, Duration::from_secs(2)).unwrap();
    let mut replay = Replay {
        levels: [1].iter(),
        jitters: [].iter(),
    };
    let result = emulate_with(&program, &options, &mut channel, &mut replay).unwrap();
    service.join().unwrap();
    let [call] = &result.calls[0][..] else {
        panic!("expected one decoder call");
    };
    assert_eq!(call.latency_ns, 81.0);
    assert_eq!(call.answer, [Value::U8(vec![1])]);
}
