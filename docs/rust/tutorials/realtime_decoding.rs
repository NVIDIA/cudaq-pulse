// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::Cell, collections::BTreeMap};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalReply,
    ClassicalType, CompileOptions, Cond, DriveLine, Error, Gate, Kernel, KernelBuilder,
    Measurement, NS, Scheduled, Target,
    classical::{
        emulation::{EmulationOptions, EmulationRandom, InProcess, ServiceTime, emulate_with},
        qec::{self, DecoderEndpoint},
    },
    compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{
        ClassicalHandler, CpuProgramOptions, Measurement as Readout, SimOptions, SimulationResult,
        simulate,
    },
    system::{Coupling, QuantumSystem},
    wire::Value,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;
use serde_json::json;

const CHAIN: [i64; 5] = [0, 3, 1, 4, 2];
const MODES: [i64; 5] = [0, 1, 2, 3, 4];

#[derive(Deserialize)]
struct Reference {
    timing: [i64; 3],
    frame_hz: [f64; 5],
    drive_scale: [f64; 5],
    late: [Summary; 4],
    in_time: Summary,
}

#[derive(Deserialize)]
struct Summary {
    syndrome: [i64; 2],
    probability: f64,
    decoder_used: f64,
    restored: f64,
}

// [docs:lookup]
fn lookup([s0, s1]: [u8; 2]) -> [u8; 3] {
    [s0 & (1 - s1), s0 & s1, s1 & (1 - s0)]
}

fn decode_payload(args: &[Value]) -> Result<Vec<Value>, Error> {
    let [Value::U8(bits)] = args else {
        return Err(Error::InvalidWireInput("expected a packed syndrome"));
    };
    let [s0, s1] = bits.as_slice() else {
        return Err(Error::InvalidWireInput("expected two syndrome bits"));
    };
    Ok(vec![Value::U8(lookup([*s0, *s1]).to_vec())])
}
// [/docs:lookup]

// [docs:declare]
fn decoder(nominal_ns: f64, maximum_ns: f64) -> ClassicalFunction {
    let mut decode = ClassicalFunction::new("lookup__2_3", maximum_ns);
    decode.link = 0; // gpu
    decode.nominal_ns = nominal_ns;
    decode.args = vec![ClassicalType::Bits(2)];
    decode.results = vec![ClassicalType::Bits(3)];
    decode
}
// [/docs:declare]

// [docs:chain]
fn repetition_chain() -> ExampleResult<QuantumSystem> {
    let qudits: Vec<_> = CHAIN
        .iter()
        .enumerate()
        .map(|(position, &index)| {
            json!({
                "index": index,
                "frequency_hz": 5.0e9 + position as f64 * 50e6,
                "t1_us": 60.0,
                "t2_star_us": 40.0,
                "anharmonicity_hz": -330e6,
                "calibrations": [{"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0}],
            })
        })
        .collect();
    let couplings: Vec<_> = CHAIN
        .windows(2)
        .map(|pair| json!({"qudits": pair, "strength_hz": 4.0e6}))
        .collect();
    Ok(QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "repetition_chain",
        "model": {"kind": "transmon"},
        "qudits": qudits,
        "couplings": couplings,
        "control_system": {"links": {"gpu": {"feedback_ns": 50}}},
    }))?)
}
// [/docs:chain]

// [docs:extract]
fn extract(
    builder: &mut KernelBuilder<'_>,
    drives: &mut [DriveLine; 3],
    ancillas: &[DriveLine; 2],
) -> BuildResult<()> {
    let cross = builder.gaussian_square(
        NS.checked_scale(190.0)?,
        0.12,
        NS.checked_scale(10.0)?,
        NS.checked_scale(150.0)?,
    )?;
    for step in 0..2 {
        for (check, ancilla) in ancillas.iter().enumerate() {
            builder.drive_with_tone(&mut drives[check + step], cross, ancilla.tone())?;
        }
        let [left, middle, right] = drives;
        builder.sync(&mut [left.into(), middle.into(), right.into()])?;
    }
    Ok(())
}
// [/docs:extract]

// [docs:deadline]
fn apply_corrections(
    builder: &mut KernelBuilder<'_>,
    drives: &mut [DriveLine; 3],
    syndrome: [Measurement; 2],
    reply: ClassicalReply,
) -> BuildResult<()> {
    let (
        Some(in_time),
        [
            ClassicalAnswer::Bit(a),
            ClassicalAnswer::Bit(b),
            ClassicalAnswer::Bit(c),
        ],
    ) = (reply.in_time, reply.answers.as_slice())
    else {
        return Err(BuildError::InvalidInput(
            "expected a timeout flag and three correction bits",
        ));
    };
    let [s0, s1] = syndrome.map(Cond::from);
    let table = [s0.clone() & !s1.clone(), s0.clone() & s1.clone(), s1 & !s0];
    let ready = Cond::from(in_time);
    for ((line, answer), fallback) in drives.iter_mut().zip([*a, *b, *c]).zip(table) {
        let flip = (ready.clone() & answer) | (!ready.clone() & fallback);
        let x = line.calibration(builder, Gate::X, [0, 1])?;
        builder.if_cond(&flip, |builder, correct| {
            if correct {
                builder.drive_calibrated(line, x)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn recorded_round<'target>(
    target: &'target Target,
    error: Option<usize>,
    request: impl FnOnce(&mut KernelBuilder<'_>, [Measurement; 2]) -> BuildResult<ClassicalReply>,
) -> BuildResult<Kernel<'target>> {
    Kernel::new("qec_round", target, |builder| {
        let [d0, d1, d2, a0, a1] = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
            builder.qudit(4)?,
        ];
        let mut drives = [
            builder.drive_line(&d0)?,
            builder.drive_line(&d1)?,
            builder.drive_line(&d2)?,
        ];
        let ancillas = [builder.drive_line(&a0)?, builder.drive_line(&a1)?];
        let mut left = builder.readout_line(&a0)?;
        let mut right = builder.readout_line(&a1)?;
        if let Some(index) = error {
            let flip = drives[index].calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(&mut drives[index], flip)?;
        }
        extract(builder, &mut drives, &ancillas)?;
        builder.sync(&mut [
            (&mut drives[0]).into(),
            (&mut left).into(),
            (&mut right).into(),
        ])?;
        let pulse = builder.square(NS.checked_scale(400.0)?, 0.05)?;
        let syndrome = [
            builder.readout(&mut left, pulse)?,
            builder.readout(&mut right, pulse)?,
        ];
        let reply = request(builder, syndrome)?;
        apply_corrections(builder, &mut drives, syndrome, reply)
    })
}

fn round<'target>(
    target: &'target Target,
    decode: &ClassicalFunction,
    error: Option<usize>,
    deadline_ns: f64,
) -> BuildResult<Kernel<'target>> {
    recorded_round(target, error, |builder, syndrome| {
        let mut request =
            builder.submit_classical(decode, &[ClassicalArgument::Measurements(&syndrome)])?;
        builder.wait_classical(&mut request, Some(deadline_ns))
    })
}
// [/docs:deadline]

// [docs:simulate]
fn simulate_round(
    scheduled: &Scheduled,
    decode: &ClassicalFunction,
    couplings: &[Coupling],
    frequency_hz: &[f64],
    drive_scale: &[f64],
) -> ExampleResult<SimulationResult> {
    Ok(simulate(
        scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &MODES,
                level_counts: &[2; 5],
                qudit_frequency_hz: frequency_hz,
                drive_scale_rad_per_ns: drive_scale,
                t1_ns: &[60_000.0; 5],
                t2_ns: &[40_000.0; 5],
                anharmonicity_hz: &[-330e6; 5],
                couplings,
                ..CpuProgramOptions::default()
            },
            handlers: &[ClassicalHandler {
                function: &decode.name,
                handle: &decode_payload,
            }],
            dt_ns: Some(1.0),
            latency_branching: true,
            ..SimOptions::default()
        },
    )?)
}

fn summarize(result: &SimulationResult) -> Summary {
    let mut shares = BTreeMap::<[i64; 2], f64>::new();
    let mut decoder_used = 0.0;
    for branch in &result.branches {
        let pair = [branch.levels[0], branch.levels[1]];
        *shares.entry(pair).or_default() += branch.probability;
        if branch.calls.last().is_some_and(|call| call.in_time) {
            decoder_used += branch.probability;
        }
    }
    let (syndrome, probability) = shares
        .into_iter()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .expect("the round must report a syndrome");
    let dim = result.density.dimension();
    let restored = (0..dim)
        .step_by(8) // the three lowest bits are the data qubits
        .map(|index| result.density.density()[index * dim + index].real)
        .sum();
    Summary {
        syndrome,
        probability,
        decoder_used,
        restored,
    }
}
// [/docs:simulate]

fn compare(actual: &Summary, expected: &Summary) {
    assert_eq!(actual.syndrome, expected.syndrome);
    assert!((actual.decoder_used - expected.decoder_used).abs() < 1e-6);
    assert!((actual.probability - expected.probability).abs() < 3e-5);
    assert!((actual.restored - expected.restored).abs() < 3e-5);
}

fn report(used: f64, restored: f64) {
    println!("decoder's answer used: {used:.1}");
    let rounded = (restored * 1000.0).round() / 1000.0;
    println!("data back in 000:      {rounded}");
}

// [docs:server_requests]
fn server_round(target: &Target, endpoint: DecoderEndpoint) -> BuildResult<Kernel<'_>> {
    recorded_round(target, Some(1), |builder, syndrome| {
        qec::reset_decoder(builder, endpoint)?;
        qec::enqueue_syndromes(builder, endpoint, &syndrome, 0)?;
        let mut request = qec::get_corrections(builder, endpoint, 3, true, 500.0)?;
        builder.wait_classical(&mut request, Some(1000.0))
    })
}
// [/docs:server_requests]

struct FlippedMiddle;

impl EmulationRandom for FlippedMiddle {
    fn outcome(&mut self, _measurement: &Readout) -> Result<i64, Error> {
        Ok(1)
    }

    fn exponential(&mut self, _mean_ns: f64) -> Result<f64, Error> {
        Err(Error::InvalidSimulationInput(
            "this run has no jitter".into(),
        ))
    }
}

fn server_example(target: &Target) -> ExampleResult {
    let kernel = server_round(target, DecoderEndpoint::new(0, 0)?)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let held = Cell::new(None);
    let reset = |_: &[Value]| {
        held.set(None);
        Ok(Vec::new())
    };
    let enqueue = |args: &[Value]| {
        let [_, _, _, Value::I64(width), Value::U8(bits)] = args else {
            return Err(Error::InvalidWireInput(
                "expected a decoder enqueue payload",
            ));
        };
        if width != &[2] || bits.len() != 2 {
            return Err(Error::InvalidWireInput("expected a distance-3 syndrome"));
        }
        held.set(Some([bits[0], bits[1]]));
        Ok(Vec::new())
    };
    let corrections = |_: &[Value]| {
        let syndrome = held.take().ok_or(Error::ClassicalNotReady)?;
        Ok(vec![Value::U8(lookup(syndrome).to_vec())])
    };

    docs_snippets::region("server_emulation"); // docs:hide
    // [docs:server_emulation]
    let mut channel = InProcess::new(&[
        ClassicalHandler {
            function: "reset_decoder__0",
            handle: &reset,
        },
        ClassicalHandler {
            function: "enqueue_syndromes__0_2",
            handle: &enqueue,
        },
        ClassicalHandler {
            function: "get_corrections__0_3",
            handle: &corrections,
        },
    ])?;
    let run = emulate_with(
        &scheduled,
        &EmulationOptions {
            service_time: ServiceTime::None,
            ..EmulationOptions::default()
        },
        &mut channel,
        &mut FlippedMiddle,
    )?;
    let calls = &run.calls[0];
    println!("syndrome: {:?}", run.outcomes[0]);
    println!("answer:   {:?}", calls[2].answer[0]);
    // [/docs:server_emulation]
    assert_eq!(run.outcomes[0], [1, 1]);
    assert_eq!(calls.len(), 3);
    assert!(!calls[0].waited && !calls[1].waited && calls[2].waited);
    assert_eq!(calls[2].answer, [Value::U8(vec![0, 1, 0])]);
    assert!(calls[2].in_time);
    Ok(())
}

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/realtime_decoding.json"))?;
    docs_snippets::region("lookup");
    docs_snippets::region("declare");
    docs_snippets::region("chain");
    docs_snippets::region("extract");
    docs_snippets::region("deadline");
    let system = repetition_chain()?;
    let target = system.target()?;
    let couplings: Vec<_> = CHAIN
        .windows(2)
        .map(|pair| Coupling {
            qudits: [pair[0], pair[1]],
            strength_hz: Some(4.0e6),
            calibrations: Vec::new(),
        })
        .collect();
    let decode = decoder(62_000.0, 75_000.0);

    // [docs:compile]
    docs_snippets::region("compile"); // docs:hide
    let compile_options = CompileOptions::default();
    let scheduled =
        compile(&round(&target, &decode, None, 80_000.0)?, &compile_options)?.lower(&[])?;
    // [/docs:compile]

    // [docs:timing]
    docs_snippets::region("timing"); // docs:hide
    let bytes = scheduled.export_v2(&ExportOptions::new(system.name(), &target))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    let call = &program.calls[0];
    let sent = call.submit_cycles.ok_or("missing submit time")?;
    let sending = call
        .submit_duration_cycles
        .ok_or("missing submit duration")?;
    let due = call.due_cycles.ok_or("missing due time")?;
    let clock = target.clock_ghz();
    println!(
        "syndrome sent at {:.1} ns, for {:.1} ns",
        sent as f64 / clock,
        sending as f64 / clock
    );
    println!("answer due at {:.1} ns", due as f64 / clock);
    // [/docs:timing]
    assert_eq!([sent, sending, due], reference.timing);

    let frequencies = system.qudit_freq();
    let scales = [1.0; 5];
    assert_eq!(system.layout(), MODES);
    assert_eq!(frequencies, reference.frame_hz);
    assert_eq!(scales, reference.drive_scale);
    docs_snippets::region("simulate");

    // [docs:fallback]
    docs_snippets::region("fallback"); // docs:hide
    println!("flipped  syndrome  share of shots  data back in 000");
    let errors = [None, Some(0), Some(1), Some(2)];
    let mut restored = 0.0;
    let mut used = 0.0;
    for (error, oracle) in errors.into_iter().zip(&reference.late) {
        let kernel = round(&target, &decode, error, 1000.0)?;
        let scheduled = compile(&kernel, &compile_options)?.lower(&[])?;
        let result = simulate_round(&scheduled, &decode, &couplings, &frequencies, &scales)?;
        let summary = summarize(&result);
        let [s0, s1] = summary.syndrome;
        let flipped = error.map_or_else(|| "none".to_owned(), |qubit| format!("data {qubit}"));
        println!(
            "{flipped:7}  ({s0}, {s1})    {:.3}           {:.3}",
            summary.probability, summary.restored
        );
        restored += summary.restored;
        used += summary.decoder_used;
        compare(&summary, oracle); // docs:hide
    }
    // [/docs:fallback]

    // [docs:summary]
    docs_snippets::region("summary"); // docs:hide
    report(used / 4.0, restored / 4.0);
    // [/docs:summary]

    // [docs:fast]
    docs_snippets::region("fast"); // docs:hide
    let fast = decoder(500.0, 500.0);
    let scheduled =
        compile(&round(&target, &fast, Some(1), 1000.0)?, &compile_options)?.lower(&[])?;
    let result = simulate_round(&scheduled, &fast, &couplings, &frequencies, &scales)?;
    let summary = summarize(&result);
    report(summary.decoder_used, summary.restored);
    // [/docs:fast]
    compare(&summary, &reference.in_time);

    docs_snippets::region("server_requests");
    server_example(&target)
}
