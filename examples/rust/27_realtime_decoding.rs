// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run a distance-3 repetition-code round with a classical decoding deadline.

use std::{env, fmt, str::Lines, time::Duration};

// [docs:qec_udp_client]
use cudaq_pulse::classical::emulation::UdpChannel;
// [/docs:qec_udp_client]

use cudaq_pulse::{
    CompileOptions, Error, Kernel, Scheduled,
    classical::{
        emulation::{
            Channel, EmulationOptions, EmulationRandom, InProcess, ServiceTime, emulate_with,
        },
        qec::DecoderEndpoint,
    },
    compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{ClassicalHandler, ClassicalHandlerWithHistory, Measurement},
    wire::Value,
};
use cudaq_pulse_examples::{
    ExampleResult,
    repetition_decoding::{
        RepetitionDecoder, corrections_from_branch, exchange_couplings, lookup, qec_round,
        read_syndrome_round, repetition_chain, server_round, simulate_chain, summarize,
    },
};

const ERRORS: [Option<usize>; 4] = [None, Some(0), Some(1), Some(2)];
const SYNDROMES: [[u8; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

// [docs:qec_decoder_config]
const DECODER_CONFIG: &str = r#"
decoders:
  - id: 0
    type: nv-qldpc-decoder
    block_size: 3
    syndrome_size: 2
    H_sparse: [0, 1, -1, 1, 2, -1]
    O_sparse: [0, -1, 1, -1, 2, -1]
    D_sparse: [0, -1, 1, -1]
    decoder_custom_args:
      error_rate_vec: [0.1, 0.1, 0.1]
      use_sparsity: true
      max_iterations: 50
      use_osd: true
      osd_method: 3
      osd_order: 7
"#;
// [/docs:qec_decoder_config]

fn report(expected: &mut Lines<'_>, message: impl fmt::Display) {
    let message = message.to_string();
    assert_eq!(Some(message.as_str()), expected.next());
    println!("{message}");
}

fn lower(kernel: &Kernel<'_>) -> ExampleResult<Scheduled> {
    Ok(compile(kernel, &CompileOptions::default())?.lower(&[])?)
}

#[derive(Default)]
struct SyndromeSource {
    draws: usize,
}

impl EmulationRandom for SyndromeSource {
    fn outcome(&mut self, measurement: &Measurement) -> Result<i64, Error> {
        let syndrome = SYNDROMES
            .get(self.draws / 2)
            .ok_or(Error::InvalidWireInput("unexpected syndrome readout"))?;
        self.draws += 1;
        match measurement.qudit {
            3 => Ok(i64::from(syndrome[0])),
            4 => Ok(i64::from(syndrome[1])),
            _ => Err(Error::InvalidWireInput("expected a syndrome ancilla")),
        }
    }

    fn exponential(&mut self, _mean_ns: f64) -> Result<f64, Error> {
        Err(Error::InvalidSimulationInput(
            "no transport jitter was configured".into(),
        ))
    }
}

fn host_query(
    program: &Scheduled,
    channel: &mut dyn Channel,
    expected: &mut Lines<'_>,
) -> ExampleResult {
    let run = emulate_with(
        program,
        &EmulationOptions {
            shots_count: SYNDROMES.len(),
            service_time: ServiceTime::None,
            ..EmulationOptions::default()
        },
        channel,
        &mut SyndromeSource::default(),
    )?;
    for ((syndrome, outcomes), calls) in SYNDROMES.into_iter().zip(&run.outcomes).zip(&run.calls) {
        assert_eq!(outcomes, &syndrome.map(i64::from));
        assert_eq!(calls.len(), 3);
        assert!(!calls[0].waited && !calls[1].waited && calls[2].waited);
        let [Value::U8(answer)] = calls[2].answer.as_slice() else {
            return Err("decoder must return three correction bits".into());
        };
        assert_eq!(answer, &lookup(syndrome));
        let [s0, s1] = syndrome;
        report(
            expected,
            format_args!("   syndrome ({s0}, {s1}) -> {answer:?}"),
        );
    }
    Ok(())
}

fn in_process_queries(program: &Scheduled, expected: &mut Lines<'_>) -> ExampleResult {
    let decoder = RepetitionDecoder::default();
    let reset = |arguments: &[Value]| decoder.reset(arguments);
    let enqueue = |arguments: &[Value]| decoder.enqueue(arguments);
    let corrections = |arguments: &[Value]| decoder.corrections(arguments);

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
    host_query(program, &mut channel, expected)
}

fn main() -> ExampleResult {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments.as_slice() == ["--decoder-config"] {
        print!("{DECODER_CONFIG}");
        return Ok(());
    }
    let (_, output) = include_str!("../../tests/parity/realtime_decoding_example.txt")
        .split_once("\n\n")
        .ok_or("missing Python oracle header")?;
    let mut expected = output.lines();
    let system = repetition_chain()?;
    let target = system.target()?;
    let endpoint = DecoderEndpoint::new(0, 0)?;
    let couplings = exchange_couplings();
    let frequencies = system.qudit_freq();
    let drive_scale = [1.0; 5];

    report(&mut expected, "1. Syndromes extracted with pulses");
    for (error, want) in ERRORS.into_iter().zip(SYNDROMES) {
        let scheduled = lower(&read_syndrome_round(&target, error, 0.0)?)?;
        let result = simulate_chain(&scheduled, &couplings, &frequencies, &drive_scale, &[], &[])?;
        let summary = summarize(&result);
        let [s0, s1] = summary.syndrome;
        let label = error.map_or_else(|| "none".to_owned(), |index| format!("data {index}"));
        report(
            &mut expected,
            format_args!(
                "   error on {label:6} -> syndrome ({s0}, {s1}) on {:.3} of shots",
                summary.probability
            ),
        );
        assert_eq!(summary.syndrome, want.map(i64::from));
        assert!(summary.probability > 0.9);
    }

    report(&mut expected, "2. Compile-time report, 80 us deadline");
    let scheduled = lower(&qec_round(
        &target, endpoint, None, 80_000.0, 62_000.0, 75_000.0,
    )?)?;
    let bytes = scheduled.export_v2(&ExportOptions::new(system.name(), &target))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    assert_eq!(program.calls.len(), 2);
    for call in &program.calls {
        let due_us =
            call.due_cycles.ok_or("missing decoder due time")? as f64 / target.clock_ghz() / 1000.0;
        let name = call.function.split("__").next().unwrap_or(&call.function);
        report(
            &mut expected,
            format_args!("   {name}: due at {due_us:.1} us"),
        );
    }

    report(&mut expected, "3. Decoder corrections, asked from the host");
    let probe = lower(&server_round(&target, endpoint)?)?;
    match &arguments[..] {
        [] => in_process_queries(&probe, &mut expected)?,
        [flag, address] if flag == "--decoder" => {
            let mut channel =
                UdpChannel::connect(address.parse()?, 65_536, Duration::from_secs(2))?;
            host_query(&probe, &mut channel, &mut expected)?;
        }
        _ => return Err("expected --decoder-config or --decoder IP:PORT".into()),
    }

    report(&mut expected, "4. Simulation, 1 us deadline");
    let enqueue = |_: &[Value]| Ok(Vec::new());
    let handlers = [ClassicalHandler {
        function: "enqueue_syndromes__0_2",
        handle: &enqueue,
    }];
    let history_handlers = [ClassicalHandlerWithHistory {
        function: "get_corrections__0_3",
        handle: &corrections_from_branch,
    }];
    let mut restored = Vec::new();
    for (nominal, maximum, label) in [
        (62_000.0, 75_000.0, "62/75 us budget (answers late)"),
        (500.0, 500.0, "500 ns budget (answers in time)"),
        (0.0, 0.0, "no correction"),
    ] {
        let mut used = 0.0;
        let mut ground = 0.0;
        for error in ERRORS {
            let (kernel, services, history) = if maximum > 0.0 {
                let kernel = qec_round(&target, endpoint, error, 1000.0, nominal, maximum)?;
                (kernel, handlers.as_slice(), history_handlers.as_slice())
            } else {
                (
                    read_syndrome_round(&target, error, 1000.0)?,
                    &[][..],
                    &[][..],
                )
            };
            let result = simulate_chain(
                &lower(&kernel)?,
                &couplings,
                &frequencies,
                &drive_scale,
                services,
                history,
            )?;
            let summary = summarize(&result);
            used += summary.decoder_used / 4.0;
            ground += summary.restored / 4.0;
            for branch in &result.branches {
                if let Some(call) = branch.calls.last().filter(|call| call.in_time) {
                    assert_eq!(
                        call.answer,
                        [Value::U8(
                            lookup([branch.levels[0] as u8, branch.levels[1] as u8]).to_vec()
                        )]
                    );
                }
            }
        }
        report(
            &mut expected,
            format_args!(
                "   {label:44} decoder answer used {used:.4}   P(data back in 000) {ground:.4}"
            ),
        );
        restored.push(ground);
    }
    assert!((restored[0] - restored[1]).abs() < 1e-3);
    assert!(restored[0] > restored[2] + 0.5);
    assert!(expected.next().is_none());
    Ok(())
}
