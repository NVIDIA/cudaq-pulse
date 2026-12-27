// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Error, Target,
    classical::{
        emulation::{EmulationOptions, EmulationRandom, InProcess, ServiceTime, emulate_with},
        qec::DecoderEndpoint,
    },
    compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{ClassicalHandler, ClassicalHandlerWithHistory, Measurement as Readout},
    wire::Value,
};
use cudaq_pulse_examples::{
    ExampleResult,
    repetition_decoding::{
        MODES, RepetitionDecoder, Summary, corrections_from_branch, decoder, exchange_couplings,
        qec_round, repetition_chain, round, server_round, simulate_chain, simulate_round,
        summarize,
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    timing: [i64; 3],
    frame_hz: [f64; 5],
    drive_scale: [f64; 5],
    late: [Summary; 4],
    in_time: Summary,
}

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
    let decoder = RepetitionDecoder::default();
    let reset = |arguments: &[Value]| decoder.reset(arguments);
    let enqueue = |arguments: &[Value]| decoder.enqueue(arguments);
    let corrections = |arguments: &[Value]| decoder.corrections(arguments);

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
    docs_snippets::region("qec_udp_client");
    docs_snippets::region("qec_decoder_config");
    docs_snippets::region("lookup");
    docs_snippets::region("declare");
    docs_snippets::region("chain");
    docs_snippets::region("extract");
    docs_snippets::region("deadline");
    let system = repetition_chain()?;
    let target = system.target()?;
    let couplings = exchange_couplings();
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

    // [docs:cpu_decoder]
    docs_snippets::region("cpu_decoder"); // docs:hide
    let endpoint = DecoderEndpoint::new(0, 0)?;
    let enqueue = |_: &[Value]| Ok(Vec::new());
    let handlers = [ClassicalHandler {
        function: "enqueue_syndromes__0_2",
        handle: &enqueue,
    }];
    let history_handlers = [ClassicalHandlerWithHistory {
        function: "get_corrections__0_3",
        handle: &corrections_from_branch,
    }];
    // [/docs:cpu_decoder]

    docs_snippets::region("enqueue_syndrome");
    docs_snippets::region("wait_for_corrections");

    // [docs:cpu_late]
    docs_snippets::region("cpu_late"); // docs:hide
    let run_rounds = |nominal_ns, maximum_ns| -> ExampleResult<(f64, f64)> {
        let mut used = 0.0;
        let mut restored = 0.0;
        for error in errors {
            let kernel = qec_round(&target, endpoint, error, 1_000.0, nominal_ns, maximum_ns)?;
            let scheduled = compile(&kernel, &compile_options)?.lower(&[])?;
            let result = simulate_chain(
                &scheduled,
                &couplings,
                &frequencies,
                &scales,
                &handlers,
                &history_handlers,
            )?;
            let summary = summarize(&result);
            used += summary.decoder_used;
            restored += summary.restored;
        }
        let cases = errors.len() as f64;
        Ok((used / cases, restored / cases))
    };
    let (used, restored) = run_rounds(62_000.0, 75_000.0)?;
    report(used, restored);
    // [/docs:cpu_late]
    assert!((used - 0.0002).abs() < 5e-5);
    assert!((restored - 0.9432).abs() < 5e-5);

    // [docs:cpu_fast]
    docs_snippets::region("cpu_fast"); // docs:hide
    let (used, restored) = run_rounds(500.0, 500.0)?;
    report(used, restored);
    // [/docs:cpu_fast]
    assert!((used - 1.0).abs() < 1e-6);
    assert!((restored - 0.9432).abs() < 5e-5);

    docs_snippets::region("server_requests");
    server_example(&target)
}
