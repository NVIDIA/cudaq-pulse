// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use cudaq_pulse::{
    BuildResult, CompileOptions, NS, Target, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
    system::ResidualZZ,
};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
#[kernel]
fn measure_parity() -> BuildResult<()> {
    let storage = qudit(0)?;
    let ancilla = qudit(4)?;
    let mut storage_drive = drive_line(&storage)?;
    let mut ancilla_drive = drive_line(&ancilla)?;
    let mut ancilla_readout = readout_line(&ancilla)?;
    let measurement = square(NS.checked_scale(200.0)?, 0.05)?;
    let push = square(NS.checked_scale(40.0)?, 0.6)?;
    let quarter_turn = square(NS.checked_scale(20.0)?, 0.625)?;

    drive(&mut storage_drive, push)?;
    sync(&mut storage_drive, &mut ancilla_drive)?;
    drive(&mut ancilla_drive, quarter_turn)?;
    wait(&mut ancilla_drive, NS.checked_scale(480.0)?)?;
    drive(&mut ancilla_drive, quarter_turn)?;
    sync(&mut ancilla_drive, &mut ancilla_readout)?;
    readout(&mut ancilla_readout, measurement)?;
    Ok(())
}
// [/docs:measurement]

// [docs:reset]
#[kernel]
fn parity_and_reset() -> BuildResult<()> {
    let storage = qudit(0)?;
    let ancilla = qudit(4)?;
    let mut storage_drive = drive_line(&storage)?;
    let mut ancilla_drive = drive_line(&ancilla)?;
    let mut ancilla_readout = readout_line(&ancilla)?;
    let measurement = square(NS.checked_scale(200.0)?, 0.05)?;
    let flip = square(NS.checked_scale(40.0)?, 0.625)?;
    let push = square(NS.checked_scale(40.0)?, 0.6)?;
    let quarter_turn = square(NS.checked_scale(20.0)?, 0.625)?;

    drive(&mut storage_drive, push)?;
    sync(&mut storage_drive, &mut ancilla_drive)?;
    drive(&mut ancilla_drive, quarter_turn)?;
    wait(&mut ancilla_drive, NS.checked_scale(480.0)?)?;
    drive(&mut ancilla_drive, quarter_turn)?;
    sync(&mut ancilla_drive, &mut ancilla_readout)?;
    let excited = readout(&mut ancilla_readout, measurement)?;

    sync(&mut ancilla_drive, &mut ancilla_readout)?;
    if excited {
        drive(&mut ancilla_drive, flip)?;
    }

    sync(&mut ancilla_drive, &mut ancilla_readout)?;
    readout(&mut ancilla_readout, measurement)?;
    Ok(())
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    println!("storage C0: qudit 0");
    println!("ancilla A01: qudit 4");
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]
    docs_snippets::region("measurement"); // docs:hide
    let measure = measure_parity(&target)?;
    let parity = compile(&measure, &CompileOptions::default())?.lower(&[])?;

    // [docs:sample_measurement]
    docs_snippets::region("sample_measurement"); // docs:hide
    let scale = TAU * 0.02;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 4],
            level_counts: &[20, 2, 2, 2, 2],
            anharmonicity_hz: &[-10_000.0, 0.0, 0.0, 0.0, -200e6],
            t1_ns: &[100_000.0, 0.0, 0.0, 0.0, 50_000.0],
            t2_ns: &[150_000.0, 0.0, 0.0, 0.0, 30_000.0],
            drive_scale_rad_per_ns: &[scale, 1.0, 1.0, 1.0, scale],
            residual_zz: &[ResidualZZ {
                qudits: [0, 4],
                rate_hz: 1e6,
                levels: None,
            }],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.2),
        ..SimOptions::default()
    };
    let shots = SimOptions {
        shots_count: Some(1000),
        seed: Some(7),
        ..options
    };
    let result = simulate(&parity, &shots)?;
    let records = result.records.as_ref().unwrap();
    let first_five: Vec<_> = records.iter().take(5).map(|shot| shot[0]).collect();
    let ones = records.iter().filter(|shot| shot[0] == 1).count();
    println!("first five shots: {first_five:?}");
    println!(
        "fraction that read 1: {:.3}",
        ones as f64 / records.len() as f64
    );
    // [/docs:sample_measurement]

    docs_snippets::region("reset"); // docs:hide
    let reset = parity_and_reset(&target)?;

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&reset, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[])?;
    print_schedule(&scheduled, true)?;
    // [/docs:schedule]

    // [docs:feedback]
    docs_snippets::region("feedback"); // docs:hide
    let controlled = Target::from_json(include_str!("../targets/cat_chain_2_feedback.json"))?;
    let reset = parity_and_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    let latency = controlled.schedule_settings().readout_latency_cycles;
    println!("feedback latency: {latency} cycles");
    print_schedule(&delayed, true)?;
    // [/docs:feedback]

    // [docs:sample_reset]
    docs_snippets::region("sample_reset"); // docs:hide
    let result = simulate(&scheduled, &shots)?;
    let records = result.records.as_ref().unwrap();
    for (name, column) in [("parity readout", 0), ("second readout", 1)] {
        let ones = records.iter().filter(|shot| shot[column] == 1).count();
        println!(
            "{name:14} read 1:  {:.3}",
            ones as f64 / records.len() as f64
        );
    }
    let ground = result.level_population(4, 0).unwrap();
    println!("ancilla in |0> at the end: {ground:.3}");
    // [/docs:sample_reset]

    // [docs:branches]
    docs_snippets::region("branches"); // docs:hide
    for branch in &result.branches {
        if branch.probability >= 0.01 {
            println!("readouts {:?}: {:.3}", branch.levels, branch.probability);
        }
    }
    // [/docs:branches]

    // [docs:feedback_simulation]
    docs_snippets::region("feedback_simulation"); // docs:hide
    for (label, program) in [
        ("no control system", &scheduled),
        ("200 ns feedback", &delayed),
    ] {
        let ground = simulate(program, &options)?.level_population(4, 0).unwrap();
        println!("{label:18} ancilla in |0> at the end: {ground:.4}");
    }
    // [/docs:feedback_simulation]
    Ok(())
}
