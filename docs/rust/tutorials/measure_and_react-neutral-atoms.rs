// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, NS, Target, US, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
#[kernel]
fn measure_superposition() -> BuildResult<()> {
    let atom = qudit(0)?;
    let mut drive_line = drive_line(&atom)?;
    let mut readout_line = readout_line(&atom)?;
    let half_flip = square(NS.checked_scale(125.0)?, 1.0)?;
    let image = square(US.checked_scale(10.0)?, 0.1)?;

    drive(&mut drive_line, half_flip)?;
    sync(&mut drive_line, &mut readout_line)?;
    readout(&mut readout_line, image)?;
    Ok(())
}
// [/docs:measurement]

// [docs:reset]
#[kernel]
fn active_reset() -> BuildResult<()> {
    let atom = qudit(0)?;
    let mut drive_line = drive_line(&atom)?;
    let mut readout_line = readout_line(&atom)?;
    let half_flip = square(NS.checked_scale(125.0)?, 1.0)?;
    let flip = square(NS.checked_scale(250.0)?, 1.0)?;
    let image = square(US.checked_scale(10.0)?, 0.1)?;

    drive(&mut drive_line, half_flip)?;
    sync(&mut drive_line, &mut readout_line)?;
    let in_rydberg_level = readout(&mut readout_line, image)?;

    sync(&mut drive_line, &mut readout_line)?;
    if in_rydberg_level {
        drive(&mut drive_line, flip)?;
    }

    sync(&mut drive_line, &mut readout_line)?;
    readout(&mut readout_line, image)?;
    Ok(())
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("../targets/one_atom.json"))?;
    docs_snippets::region("measurement"); // docs:hide
    let measure = measure_superposition(&target)?;
    let superposition = compile(&measure, &CompileOptions::default())?.lower(&[])?;

    // [docs:sample_measurement]
    docs_snippets::region("sample_measurement"); // docs:hide
    let model = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        t1_ns: &[150_000.0],
        t2_ns: &[4_000.0],
        drive_scale_rad_per_ns: &[0.012566370614359173],
        ..CpuProgramOptions::default()
    };
    let shots = SimOptions {
        program: model,
        shots_count: Some(1000),
        seed: Some(7),
        ..SimOptions::default()
    };
    let result = simulate(&superposition, &shots)?;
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
    let reset = active_reset(&target)?;

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&reset, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[])?;
    print_schedule(&scheduled, false)?;
    // [/docs:schedule]

    // [docs:feedback]
    docs_snippets::region("feedback"); // docs:hide
    let controlled = Target::from_json(include_str!("../targets/one_atom_feedback.json"))?;
    let reset = active_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    print_schedule(&delayed, false)?;
    // [/docs:feedback]

    // [docs:sample_reset]
    docs_snippets::region("sample_reset"); // docs:hide
    let result = simulate(&scheduled, &shots)?;
    let records = result.records.as_ref().unwrap();
    for (name, column) in [("first image read 1: ", 0), ("second image read 1:", 1)] {
        let ones = records.iter().filter(|shot| shot[column] == 1).count();
        println!("{name} {:.3}", ones as f64 / records.len() as f64);
    }
    println!(
        "ground level at the end: {:.3}",
        result.density.probability(0).unwrap()
    );
    // [/docs:sample_reset]

    // [docs:branches]
    docs_snippets::region("branches"); // docs:hide
    for branch in &result.branches {
        if branch.probability >= 0.01 {
            println!("images {:?}: {:.3}", branch.levels, branch.probability);
        }
    }
    // [/docs:branches]

    // [docs:feedback_simulation]
    docs_snippets::region("feedback_simulation"); // docs:hide
    let options = SimOptions {
        program: model,
        ..SimOptions::default()
    };
    for (label, program) in [
        ("no control system", &scheduled),
        ("200 ns feedback", &delayed),
    ] {
        let ground = simulate(program, &options)?.density.probability(0).unwrap();
        println!("{label:18} ground level at the end: {ground:.4}");
    }
    // [/docs:feedback_simulation]
    Ok(())
}
