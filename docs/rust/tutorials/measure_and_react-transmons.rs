// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, Gate, Kernel, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, simulate},
};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
fn measure_superposition(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("measure_superposition", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qudit)?;
        let mut readout_line = kernel.readout_line(&qudit)?;
        let half_flip = drive_line.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout_line.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout_calibrated(&mut readout_line, measurement)?;
        Ok(())
    })
}
// [/docs:measurement]

// [docs:reset]
fn active_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qudit)?;
        let mut readout_line = kernel.readout_line(&qudit)?;
        let flip = drive_line.calibration(kernel, Gate::X, [0, 1])?;
        let half_flip = drive_line.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout_line.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let outcome = kernel.readout_calibrated(&mut readout_line, measurement)?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive_calibrated(&mut drive_line, flip)?;
            }
            Ok(())
        })?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout_calibrated(&mut readout_line, measurement)?;
        Ok(())
    })
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    docs_snippets::region("measurement"); // docs:hide
    let measure = measure_superposition(&target)?;
    let superposition = compile(&measure, &CompileOptions::default())?.lower(&[])?;

    // [docs:sample_measurement]
    docs_snippets::region("sample_measurement"); // docs:hide
    let model = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[-184.0e6],
        t1_ns: &[29_100.0],
        t2_ns: &[35_000.0],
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
    let controlled =
        Target::from_json(include_str!("../targets/transmon_surface17_feedback.json"))?;
    let reset = active_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    print_schedule(&delayed, false)?;
    // [/docs:feedback]

    // [docs:sample_reset]
    docs_snippets::region("sample_reset"); // docs:hide
    let result = simulate(&scheduled, &shots)?;
    let records = result.records.as_ref().unwrap();
    for (name, column) in [("first readout read 1: ", 0), ("second readout read 1:", 1)] {
        let ones = records.iter().filter(|shot| shot[column] == 1).count();
        println!("{name} {:.3}", ones as f64 / records.len() as f64);
    }
    println!(
        "ground state at the end: {:.3}",
        result.density.probability(0).unwrap()
    );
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
    let options = SimOptions {
        program: model,
        ..SimOptions::default()
    };
    for (label, program) in [
        ("no control system", &scheduled),
        ("200 ns feedback", &delayed),
    ] {
        let ground = simulate(program, &options)?.density.probability(0).unwrap();
        println!("{label:18} ground state at the end: {ground:.4}");
    }
    // [/docs:feedback_simulation]
    Ok(())
}
