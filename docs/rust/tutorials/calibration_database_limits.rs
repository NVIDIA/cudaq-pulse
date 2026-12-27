// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Param, Schedule, Target, compile, kernel,
};

#[path = "support/calibration_calls.rs"]
mod support;
use support::{drive_definition, print_drives};

#[kernel]
fn shot() -> BuildResult<()> {
    let both = drive_definition("both", 2);
    let x = drive_definition("x", 1);
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    call(&both, &[q0, q1], &[amplitude.expr()])?;
    call(&x, &[q1], &[amplitude.expr()])?;
    Ok(())
}

#[kernel]
fn late_shot() -> BuildResult<()> {
    let late = drive_definition("late", 1);
    let x = drive_definition("x", 1);
    let q0 = qudit(0)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    call(&late, &[q0], &[amplitude.expr()])?;
    call(&x, &[q0], &[amplitude.expr()])?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:definitions]
    docs_snippets::region("definitions"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_default.json"
    ))?;
    println!("{:.1}", chip.clock_ghz());
    // [/docs:definitions]

    // [docs:parallel]
    docs_snippets::region("parallel"); // docs:hide
    let asap = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let amplitude = [Argument::Float(0.25)];
    let kernel = shot(&chip)?;
    let program = compile(&kernel, &asap)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:parallel]

    // [docs:one_drive]
    docs_snippets::region("one_drive"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_one_drive.json"
    ))?;
    let rcp = CompileOptions {
        schedule: Schedule::Rcp,
        ..CompileOptions::default()
    };
    let kernel = shot(&chip)?;
    let program = compile(&kernel, &rcp)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:one_drive]

    // [docs:clock_2]
    docs_snippets::region("clock_2"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_clock_2.json"
    ))?;
    let kernel = late_shot(&chip)?;
    let program = compile(&kernel, &asap)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:clock_2]

    // [docs:clock_1]
    docs_snippets::region("clock_1"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_clock_1.json"
    ))?;
    let kernel = late_shot(&chip)?;
    let program = compile(&kernel, &asap)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:clock_1]
    Ok(())
}
