// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, Param, Schedule, Target, compile,
};

#[path = "support/calibration_calls.rs"]
mod support;
use support::{drive_definition, print_drives};

fn both_then_x(chip: &Target) -> BuildResult<Kernel<'_>> {
    let both = drive_definition("both", 2);
    let x = drive_definition("x", 1);
    Kernel::new("shot", chip, |kernel| {
        let q0 = kernel.qudit(0)?;
        let q1 = kernel.qudit(1)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        kernel.call(&both, &[q0, q1], &[amplitude.expr()])?;
        kernel.call(&x, &[q1], &[amplitude.expr()])?;
        Ok(())
    })
}

fn late_then_x(chip: &Target) -> BuildResult<Kernel<'_>> {
    let late = drive_definition("late", 1);
    let x = drive_definition("x", 1);
    Kernel::new("late_shot", chip, |kernel| {
        let q0 = kernel.qudit(0)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        kernel.call(&late, &[q0], &[amplitude.expr()])?;
        kernel.call(&x, &[q0], &[amplitude.expr()])?;
        Ok(())
    })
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
    let shot = both_then_x(&chip)?;
    let program = compile(&shot, &asap)?.lower(&amplitude)?;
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
    let shot = both_then_x(&chip)?;
    let program = compile(&shot, &rcp)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:one_drive]

    // [docs:clock_2]
    docs_snippets::region("clock_2"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_clock_2.json"
    ))?;
    let shot = late_then_x(&chip)?;
    let program = compile(&shot, &asap)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:clock_2]

    // [docs:clock_1]
    docs_snippets::region("clock_1"); // docs:hide
    let chip = Target::from_json(include_str!(
        "../targets/calibration_database_limits_clock_1.json"
    ))?;
    let shot = late_then_x(&chip)?;
    let program = compile(&shot, &asap)?.lower(&amplitude)?;
    print_drives(&program)?;
    // [/docs:clock_1]
    Ok(())
}
