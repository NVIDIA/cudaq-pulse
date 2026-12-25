// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileOptions, Definition, Kernel, Param, Schedule, Target,
    compile,
};

#[path = "support/calibration_calls.rs"]
mod support;
use support::{drive_definition, print_drives};

fn shot<'a>(chip: &'a Target, second: &Definition<'_>) -> BuildResult<Kernel<'a>> {
    let x = drive_definition("x", 1);
    Kernel::new("shot", chip, |kernel| {
        let q0 = kernel.qudit(0)?;
        let q1 = kernel.qudit(1)?;
        let amplitude_0 = Param::<f64>::new(0, "amplitude_0");
        let amplitude_1 = Param::<f64>::new(1, "amplitude_1");
        kernel.call(&x, &[q0], &[amplitude_0.expr()])?;
        kernel.call(second, &[q1], &[amplitude_1.expr()])?;
        Ok(())
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:definitions]
    docs_snippets::region("definitions"); // docs:hide
    let chip = Target::from_json(include_str!("../targets/calibration_database_qudits.json"))?;
    let names: Vec<_> = chip
        .calibration_definitions()
        .keys()
        .map(String::as_str)
        .collect();
    println!("{names:?}");
    let x = drive_definition("x", 1);
    let x_q1 = drive_definition("x_q1", 1);
    // [/docs:definitions]

    // [docs:two_calls]
    docs_snippets::region("two_calls"); // docs:hide
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let both_x = shot(&chip, &x)?;
    let compiled = compile(&both_x, &options)?;
    let arguments = [0.25, 0.2];
    let program = compiled.lower(&arguments.map(Argument::Float))?;
    print_drives(&program)?;
    let names: Vec<_> = compiled
        .parameters()
        .iter()
        .map(|param| param.name.as_ref())
        .collect();
    println!("{names:?}");
    println!("{arguments:?}");
    // [/docs:two_calls]

    // [docs:new_amplitude]
    docs_snippets::region("new_amplitude"); // docs:hide
    let arguments = [arguments[0], 0.15];
    let rebound = compiled.lower(&arguments.map(Argument::Float))?;
    assert_eq!(program.events(10_000)?, rebound.events(10_000)?);
    println!("{arguments:?}");
    // [/docs:new_amplitude]

    // [docs:own_gate]
    docs_snippets::region("own_gate"); // docs:hide
    let own = shot(&chip, &x_q1)?;
    let program = compile(&own, &options)?.lower(&[Argument::Float(0.25), Argument::Float(0.2)])?;
    print_drives(&program)?;
    // [/docs:own_gate]

    // [docs:missing_gate]
    docs_snippets::region("missing_gate"); // docs:hide
    let x_q2 = drive_definition("x_q2", 1);
    let Err(error @ BuildError::InvalidInput(_)) = shot(&chip, &x_q2) else {
        panic!("a target without x_q2 must refuse the call");
    };
    println!("{error}");
    // [/docs:missing_gate]
    Ok(())
}
