// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Echoed cross-resonance via the target qubit's tone on the control drive line.

use cudaq_pulse::{CompileOptions, IrLevel, NS, Schedule, compile, kernel};
use cudaq_pulse_examples::{ExampleResult, drive_windows, transmon_target};

#[kernel]
fn echoed_cr() {
    let control = qudit(0)?;
    let target_qudit = qudit(1)?;
    let mut control_line = drive_line(&control)?;
    let mut target_line = drive_line(&target_qudit)?;
    let target_tone = target_line.tone();

    sync(&mut control_line, &mut target_line)?;

    let x_duration = NS.checked_scale(20.0)?;
    let x_sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let cr_duration = NS.checked_scale(100.0)?;
    let cr_width = NS.checked_scale(80.0)?;
    let sqrt_x = drag(x_duration.clone(), 0.025, x_sigma.clone(), beta.clone())?;
    let x = drag(x_duration, 0.047, x_sigma.clone(), beta)?;
    let cr = gaussian_square(cr_duration.clone(), 0.10, x_sigma.clone(), cr_width.clone())?;
    let inverse_cr = gaussian_square(cr_duration, -0.10, x_sigma, cr_width)?;

    drive(&mut target_line, sqrt_x)?;
    drive_with_tone(&mut control_line, cr, target_tone)?;
    drive(&mut control_line, x)?;
    drive_with_tone(&mut control_line, inverse_cr, target_tone)?;
    drive(&mut target_line, sqrt_x)?;
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let kernel = echoed_cr(&target)?;
    let options = CompileOptions {
        schedule: Schedule::Alap,
        passes: &[],
        check_program_limits: false,
        ..CompileOptions::default()
    };
    let scheduled = compile(&kernel, &options)?.lower(&[])?;
    assert_eq!(
        drive_windows(&scheduled.events(10_000)?),
        [
            (1, 0, 40),
            (0, 40, 200),
            (0, 240, 40),
            (0, 280, 200),
            (1, 480, 40)
        ]
    );
    print!("{}", scheduled.mlir(IrLevel::Pulse)?);
    Ok(())
}
