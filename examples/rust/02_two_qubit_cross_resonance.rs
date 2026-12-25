// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Echoed cross-resonance via the target qubit's tone on the control drive line.

use cudaq_pulse::{IrLevel, KernelBuilder, NS};
use cudaq_pulse_examples::{ExampleResult, drives, schedule, transmon_target};

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let mut kernel = KernelBuilder::for_target(&target);
    let control = kernel.qudit(0)?;
    let target_qudit = kernel.qudit(1)?;
    let mut control_line = kernel.drive_line(&control)?;
    let mut target_line = kernel.drive_line(&target_qudit)?;
    let target_tone = target_line.tone();

    kernel.sync(&mut [(&mut control_line).into(), (&mut target_line).into()])?;

    let x_duration = NS.checked_scale(20.0)?;
    let x_sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let cr_duration = NS.checked_scale(100.0)?;
    let cr_width = NS.checked_scale(80.0)?;
    let sqrt_x = kernel.drag(x_duration.clone(), 0.025, x_sigma.clone(), beta.clone())?;
    let x = kernel.drag(x_duration, 0.047, x_sigma.clone(), beta)?;
    let cr =
        kernel.gaussian_square(cr_duration.clone(), 0.10, x_sigma.clone(), cr_width.clone())?;
    let inverse_cr = kernel.gaussian_square(cr_duration, -0.10, x_sigma, cr_width)?;

    kernel.drive(&mut target_line, sqrt_x)?;
    kernel.drive_with_tone(&mut control_line, cr, target_tone)?;
    kernel.drive(&mut control_line, x)?;
    kernel.drive_with_tone(&mut control_line, inverse_cr, target_tone)?;
    kernel.drive(&mut target_line, sqrt_x)?;

    let scheduled = schedule(&target, &kernel, "echoed_cr", &[])?;
    assert_eq!(
        drives(&scheduled)?,
        [
            (1, 0, 40),
            (0, 40, 200),
            (0, 240, 40),
            (0, 280, 200),
            (1, 480, 40)
        ]
    );
    print!("{}", scheduled.print(IrLevel::Pulse)?);
    Ok(())
}
