// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relative and absolute changes to the phase and frequency of a drive tone.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use cudaq_pulse::{KernelBuilder, NS, Target};
use cudaq_pulse_examples::{ExampleResult, report_drives, transmon_target};

fn phase_rotation(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.25, NS.checked_scale(5.0)?)?;
    kernel.drive(&mut line, pulse)?;
    for _ in 0..3 {
        kernel.shift_phase(line.tone(), FRAC_PI_2)?;
        kernel.drive(&mut line, pulse)?;
    }
    report_drives(
        target,
        &kernel,
        "phase_rotation_demo",
        &[],
        &[(0, 0, 40), (0, 40, 40), (0, 80, 40), (0, 120, 40)],
    )
}

fn absolute_phase(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
    for _ in 0..2 {
        kernel.shift_phase(line.tone(), FRAC_PI_4)?;
        kernel.drive(&mut line, pulse)?;
    }
    kernel.set_phase(line.tone(), 0.0)?;
    kernel.drive(&mut line, pulse)?;
    report_drives(
        target,
        &kernel,
        "set_phase_vs_shift_phase",
        &[],
        &[(0, 0, 40), (0, 40, 40), (0, 80, 40)],
    )
}

fn chirp(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let count = 10;
    let total_hz = 50e6;
    let step_duration = NS.checked_scale(10.0)?;
    kernel.repeat(0, i64::from(count), 1, |kernel| {
        let step = kernel.square(step_duration.clone(), 0.1)?;
        kernel.drive(&mut line, step)?;
        kernel.shift_frequency(line.tone(), total_hz / f64::from(count))
    })?;
    let expected: Vec<_> = (0..i64::from(count))
        .map(|index| (0, index * 20, 20))
        .collect();
    report_drives(target, &kernel, "chirped_drive", &[], &expected)
}

fn sideband(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pulse = kernel.gaussian(NS.checked_scale(20.0)?, 0.25, NS.checked_scale(5.0)?)?;
    kernel.set_frequency(line.tone(), 5.0e9)?;
    kernel.drive(&mut line, pulse)?;
    kernel.wait(&mut line, NS.checked_scale(50.0)?)?;
    kernel.set_frequency(line.tone(), 5.15e9)?;
    kernel.drive(&mut line, pulse)?;
    report_drives(
        target,
        &kernel,
        "sideband_modulation",
        &[],
        &[(0, 0, 40), (0, 140, 40)],
    )
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    phase_rotation(&target)?;
    absolute_phase(&target)?;
    chirp(&target)?;
    sideband(&target)?;
    Ok(())
}
