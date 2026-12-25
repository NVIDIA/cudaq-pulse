// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel transmon drives, runtime amplitude bindings and sync barriers.

use cudaq_pulse::{KernelBuilder, NS, Param, Target};
use cudaq_pulse_examples::{ExampleResult, report_drives, transmon_target};

fn simultaneous(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let first = kernel.gaussian(duration.clone(), 0.25, sigma.clone())?;
    let second = kernel.gaussian(duration, 0.30, sigma)?;

    kernel.drive(&mut line_0, first)?;
    kernel.drive(&mut line_1, second)?;
    kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    kernel.drive(&mut line_0, first)?;
    kernel.drive(&mut line_1, second)?;
    report_drives(
        target,
        &kernel,
        "two_qudit_simultaneous",
        &[],
        &[(0, 0, 40), (1, 0, 40), (0, 40, 40), (1, 40, 40)],
    )
}

fn parametric(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let amplitude_0 = Param::<f64>::new(0, "amplitude_0");
    let amplitude_1 = Param::<f64>::new(1, "amplitude_1");
    let first = kernel.drag(duration.clone(), &amplitude_0, sigma.clone(), beta.clone())?;
    let second = kernel.drag(duration, &amplitude_1, sigma, beta)?;
    kernel.drive(&mut line_0, first)?;
    kernel.drive(&mut line_1, second)?;
    report_drives(
        target,
        &kernel,
        "parametric_pi_half",
        &[0.25, 0.28],
        &[(0, 0, 40), (1, 0, 40)],
    )
}

fn register(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let register = [0, 1, 2, 3];
    let qudit_0 = kernel.qudit(register[0])?;
    let qudit_1 = kernel.qudit(register[1])?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let pulse = kernel.gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
    kernel.drive(&mut line_0, pulse)?;
    kernel.drive(&mut line_1, pulse)?;
    kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    report_drives(
        target,
        &kernel,
        "qvec_simultaneous_drive",
        &[0.3],
        &[(0, 0, 40), (1, 0, 40)],
    )
}

fn sync_after_asymmetric_ops(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let long = kernel.square(NS.checked_scale(100.0)?, 0.1)?;
    let short = kernel.gaussian(NS.checked_scale(20.0)?, 0.25, NS.checked_scale(5.0)?)?;
    kernel.drive(&mut line_0, long)?;
    kernel.drive(&mut line_1, short)?;
    kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    kernel.drive(&mut line_0, short)?;
    kernel.drive(&mut line_1, short)?;
    report_drives(
        target,
        &kernel,
        "sync_after_asymmetric_ops",
        &[],
        &[(0, 0, 200), (1, 160, 40), (0, 200, 40), (1, 200, 40)],
    )
}

fn staggered_readout(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let first = kernel.gaussian(duration.clone(), 0.50, sigma.clone())?;
    let second = kernel.gaussian(duration, 0.25, sigma)?;
    kernel.drive(&mut line_0, first)?;
    kernel.wait(&mut line_0, NS.checked_scale(250.0)?)?;
    kernel.drive(&mut line_1, first)?;
    kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    kernel.drive(&mut line_0, second)?;
    kernel.drive(&mut line_1, second)?;
    report_drives(
        target,
        &kernel,
        "staggered_readout",
        &[],
        &[(0, 0, 40), (1, 500, 40), (0, 540, 40), (1, 540, 40)],
    )
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    simultaneous(&target)?;
    parametric(&target)?;
    register(&target)?;
    sync_after_asymmetric_ops(&target)?;
    staggered_readout(&target)?;
    Ok(())
}
