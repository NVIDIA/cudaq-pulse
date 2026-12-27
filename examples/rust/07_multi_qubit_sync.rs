// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel transmon drives, runtime amplitude bindings and sync barriers.

use cudaq_pulse::{NS, Param, Target, kernel};
use cudaq_pulse_examples::{ExampleResult, report_kernel_drives, transmon_target};

#[kernel]
fn two_qudit_simultaneous() {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let first = gaussian(duration.clone(), 0.25, sigma.clone())?;
    let second = gaussian(duration, 0.30, sigma)?;

    drive(&mut line_0, first)?;
    drive(&mut line_1, second)?;
    sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    drive(&mut line_0, first)?;
    drive(&mut line_1, second)?;
}

fn simultaneous(target: &Target) -> ExampleResult {
    let kernel = two_qudit_simultaneous(target)?;
    report_kernel_drives(
        target,
        &kernel,
        "two_qudit_simultaneous",
        &[],
        &[(0, 0, 40), (1, 0, 40), (0, 40, 40), (1, 40, 40)],
    )
}

#[kernel]
fn parametric_pi_half() {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let amplitude_0 = Param::<f64>::new(0, "amplitude_0");
    let amplitude_1 = Param::<f64>::new(1, "amplitude_1");
    let first = drag(duration.clone(), &amplitude_0, sigma.clone(), beta.clone())?;
    let second = drag(duration, &amplitude_1, sigma, beta)?;
    drive(&mut line_0, first)?;
    drive(&mut line_1, second)?;
}

fn parametric(target: &Target) -> ExampleResult {
    let kernel = parametric_pi_half(target)?;
    report_kernel_drives(
        target,
        &kernel,
        "parametric_pi_half",
        &[0.25, 0.28],
        &[(0, 0, 40), (1, 0, 40)],
    )
}

#[kernel]
fn qvec_simultaneous_drive() {
    let register = [0, 1, 2, 3];
    let qudit_0 = qudit(register[0])?;
    let qudit_1 = qudit(register[1])?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let pulse = gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
    drive(&mut line_0, pulse)?;
    drive(&mut line_1, pulse)?;
    sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
}

fn register(target: &Target) -> ExampleResult {
    let kernel = qvec_simultaneous_drive(target)?;
    report_kernel_drives(
        target,
        &kernel,
        "qvec_simultaneous_drive",
        &[0.3],
        &[(0, 0, 40), (1, 0, 40)],
    )
}

#[kernel]
fn asymmetric_ops() {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let long = square(NS.checked_scale(100.0)?, 0.1)?;
    let short = gaussian(NS.checked_scale(20.0)?, 0.25, NS.checked_scale(5.0)?)?;
    drive(&mut line_0, long)?;
    drive(&mut line_1, short)?;
    sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    drive(&mut line_0, short)?;
    drive(&mut line_1, short)?;
}

fn sync_after_asymmetric_ops(target: &Target) -> ExampleResult {
    let kernel = asymmetric_ops(target)?;
    report_kernel_drives(
        target,
        &kernel,
        "sync_after_asymmetric_ops",
        &[],
        &[(0, 0, 200), (1, 160, 40), (0, 200, 40), (1, 200, 40)],
    )
}

#[kernel]
fn staggered_readout_pulses() {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let first = gaussian(duration.clone(), 0.50, sigma.clone())?;
    let second = gaussian(duration, 0.25, sigma)?;
    drive(&mut line_0, first)?;
    wait(&mut line_0, NS.checked_scale(250.0)?)?;
    drive(&mut line_1, first)?;
    sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    drive(&mut line_0, second)?;
    drive(&mut line_1, second)?;
}

fn staggered_readout(target: &Target) -> ExampleResult {
    let kernel = staggered_readout_pulses(target)?;
    report_kernel_drives(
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
