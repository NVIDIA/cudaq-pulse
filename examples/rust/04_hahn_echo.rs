// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hahn and CPMG spin-echo sequences on one transmon.

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{IrLevel, LoopMode, NS, Target, kernel};
use cudaq_pulse_examples::{ExampleResult, drives, schedule_kernel, transmon_target};

#[kernel]
fn echo_sequence(refocus_count: Option<i64>) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;

    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let tau = NS.checked_scale(250.0)?;
    let half_pi = gaussian(duration.clone(), 0.25, sigma.clone())?;
    let pi = gaussian(duration, 0.50, sigma)?;

    drive(&mut line, half_pi)?;
    if let Some(refocus_count) = refocus_count {
        repeat(0..refocus_count, LoopMode::Recorded, {
            wait(&mut line, tau.clone())?;
            shift_phase(line.tone(), FRAC_PI_2)?;
            drive(&mut line, pi)?;
            shift_phase(line.tone(), -FRAC_PI_2)?;
            wait(&mut line, tau.clone())?;
        })?;
    } else {
        wait(&mut line, tau.clone())?;
        drive(&mut line, pi)?;
        wait(&mut line, tau)?;
    }
    drive(&mut line, half_pi)?;
}

fn echo(
    target: &Target,
    name: &str,
    refocus_count: Option<i64>,
    expected_duration: i64,
) -> ExampleResult {
    let scheduled = schedule_kernel(target, &echo_sequence(target, refocus_count)?, name, &[])?;
    let drives = drives(&scheduled)?;
    let (_, start, duration) = drives.last().copied().expect("final drive");
    let scheduled_duration = start + duration;
    assert_eq!(scheduled_duration, expected_duration);
    println!("=== {name} ===");
    println!("  Expected duration: {expected_duration} clock cycles");
    println!("  Scheduled duration: {scheduled_duration} clock cycles");
    print!("{}", scheduled.print(IrLevel::Pulse)?);
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    echo(&target, "hahn_echo", None, 1_120)?;
    echo(&target, "cpmg_echo", Some(4), 4_240)?;
    Ok(())
}
