// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! XY4, Uhrig, CPMG and Knill refocusing sequences on one drive line.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI};

use cudaq_pulse::{BuildResult, DriveLine, LoopMode, NS, RoundDirection, Target, Waveform, kernel};
use cudaq_pulse_examples::{ExampleResult, report_kernel_drives, transmon_target};

#[kernel(helper)]
fn gaussian_pi(amplitude: f64) -> BuildResult<Waveform> {
    gaussian(NS.checked_scale(20.0)?, amplitude, NS.checked_scale(5.0)?)
}

#[kernel(helper)]
fn phased_drive(line: &mut DriveLine, pulse: Waveform, phase: f64) -> BuildResult<()> {
    shift_phase(line.tone(), phase)?;
    drive(line, pulse)?;
    shift_phase(line.tone(), -phase)
}

#[kernel]
fn xy4() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pi = inline(gaussian_pi(0.50))?;
    let tau = NS.checked_scale(100.0)?;
    repeat(0..4, LoopMode::Recorded, {
        repeat(0..2, LoopMode::Expanded, {
            drive(&mut line, pi)?;
            wait(&mut line, tau.clone())?;
            inline(phased_drive(&mut line, pi, FRAC_PI_2))?;
            wait(&mut line, tau.clone())?;
        })?;
    })
}

fn check_xy4(target: &Target) -> ExampleResult {
    let kernel = xy4(target)?;
    let expected: Vec<_> = (0..16).map(|index| (0, index * 240, 40)).collect();
    report_kernel_drives(target, &kernel, "xy4", &[], &expected)
}

#[kernel]
fn uhrig_dd() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pi = inline(gaussian_pi(0.50))?;
    let total_cycles = 5_000;
    let pulse_count = 8;
    let duration = round_duration(
        (&mut line).into(),
        NS.checked_scale(20.0)?,
        RoundDirection::Nearest,
    )?;
    let mut previous = 0;
    for index in 1..=pulse_count {
        let fraction = (PI * f64::from(index) / f64::from(2 * pulse_count + 2))
            .sin()
            .powi(2);
        let cycles = (f64::from(total_cycles) * fraction) as i64;
        let end = round_duration((&mut line).into(), cycles, RoundDirection::Nearest)?;
        let gap = end - previous - duration;
        if gap > 0 {
            wait(&mut line, gap)?;
        }
        drive(&mut line, pi)?;
        previous = end;
    }
    wait(&mut line, i64::from(total_cycles) - previous)
}

fn check_uhrig(target: &Target) -> ExampleResult {
    let kernel = uhrig_dd(target)?;
    let expected = [110, 544, 1_209, 2_025, 2_894, 3_709, 4_375, 4_809].map(|start| (0, start, 40));
    report_kernel_drives(target, &kernel, "uhrig_dd", &[], &expected)
}

#[kernel]
fn cpmg() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let half_pi = inline(gaussian_pi(0.25))?;
    let pi = inline(gaussian_pi(0.50))?;
    let tau = NS.checked_scale(100.0)?;
    drive(&mut line, half_pi)?;
    repeat(0..8, LoopMode::Recorded, {
        wait(&mut line, tau.clone())?;
        inline(phased_drive(&mut line, pi, FRAC_PI_2))?;
        wait(&mut line, tau.clone())?;
    })?;
    drive(&mut line, half_pi)
}

fn check_cpmg(target: &Target) -> ExampleResult {
    let kernel = cpmg(target)?;
    let mut expected = vec![(0, 0, 40)];
    expected.extend((0..8).map(|index| (0, 240 + index * 440, 40)));
    expected.push((0, 3_560, 40));
    report_kernel_drives(target, &kernel, "cpmg", &[], &expected)
}

#[kernel]
fn knill_dd() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pi = inline(gaussian_pi(0.50))?;
    let tau = NS.checked_scale(100.0)?;
    for phase in [FRAC_PI_6, 0.0, FRAC_PI_2, 0.0, FRAC_PI_6] {
        wait(&mut line, tau.clone())?;
        inline(phased_drive(&mut line, pi, phase))?;
    }
    Ok(())
}

fn check_knill(target: &Target) -> ExampleResult {
    let kernel = knill_dd(target)?;
    let expected: Vec<_> = (0..5).map(|index| (0, 200 + index * 240, 40)).collect();
    report_kernel_drives(target, &kernel, "knill_dd", &[], &expected)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    check_xy4(&target)?;
    check_uhrig(&target)?;
    check_cpmg(&target)?;
    check_knill(&target)?;
    Ok(())
}
