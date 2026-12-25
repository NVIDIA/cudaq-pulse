// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! XY4, Uhrig, CPMG and Knill refocusing sequences on one drive line.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI};

use cudaq_pulse::{BuildResult, DriveLine, KernelBuilder, NS, RoundDirection, Target, Waveform};
use cudaq_pulse_examples::{ExampleResult, report_drives, transmon_target};

fn gaussian_pi(kernel: &mut KernelBuilder<'_>, amplitude: f64) -> BuildResult<Waveform> {
    kernel.gaussian(NS.checked_scale(20.0)?, amplitude, NS.checked_scale(5.0)?)
}

fn phased_drive(
    kernel: &mut KernelBuilder<'_>,
    line: &mut DriveLine,
    pulse: Waveform,
    phase: f64,
) -> BuildResult<()> {
    kernel.shift_phase(line.tone(), phase)?;
    kernel.drive(line, pulse)?;
    kernel.shift_phase(line.tone(), -phase)
}

fn xy4(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pi = gaussian_pi(&mut kernel, 0.50)?;
    let tau = NS.checked_scale(100.0)?;
    kernel.repeat(0, 4, 1, |kernel| {
        for _ in 0..2 {
            kernel.drive(&mut line, pi)?;
            kernel.wait(&mut line, tau.clone())?;
            phased_drive(kernel, &mut line, pi, FRAC_PI_2)?;
            kernel.wait(&mut line, tau.clone())?;
        }
        Ok(())
    })?;

    let expected: Vec<_> = (0..16).map(|index| (0, index * 240, 40)).collect();
    report_drives(target, &kernel, "xy4", &[], &expected)
}

fn uhrig(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pi = gaussian_pi(&mut kernel, 0.50)?;
    let total_cycles = 5_000;
    let pulse_count = 8;
    let duration = kernel.round_duration(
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
        let end = kernel.round_duration((&mut line).into(), cycles, RoundDirection::Nearest)?;
        let gap = end - previous - duration;
        if gap > 0 {
            kernel.wait(&mut line, gap)?;
        }
        kernel.drive(&mut line, pi)?;
        previous = end;
    }
    kernel.wait(&mut line, i64::from(total_cycles) - previous)?;

    let expected = [110, 544, 1_209, 2_025, 2_894, 3_709, 4_375, 4_809].map(|start| (0, start, 40));
    report_drives(target, &kernel, "uhrig_dd", &[], &expected)
}

fn cpmg(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let half_pi = gaussian_pi(&mut kernel, 0.25)?;
    let pi = gaussian_pi(&mut kernel, 0.50)?;
    let tau = NS.checked_scale(100.0)?;
    kernel.drive(&mut line, half_pi)?;
    kernel.repeat(0, 8, 1, |kernel| {
        kernel.wait(&mut line, tau.clone())?;
        phased_drive(kernel, &mut line, pi, FRAC_PI_2)?;
        kernel.wait(&mut line, tau.clone())
    })?;
    kernel.drive(&mut line, half_pi)?;

    let mut expected = vec![(0, 0, 40)];
    expected.extend((0..8).map(|index| (0, 240 + index * 440, 40)));
    expected.push((0, 3_560, 40));
    report_drives(target, &kernel, "cpmg", &[], &expected)
}

fn knill(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let pi = gaussian_pi(&mut kernel, 0.50)?;
    let tau = NS.checked_scale(100.0)?;
    for phase in [FRAC_PI_6, 0.0, FRAC_PI_2, 0.0, FRAC_PI_6] {
        kernel.wait(&mut line, tau.clone())?;
        phased_drive(&mut kernel, &mut line, pi, phase)?;
    }

    let expected: Vec<_> = (0..5).map(|index| (0, 200 + index * 240, 40)).collect();
    report_drives(target, &kernel, "knill_dd", &[], &expected)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    xy4(&target)?;
    uhrig(&target)?;
    cpmg(&target)?;
    knill(&target)?;
    Ok(())
}
