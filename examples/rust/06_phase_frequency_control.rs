// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relative and absolute changes to the phase and frequency of a drive tone.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2};

use cudaq_pulse::{
    IrLevel, LoopMode, NS, Target, kernel,
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::{
    ExampleResult, drives, report_kernel_drives, schedule_kernel, transmon_target,
};

#[kernel]
fn phase_rotation_demo() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pulse = gaussian(NS.checked_scale(20.0)?, 0.25, NS.checked_scale(5.0)?)?;
    drive(&mut line, pulse)?;
    for _ in 0..3 {
        shift_phase(line.tone(), FRAC_PI_2)?;
        drive(&mut line, pulse)?;
    }
}

fn phase_rotation(target: &Target) -> ExampleResult {
    report_kernel_drives(
        target,
        &phase_rotation_demo(target)?,
        "phase_rotation_demo",
        &[],
        &[(0, 0, 40), (0, 40, 40), (0, 80, 40), (0, 120, 40)],
    )
}

#[kernel]
fn set_phase_vs_shift_phase() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pulse = gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
    for _ in 0..2 {
        shift_phase(line.tone(), FRAC_PI_4)?;
        drive(&mut line, pulse)?;
    }
    set_phase(line.tone(), 0.0)?;
    drive(&mut line, pulse)?;
}

fn absolute_phase(target: &Target) -> ExampleResult {
    report_kernel_drives(
        target,
        &set_phase_vs_shift_phase(target)?,
        "set_phase_vs_shift_phase",
        &[],
        &[(0, 0, 40), (0, 40, 40), (0, 80, 40)],
    )
}

#[kernel]
fn chirped_drive(count: i32) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let total_hz = 50e6;
    let step_duration = NS.checked_scale(10.0)?;
    repeat(0..i64::from(count), LoopMode::Recorded, {
        let step = square(step_duration.clone(), 0.1)?;
        drive(&mut line, step)?;
        shift_frequency(line.tone(), total_hz / f64::from(count))?;
    })?;
}

fn chirp(target: &Target) -> ExampleResult {
    let count = 10;
    let expected: Vec<_> = (0..i64::from(count))
        .map(|index| (0, index * 20, 20))
        .collect();
    report_kernel_drives(
        target,
        &chirped_drive(target, count)?,
        "chirped_drive",
        &[],
        &expected,
    )
}

#[kernel]
fn sideband_modulation(f01_hz: f64, f12_hz: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let pulse_01 = gaussian(duration.clone(), 0.265, sigma.clone())?;
    set_frequency(line.tone(), f01_hz)?;
    drive(&mut line, pulse_01)?;
    wait(&mut line, NS.checked_scale(50.0)?)?;
    // The 1–2 transition couples to the drive by a factor of sqrt(2).
    let pulse_12 = gaussian(duration, 0.265 / SQRT_2, sigma)?;
    set_frequency(line.tone(), f12_hz)?;
    drive(&mut line, pulse_12)?;
}

fn sideband(target: &Target) -> ExampleResult {
    // D1's 0–1 and 1–2 frequencies in the Python example's simulation frame.
    let [f01_hz, f12_hz] = [3.885e9, 3.701e9];
    let kernel = sideband_modulation(target, f01_hz, f12_hz)?;
    let scheduled = schedule_kernel(target, &kernel, "sideband_modulation", &[])?;
    assert_eq!(drives(&scheduled)?, [(0, 0, 40), (0, 140, 40)]);
    println!("=== Sideband Modulation ===");
    print!("{}", scheduled.print(IrLevel::Pulse)?);
    let thermal = 0.021;
    let ratio = thermal / (1.0 - thermal);
    let normalization = 1.0 + ratio + ratio * ratio;
    let mut initial_density = [Complex64::new(0.0, 0.0); 9];
    for (level, weight) in [1.0, ratio, ratio * ratio].into_iter().enumerate() {
        initial_density[level * 4] = Complex64::new(weight / normalization, 0.0);
    }
    let result = scheduled.propagate_cpu(&CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[f12_hz - f01_hz],
        t1_ns: &[29_100.0],
        t2_ns: &[35_000.0],
        thermal_populations: &[thermal],
        qudit_frequency_hz: &[f01_hz],
        initial_density: &initial_density,
        steps: 1800,
        ..Default::default()
    })?;
    let expected = [0.034_099_41, 0.001_851_13, 0.964_049_45];
    let populations = [0, 1, 2].map(|level| result.probability(level).expect("three levels"));
    for (population, python) in populations.into_iter().zip(expected) {
        assert!(
            (population - python).abs() < 5e-4,
            "Rust {population}, Python {python}"
        );
    }
    let [p0, p1, p2] = populations;
    println!("  populations of levels 0, 1, 2: {p0:.3}, {p1:.3}, {p2:.3}");
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    phase_rotation(&target)?;
    absolute_phase(&target)?;
    chirp(&target)?;
    sideband(&target)?;
    Ok(())
}
