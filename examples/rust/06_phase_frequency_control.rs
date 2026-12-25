// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relative and absolute changes to the phase and frequency of a drive tone.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2};

use cudaq_pulse::{
    IrLevel, KernelBuilder, NS, Target,
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::{ExampleResult, drives, report_drives, schedule, transmon_target};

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
    // D1's 0–1 and 1–2 frequencies in the Python example's simulation frame.
    let [f01_hz, f12_hz] = [3.885e9, 3.701e9];
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let pulse_01 = kernel.gaussian(duration.clone(), 0.265, sigma.clone())?;
    kernel.set_frequency(line.tone(), f01_hz)?;
    kernel.drive(&mut line, pulse_01)?;
    kernel.wait(&mut line, NS.checked_scale(50.0)?)?;
    // The 1–2 transition couples to the drive by a factor of sqrt(2).
    let pulse_12 = kernel.gaussian(duration, 0.265 / SQRT_2, sigma)?;
    kernel.set_frequency(line.tone(), f12_hz)?;
    kernel.drive(&mut line, pulse_12)?;

    let scheduled = schedule(target, &kernel, "sideband_modulation", &[])?;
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
