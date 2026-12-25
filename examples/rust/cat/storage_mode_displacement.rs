// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Displace the vacuum of a 30-level storage mode and count its photons.

mod storage_mode;

use cudaq_pulse::{
    BuildResult, CompileOptions, Kernel, NS, SimOptions, Target, compile, simulate,
    simulation::CpuProgramOptions,
};
use cudaq_pulse_examples::ExampleResult;
use storage_mode::{CPU_TOLERANCE, LEVELS, observables, target};

const RATE: f64 = 0.1;
const LENGTH_NS: f64 = 40.0;
const SHOTS: usize = 2000;

fn displacement(target: &Target, count: bool) -> BuildResult<Kernel<'_>> {
    let name = if count {
        "displace_and_count"
    } else {
        "displace"
    };
    Kernel::new(name, target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        let pulse = builder.square(NS.checked_scale(LENGTH_NS)?, RATE)?;
        builder.drive(&mut drive, pulse)?;
        if count {
            let mut readout = builder.readout_line(&mode)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let pulse = builder.square(NS.checked_scale(200.0)?, 0.05)?;
            builder.readout(&mut readout, pulse)?;
        }
        Ok(())
    })
}

fn main() -> ExampleResult {
    let target = target("storage-mode", 0.0)?;
    let options = CompileOptions::default();
    let program = CpuProgramOptions {
        modes: &[0],
        level_counts: &[LEVELS as i64],
        drive_scale_rad_per_ns: &[1.0],
        ..CpuProgramOptions::default()
    };
    let physics = SimOptions {
        program,
        dt_ns: Some(0.1),
        ..SimOptions::default()
    };
    let displace = compile(&displacement(&target, false)?, &options)?.lower(&[])?;
    let result = simulate(&displace, &physics)?;
    assert_eq!(result.density.dimension(), LEVELS);

    // The resonant drive displaces the vacuum by beta = -i A T / 2.
    let beta_imaginary = -RATE * LENGTH_NS / 2.0;
    let expected_mean = beta_imaginary.powi(2);
    let mut poisson = [0.0; LEVELS];
    poisson[0] = (-expected_mean).exp();
    for level in 1..LEVELS {
        poisson[level] = poisson[level - 1] * expected_mean / level as f64;
    }
    let populations = result.level_populations(0).expect("one simulated mode");
    for (probability, expected) in populations.iter().zip(poisson) {
        assert!((probability - expected).abs() < CPU_TOLERANCE);
    }
    let (mean, amplitude, purity) = observables(&result.density);
    assert!((mean - expected_mean).abs() < CPU_TOLERANCE);
    assert!(amplitude.real.hypot(amplitude.imaginary - beta_imaginary) < CPU_TOLERANCE);
    assert!((purity - 1.0).abs() < CPU_TOLERANCE);
    println!("mean photon number {mean:.6} (|beta|^2 = {expected_mean})");
    println!(
        "<a> = {:.6} {:+.6}i (beta = {beta_imaginary:+}i)",
        amplitude.real, amplitude.imaginary
    );
    println!("purity {purity:.9}");

    // An ideal readout of this mode has one outcome per photon number.
    let count = compile(&displacement(&target, true)?, &options)?.lower(&[])?;
    let counted = simulate(
        &count,
        &SimOptions {
            shots_count: Some(SHOTS),
            seed: Some(11),
            ..physics
        },
    )?;
    assert_eq!(counted.measurements.len(), 1);
    let mut outcomes = [0.0; LEVELS];
    for branch in &counted.branches {
        let [level] = branch.levels.as_slice() else {
            panic!("one photon number per branch");
        };
        outcomes[usize::try_from(*level)?] = branch.probability;
    }
    for (level, (probability, expected)) in outcomes.into_iter().zip(poisson).enumerate() {
        assert!((probability - expected).abs() < CPU_TOLERANCE);
        if level < 8 {
            println!("n = {level}: probability {probability:.4}, Poisson {expected:.4}");
        }
    }
    let shots = counted
        .records
        .expect("the program reads out the storage mode");
    assert_eq!(shots.len(), SHOTS);
    let shots_mean = shots.iter().map(|row| row[0] as f64).sum::<f64>() / SHOTS as f64;
    println!("mean of {SHOTS} shots {shots_mean:.3}");
    assert!((shots_mean - expected_mean).abs() < 0.2);
    Ok(())
}
