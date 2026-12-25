// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep a resonant square pulse with a single compiled Rust kernel.

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, NS, Param, SimOptions, Target, compile, simulate_sweep,
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

fn rabi(target: &Target, with_readout: bool) -> ExampleResult<Kernel<'_>> {
    let amplitude = Param::<f64>::new(0, "amplitude");
    let kernel = Kernel::new("rabi", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let wave = builder.square(NS.checked_scale(50.0)?, &amplitude)?;
        builder.drive(&mut drive, wave)?;
        if with_readout {
            let mut readout = builder.readout_line(&qudit)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let wave = builder.square(NS.checked_scale(500.0)?, 0.05)?;
            builder.readout(&mut readout, wave)?;
        }
        Ok(())
    })?;
    Ok(kernel)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let kernel = rabi(&target, false)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;

    let amplitudes = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12];
    // Three-level density with the transmon's 2.1% excited-state population.
    let mut initial = [Complex64::default(); 9];
    initial[0].real = 0.979;
    initial[4].real = 0.021;
    let program = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[-184.0e6],
        t1_ns: &[29_100.0],
        t2_ns: &[35_000.0],
        initial_density: &initial,
        ..Default::default()
    };
    let sweep = simulate_sweep(
        &compiled,
        &[amplitudes.len()],
        amplitudes.map(|a| [Argument::Float(a)]),
        &SimOptions {
            program,
            ..Default::default()
        },
    )?;
    let populations = sweep.level_population(0, 1).expect("simulated qudit 0");
    let mut peak = 0;
    let mut lowest = 0;
    for (i, (&amplitude, &population)) in amplitudes.iter().zip(&populations).enumerate() {
        println!("  amplitude={amplitude:.2}: P(1) = {population:.3}");
        if population > populations[peak] {
            peak = i;
        }
        if population < populations[lowest] {
            lowest = i;
        }
    }
    assert_eq!(amplitudes[peak], 0.06);
    assert!(populations[peak] > 0.95);
    assert!(lowest == 0 || lowest == amplitudes.len() - 1);

    let slow = Target::from_json(include_str!("targets/transmon_surface17_clock_1.json"))?;
    let slow_kernel = rabi(&slow, false)?;
    let slow = compile(&slow_kernel, &CompileOptions::default())?;
    let amplitude = [Argument::Float(0.5)];
    assert_eq!(compiled.lower(&amplitude)?.duration_cycles()?, 100);
    assert_eq!(slow.lower(&amplitude)?.duration_cycles()?, 50);
    let measured = rabi(&target, true)?;
    let schedule = compile(&measured, &CompileOptions::default())?.lower(&amplitude)?;
    assert_eq!(schedule.duration_cycles()?, 1_100);
    println!("50 ns takes 100 cycles at 2 GHz and 50 cycles at 1 GHz");
    Ok(())
}
