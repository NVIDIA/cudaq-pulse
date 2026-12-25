// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measure relaxation, Ramsey coherence, and echo with dissipative CPU simulation.

use cudaq_pulse::{
    Argument, CompileOptions, Expr, Kernel, NS, NumericType, Param, SimOptions, SweepResult,
    Target, compile, simulate_sweep, simulation::CpuProgramOptions,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

const T1_NS: f64 = 29_100.0;
const T2_NS: f64 = 35_000.0;
const THERMAL: f64 = 0.021;

#[derive(Clone, Copy)]
enum Experiment {
    Relaxation,
    Ramsey,
    Echo,
}

fn sweep(target: &Target, which: Experiment, times_ns: &[f64]) -> ExampleResult<SweepResult> {
    let name = match which {
        Experiment::Relaxation => "t1",
        Experiment::Ramsey => "ramsey",
        Experiment::Echo => "echo",
    };
    let delay_ns = Param::<f64>::new(0, "delay_ns");
    let delay_clock = match which {
        Experiment::Echo => target.clock_ghz() / 2.0,
        _ => target.clock_ghz(),
    };
    let kernel = Kernel::new(name, target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let duration = NS.checked_scale(20.0)?;
        let sigma = NS.checked_scale(5.0)?;
        let beta = NS.checked_scale(0.25)?;
        let pi = builder.drag(duration.clone(), 0.26, sigma.clone(), beta.clone())?;
        let half_pi = builder.drag(duration, 0.13, sigma, beta)?;
        let wait_cycles = (Expr::from(&delay_ns) * delay_clock + 0.5).cast(NumericType::I64);
        match which {
            Experiment::Relaxation => {
                builder.drive(&mut drive, pi)?;
                builder.wait(&mut drive, wait_cycles)?;
            }
            Experiment::Ramsey => {
                builder.drive(&mut drive, half_pi)?;
                builder.wait(&mut drive, wait_cycles)?;
                builder.drive(&mut drive, half_pi)?;
            }
            Experiment::Echo => {
                builder.drive(&mut drive, half_pi)?;
                builder.wait(&mut drive, wait_cycles.clone())?;
                builder.drive(&mut drive, pi)?;
                builder.wait(&mut drive, wait_cycles)?;
                builder.drive(&mut drive, half_pi)?;
            }
        }
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let readout_wave = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        builder.readout(&mut readout, readout_wave)?;
        Ok(())
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            anharmonicity_hz: &[-184.0e6],
            t1_ns: &[T1_NS],
            t2_ns: &[T2_NS],
            thermal_populations: &[THERMAL],
            ..Default::default()
        },
        dt_ns: Some(0.25),
        ..Default::default()
    };
    let sweep = simulate_sweep(
        &compiled,
        &[times_ns.len()],
        times_ns.iter().map(|&delay| [Argument::Float(delay)]),
        &options,
    )?;
    Ok(sweep)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let delays = [0.0, 2_000.0, 5_000.0, 10_000.0];
    let relaxation = sweep(&target, Experiment::Relaxation, &delays)?;
    let population = relaxation
        .level_population(0, 1)
        .expect("simulated qudit 0");
    let start = relaxation.members()[0].measurements[0].start_ns;
    for (point, measured) in relaxation.members().iter().zip(&population) {
        let time = point.measurements[0].start_ns - start;
        let predicted = THERMAL + (population[0] - THERMAL) * (-time / T1_NS).exp();
        assert!((measured - predicted).abs() < 0.01);
        println!("  T1 wait={time:6.0} ns: P(1) = {measured:.3}, expected {predicted:.3}");
    }

    let taus = [0.0, 250.0, 1_000.0, 4_000.0, 10_000.0];
    let ramsey = sweep(&target, Experiment::Ramsey, &taus)?;
    let echo = sweep(&target, Experiment::Echo, &taus)?;
    let ramsey = ramsey.level_population(0, 1).expect("simulated qudit 0");
    let echo = echo.level_population(0, 1).expect("simulated qudit 0");
    assert!(ramsey.iter().all(|p| *p > 0.5));
    assert!(ramsey.windows(2).all(|pair| pair[1] <= pair[0]));
    assert!(echo.iter().all(|p| *p < 0.5));
    assert!(echo.windows(2).all(|pair| pair[1] >= pair[0]));
    for ((tau, ramsey), echo) in taus.iter().zip(ramsey).zip(echo) {
        println!("  T2 wait={tau:6.0} ns: Ramsey P(1) = {ramsey:.3}, echo P(1) = {echo:.3}");
    }
    Ok(())
}
