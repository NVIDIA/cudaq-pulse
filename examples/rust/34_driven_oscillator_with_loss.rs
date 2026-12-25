// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a linear mode with photon loss and compare it to a coherent state.

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, Param, SimOptions, compile, simulate, simulate_sweep,
    simulation::CpuProgramOptions, system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

const AMPLITUDE: f64 = 0.002;
const T1_NS: f64 = 1000.0;

fn arguments(duration_ns: i64) -> [Argument; 2] {
    // This target has two cycles per nanosecond.
    [
        Argument::Integer(2 * duration_ns),
        Argument::Float(AMPLITUDE),
    ]
}

fn simulation_options(levels: &[i64]) -> SimOptions<'_> {
    SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: levels,
            anharmonicity_hz: &[0.0],
            drive_scale_rad_per_ns: &[1.0],
            t1_ns: &[T1_NS],
            t2_ns: &[2.0 * T1_NS],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.5),
        ..SimOptions::default()
    }
}

fn closed_form(duration_ns: f64) -> f64 {
    (AMPLITUDE * T1_NS * (1.0 - (-duration_ns / (2.0 * T1_NS)).exp())).powi(2)
}

fn mean_photons(populations: &[f64]) -> f64 {
    populations
        .iter()
        .enumerate()
        .map(|(level, p)| level as f64 * p)
        .sum()
}

fn main() -> ExampleResult {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "driven-lossy-mode",
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0,
            "label": "mode",
            "frequency_hz": 4.0e9,
            "t1_us": 1.0,
            "t2_star_us": 2.0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
        }],
        "model": {"kind": "oscillator", "levels": {"0": 16}},
    }))?;
    let target = system.target()?;
    let duration = Param::<i64>::new(0, "duration_cycles");
    let amplitude = Param::<f64>::new(1, "amplitude");
    let kernel = Kernel::new("drive_with_loss", &target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        let wave = builder.square(duration.expr(), &amplitude)?;
        builder.drive(&mut drive, wave)
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let durations = [1000, 2000, 4000];
    let driven = simulate_sweep(
        &compiled,
        &[durations.len()],
        durations.map(arguments),
        &simulation_options(&[16]),
    )?;
    for (member, duration) in driven.members().iter().zip(durations) {
        let populations = member.level_populations(0).expect("one simulated mode");
        let photons = mean_photons(&populations);
        let expected = closed_form(duration as f64);
        assert!((photons - expected).abs() < 1e-5);
        let mut poisson = (-expected).exp();
        for (level, p) in populations.iter().enumerate() {
            assert!((p - poisson).abs() < 1e-6);
            poisson *= expected / (level + 1) as f64;
        }
        println!("t = {duration} ns: <n> = {photons:.5} (closed form {expected:.5})");
    }

    let scheduled = compiled.lower(&arguments(4000))?;
    let mut error = f64::INFINITY;
    for levels in [6, 8, 12, 16, 20] {
        let result = simulate(&scheduled, &simulation_options(&[levels]))?;
        let populations = result.level_populations(0).expect("one simulated mode");
        let current = (mean_photons(&populations) - closed_form(4000.0)).abs();
        assert!(current <= error);
        if levels == 16 {
            assert!(current < 1e-5);
        }
        error = current;
        let tail = populations.last().unwrap();
        println!("{levels:2} levels: highest level holds {tail:.1e}, <n> off by {error:.1e}");
    }
    Ok(())
}
