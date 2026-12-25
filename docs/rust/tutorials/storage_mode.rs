// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, NS, Param, SimOptions, Target, compile,
    simulate, simulate_sweep,
    simulation::{Complex64, CpuProgramOptions, DensityResult},
    system::QuantumSystem,
};
use serde_json::json;

const LEVELS: usize = 30;
const FREQUENCY_HZ: f64 = 4.0e9;
const RATE: f64 = 0.1;
const LENGTH_NS: f64 = 40.0;
const TOLERANCE: f64 = 1e-9;

// [docs:target]
fn storage_target(t1_us: f64) -> Result<Target, Box<dyn std::error::Error>> {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "storage-mode",
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "label": "storage", "frequency_hz": FREQUENCY_HZ,
            "t1_us": t1_us, "t2_star_us": 2.0 * t1_us,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
        }],
        "model": {"kind": "oscillator", "levels": {"0": LEVELS}},
    }))?;
    Ok(system.target()?)
}
// [/docs:target]

fn displacement(target: &Target, count: bool) -> BuildResult<Kernel<'_>> {
    Kernel::new("displacement", target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        let pulse = builder.square(NS.checked_scale(LENGTH_NS)?, RATE)?;
        builder.drive(&mut drive, pulse)?;
        if count {
            let mut readout = builder.readout_line(&mode)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let readout_pulse = builder.square(NS.checked_scale(200.0)?, 0.05)?;
            builder.readout(&mut readout, readout_pulse)?;
        }
        Ok(())
    })
}

fn observables(state: &DensityResult) -> (f64, Complex64, f64) {
    let dimension = state.dimension();
    let entries = state.density();
    let mut mean = 0.0;
    let mut amplitude = Complex64::default();
    for level in 1..dimension {
        mean += level as f64 * entries[level * (dimension + 1)].real;
        let coherence = entries[level * dimension + level - 1];
        let weight = (level as f64).sqrt();
        amplitude.real += weight * coherence.real;
        amplitude.imaginary += weight * coherence.imaginary;
    }
    let purity = entries
        .iter()
        .map(|entry| entry.real.powi(2) + entry.imaginary.powi(2))
        .sum();
    (mean, amplitude, purity)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = storage_target(0.0)?;
    docs_snippets::region("target");
    println!("Storage mode with {LEVELS} levels");
    let energy_hz = [0.0, 1.0, 2.0, 3.0].map(|level| level * FREQUENCY_HZ);
    println!("{energy_hz:?}");

    // [docs:displace]
    docs_snippets::region("displace"); // docs:hide
    let physics = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[LEVELS as i64],
            drive_scale_rad_per_ns: &[1.0],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.1),
        ..SimOptions::default()
    };
    let displace =
        compile(&displacement(&target, false)?, &CompileOptions::default())?.lower(&[])?;
    let result = simulate(&displace, &physics)?;
    let (mean, amplitude, purity) = observables(&result.density);
    let expected_mean = (RATE * LENGTH_NS / 2.0).powi(2);
    println!("mean photon number {mean:.6} (|beta|^2 = {expected_mean})");
    println!(
        "<a> = {:.6} {:+.6}i (beta = -2i)",
        amplitude.real, amplitude.imaginary
    );
    println!("purity {purity:.9}");
    // [/docs:displace]
    assert!((mean - expected_mean).abs() < TOLERANCE);
    assert!(amplitude.real.hypot(amplitude.imaginary + 2.0) < TOLERANCE);
    assert!((purity - 1.0).abs() < TOLERANCE);

    // [docs:count]
    docs_snippets::region("count"); // docs:hide
    let count = compile(&displacement(&target, true)?, &CompileOptions::default())?.lower(&[])?;
    let counted = simulate(
        &count,
        &SimOptions {
            shots_count: Some(2000),
            seed: Some(11),
            ..physics
        },
    )?;
    let mut probabilities = [0.0; LEVELS];
    for branch in &counted.branches {
        probabilities[usize::try_from(branch.levels[0])?] = branch.probability;
    }
    let mut poisson = (-expected_mean).exp();
    for (level, probability) in probabilities.into_iter().enumerate() {
        assert!((probability - poisson).abs() < TOLERANCE);
        if level < 8 {
            println!("n = {level}: probability {probability:.4}, Poisson {poisson:.4}");
        }
        poisson *= expected_mean / (level + 1) as f64;
    }
    let shots = counted.records.ok_or("missing photon counts")?;
    let shots_mean = shots.iter().map(|row| row[0] as f64).sum::<f64>() / shots.len() as f64;
    println!("mean of {} shots {shots_mean:.3}", shots.len());
    // [/docs:count]
    assert!((shots_mean - expected_mean).abs() < 0.2);

    // [docs:loss_target]
    docs_snippets::region("loss_target"); // docs:hide
    let t1_us = 1.0;
    let lossy = storage_target(t1_us)?;
    // [/docs:loss_target]

    // [docs:coherent_state]
    docs_snippets::region("coherent_state"); // docs:hide
    let beta = 2.0_f64;
    let mut initial = [Complex64::default(); LEVELS];
    initial[0].real = 1.0;
    for level in 1..LEVELS {
        initial[level].real = initial[level - 1].real * beta / (level as f64).sqrt();
    }
    let norm = initial
        .iter()
        .map(|value| value.real.powi(2))
        .sum::<f64>()
        .sqrt();
    for value in &mut initial {
        value.real /= norm;
    }
    // [/docs:coherent_state]

    // [docs:idle]
    docs_snippets::region("idle"); // docs:hide
    let wait_cycles = Param::<i64>::new(0, "wait_cycles");
    let idle = Kernel::new("idle_mode", &lossy, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        builder.wait(&mut drive, wait_cycles.expr())
    })?;
    let compiled = compile(&idle, &CompileOptions::default())?;
    let waits_ns = [250, 500, 1000];
    let arguments = waits_ns.map(|wait_ns| [Argument::Integer(2 * wait_ns)]);
    let t1_ns = 1000.0 * t1_us;
    let sweep = simulate_sweep(
        &compiled,
        &[waits_ns.len()],
        arguments,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[LEVELS as i64],
                t1_ns: &[t1_ns],
                t2_ns: &[2.0 * t1_ns],
                ..CpuProgramOptions::default()
            },
            initial_state_vector: Some(&initial),
            dt_ns: Some(1.0),
            ..SimOptions::default()
        },
    )?;
    for (wait, result) in waits_ns.into_iter().zip(sweep.members()) {
        let (mean, amplitude, purity) = observables(&result.density);
        let decay = -(wait as f64) / t1_ns;
        let expected_mean = beta.powi(2) * decay.exp();
        let expected_amplitude = beta * (decay / 2.0).exp();
        assert!((mean - expected_mean).abs() < TOLERANCE);
        assert!((amplitude.real - expected_amplitude).hypot(amplitude.imaginary) < TOLERANCE);
        assert!((purity - 1.0).abs() < TOLERANCE);
        println!(
            "t = {wait:6} ns: <n> = {mean:.6} (closed form {expected_mean:.6}), \
             <a> = {:.6} (closed form {expected_amplitude:.6}), purity {purity:.9}",
            amplitude.real,
        );
    }
    // [/docs:idle]
    Ok(())
}
