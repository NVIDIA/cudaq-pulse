// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Let a coherent state lose photons and compare its decay to the closed forms.

mod storage_mode;

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, Param, SimOptions, compile, simulate_sweep,
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::ExampleResult;
use storage_mode::{CPU_TOLERANCE, LEVELS, observables, target};

const BETA: f64 = 2.0;
const T1_US: f64 = 1.0;

fn coherent(beta: f64) -> [Complex64; LEVELS] {
    let mut amplitudes = [Complex64::default(); LEVELS];
    amplitudes[0].real = 1.0;
    for level in 1..LEVELS {
        amplitudes[level].real = amplitudes[level - 1].real * beta / (level as f64).sqrt();
    }
    let norm = amplitudes
        .iter()
        .map(|value| value.real.powi(2))
        .sum::<f64>()
        .sqrt();
    for value in &mut amplitudes {
        value.real /= norm;
    }
    amplitudes
}

fn main() -> ExampleResult {
    let target = target("lossy-storage-mode", T1_US)?;
    let wait_cycles = Param::<i64>::new(0, "wait_cycles");
    let kernel = Kernel::new("idle_mode", &target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        builder.wait(&mut drive, wait_cycles.expr())
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;

    let waits_ns = [250, 500, 1000];
    // The target runs at 2 GHz, so one nanosecond is two cycles.
    let arguments = waits_ns.map(|wait_ns| [Argument::Integer(2 * wait_ns)]);
    let t1_ns = 1000.0 * T1_US;
    let initial = coherent(BETA);
    let result = simulate_sweep(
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
    for (wait_ns, member) in waits_ns.into_iter().zip(result.members()) {
        assert_eq!(member.density.dimension(), LEVELS);
        let (mean, amplitude, purity) = observables(&member.density);
        let decay = -(wait_ns as f64) / t1_ns;
        let expected_mean = BETA.powi(2) * decay.exp();
        let expected_amplitude = BETA * (decay / 2.0).exp();
        assert!((mean - expected_mean).abs() < CPU_TOLERANCE);
        assert!((amplitude.real - expected_amplitude).hypot(amplitude.imaginary) < CPU_TOLERANCE);
        assert!((purity - 1.0).abs() < CPU_TOLERANCE);
        println!(
            "t = {wait_ns:6} ns: <n> = {mean:.6} (closed form {expected_mean:.6}), \
             <a> = {:.6} (closed form {expected_amplitude:.6}), purity {purity:.9}",
            amplitude.real,
        );
    }
    Ok(())
}
