// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare static number-number and level-selective couplings of two qutrits.

use std::f64::consts::TAU;

use cudaq_pulse::{
    CompileOptions, Kernel, NS, Scheduled, compile,
    simulation::{Complex64, CpuProgramOptions, DensityResult, SimOptions, simulate},
    system::{QuantumSystem, ResidualZZ},
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

const IDLE_NS: f64 = 200.0;
const LEVELS: usize = 3;
const DIMENSION: usize = LEVELS * LEVELS;

fn idle(program: &Scheduled, terms: &[ResidualZZ]) -> ExampleResult<DensityResult> {
    let start = [Complex64::new(1.0 / LEVELS as f64, 0.0); DIMENSION];
    let result = simulate(
        program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 1],
                level_counts: &[LEVELS as i64; 2],
                anharmonicity_hz: &[-210.0e6; 2],
                residual_zz: terms,
                ..Default::default()
            },
            initial_state_vector: Some(&start),
            // Resolve the anharmonic phases before subtracting the free reference.
            dt_ns: Some(0.002),
            ..Default::default()
        },
    )?;
    Ok(result.density)
}

fn main() -> ExampleResult {
    let qudits = [4.9e9, 5.2e9]
        .into_iter()
        .enumerate()
        .map(|(index, frequency_hz)| {
            json!({
                "index": index,
                "frequency_hz": frequency_hz,
                "anharmonicity_hz": -210.0e6,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
                "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
            })
        })
        .collect::<Vec<_>>();
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "transmon_pair",
        "clock_ghz": 2.0,
        "qudits": qudits,
    }))?;
    let target = system.target()?;
    let kernel = Kernel::new("idle", &target, |builder| {
        let a = builder.qudit(0)?;
        let b = builder.qudit(1)?;
        for qudit in [a, b] {
            let mut line = builder.drive_line(&qudit)?;
            builder.wait(&mut line, NS.checked_scale(IDLE_NS)?)?;
        }
        Ok(())
    })?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(program.duration()?.as_nanoseconds(), IDLE_NS);

    let free = idle(&program, &[])?;
    let selective = ResidualZZ {
        qudits: [0, 1],
        levels: Some([2, 2]),
        rate_hz: -1.5e6,
    };
    let usual = ResidualZZ {
        qudits: [0, 1],
        levels: None,
        rate_hz: 40.0e3,
    };
    for (label, terms) in [
        ("levels = (2, 2)", vec![selective.clone()]),
        ("all excited levels", vec![usual.clone()]),
        ("both terms", vec![usual, selective]),
    ] {
        let shifted = idle(&program, &terms)?;
        for a in 0..LEVELS {
            for b in 0..LEVELS {
                // Carrier 0 is the least significant digit of each pair state.
                let cell = (a + LEVELS * b) * DIMENSION;
                let x = shifted.density()[cell];
                let y = free.density()[cell];
                let phase = (x.imaginary * y.real - x.real * y.imaginary)
                    .atan2(x.real * y.real + x.imaginary * y.imaginary);
                let rate: f64 = terms
                    .iter()
                    .map(|term| match term.levels {
                        None => term.rate_hz * (a * b) as f64,
                        Some(levels) if levels == [a, b] => term.rate_hz,
                        Some(_) => 0.0,
                    })
                    .sum();
                let expected = -TAU * rate * IDLE_NS * 1e-9;
                assert!(
                    (phase - expected).abs() <= 1e-9,
                    "{label} ({a}, {b}): {phase} vs {expected}"
                );
                println!("{label}, |{a},{b}>: {phase:+.4} rad");
            }
        }
    }
    Ok(())
}
