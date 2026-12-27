// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::simulation::{Complex64, CpuInterval, CpuSimulation, simulate_cpu};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    dimension: usize,
    hamiltonian: Vec<[f64; 2]>,
    collapse_operators: Vec<[f64; 2]>,
    drive_operators: Vec<[f64; 2]>,
    initial_density: Vec<[f64; 2]>,
    time_ns: f64,
    steps: usize,
    amplitudes: Vec<f64>,
    density: Vec<[f64; 2]>,
}

fn matrix(values: &[[f64; 2]]) -> Vec<Complex64> {
    values
        .iter()
        .map(|&[re, im]| Complex64::new(re, im))
        .collect()
}

#[test]
fn native_cpu_matches_numpy() {
    let json = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/cpu_simulation.json",
    ));
    for case in serde_json::from_str::<Vec<Case>>(json).unwrap() {
        let interval = if case.steps == 0 {
            CpuInterval::Constant {
                duration_ns: case.time_ns,
                amplitudes: &case.amplitudes,
            }
        } else {
            CpuInterval::Sampled {
                step_ns: case.time_ns,
                steps: case.steps,
                amplitudes: &case.amplitudes,
            }
        };
        let result = simulate_cpu(&CpuSimulation {
            dimension: case.dimension,
            hamiltonian: &matrix(&case.hamiltonian),
            collapse_operators: &matrix(&case.collapse_operators),
            drive_operators: &matrix(&case.drive_operators),
            initial_density: &matrix(&case.initial_density),
            intervals: &[interval],
        })
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(result.density().len(), case.density.len(), "{}", case.name);
        for (actual, [re, im]) in result.density().iter().zip(case.density) {
            let error = (actual.real - re).hypot(actual.imaginary - im);
            let tolerance = 1e-13 + 1e-12 * re.hypot(im);
            assert!(
                error <= tolerance,
                "{}: got {actual:?}, expected [{re}, {im}]",
                case.name
            );
        }
    }
}

#[test]
fn propagates_a_concrete_rabi_schedule() {
    use cudaq_pulse::{
        BuildResult, CompileOptions, Error, ErrorKind, NS, Target, compile, kernel,
        simulation::{CpuProgramOptions, SimOptions, simulate},
    };

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let amplitude = std::f64::consts::FRAC_PI_2 / 20.0;
    #[kernel]
    fn cpu_rabi(amplitude: f64) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let wave = square(NS.checked_scale(20.0)?, amplitude)?;
        drive(&mut line, wave)
    }
    let kernel = cpu_rabi(&target, amplitude).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let result = scheduled
        .propagate_cpu(&CpuProgramOptions {
            modes: &[0],
            level_counts: &[2; 17],
            drive_scale_rad_per_ns: &[1.0; 17],
            ..CpuProgramOptions::default()
        })
        .unwrap();
    assert_eq!(result.dimension(), 2);
    assert!((result.probability(1).unwrap() - 0.5).abs() <= 1e-9);

    let expected_ground = (-std::f64::consts::FRAC_PI_4.powi(2)).exp();
    for dimension in [80, 81] {
        let mut initial = vec![Complex64::default(); dimension * dimension];
        initial[0].real = 1.0;
        let result = scheduled
            .propagate_cpu(&CpuProgramOptions {
                modes: &[0],
                level_counts: &[dimension as i64],
                initial_density: &initial,
                steps: 128,
                ..CpuProgramOptions::default()
            })
            .unwrap();
        assert_eq!(result.dimension(), dimension);
        assert!((result.probability(0).unwrap() - expected_ground).abs() <= 1e-7);
    }

    let oversized = CpuProgramOptions {
        modes: &[0],
        level_counts: &[82],
        ..CpuProgramOptions::default()
    };
    assert_eq!(
        scheduled.propagate_cpu(&oversized).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert!(matches!(
        simulate(
            &scheduled,
            &SimOptions {
                program: oversized,
                ..SimOptions::default()
            }
        ),
        Err(Error::InvalidSimulationInput(_))
    ));
}
