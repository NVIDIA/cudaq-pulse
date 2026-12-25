// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Target, compile,
    simulation::{BranchCoverage, Complex64, CpuProgramOptions, SimOptions, simulate},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    target: serde_json::Value,
    cases: Vec<Case>,
}

#[test]
fn active_reset_follows_either_readout_path() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let kernel = Kernel::new("active_reset", &target, |builder| {
        let q = builder.qudit(0)?;
        let mut d = builder.drive_line(&q)?;
        let mut r = builder.readout_line(&q)?;
        let readout = builder.square(32, 0.05)?;
        let measured = builder.readout(&mut r, readout)?;
        builder.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        builder.if_(measured, |builder, excited| {
            if excited {
                let inversion = builder.square(40, std::f64::consts::PI / 20.0)?;
                builder.drive(&mut d, inversion)?;
            }
            Ok(())
        })
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let settings = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        ..CpuProgramOptions::default()
    };
    let vector = [Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0); 2];
    let options = SimOptions {
        program: settings,
        initial_state_vector: Some(&vector),
        shots_count: Some(96),
        seed: Some(7),
        ..SimOptions::default()
    };
    let exact = simulate(&scheduled, &options).unwrap();
    close(exact.level_population(0, 0).unwrap(), 1.0);
    for branch in exact.branches {
        close(branch.probability, 0.5);
    }
    let sampled = simulate(
        &scheduled,
        &SimOptions {
            branches: BranchCoverage::Sampled,
            ..options
        },
    )
    .unwrap();
    close(sampled.level_population(0, 0).unwrap(), 1.0);
    assert_eq!(sampled.records.as_ref().unwrap().len(), 96);
    assert_eq!(sampled.true_records(), sampled.records.as_deref());
    for branch in &sampled.branches {
        let count = sampled
            .records
            .as_ref()
            .unwrap()
            .iter()
            .filter(|row| **row == branch.levels)
            .count();
        close(branch.probability, count as f64 / 96.0);
    }
    assert!(
        simulate(
            &scheduled,
            &SimOptions {
                initial_state_vector: Some(&[Complex64::new(1.0, 0.0); 2]),
                ..options
            },
        )
        .is_err()
    );
}

#[derive(Deserialize)]
struct Case {
    angle: f64,
    measurements: Vec<(i64, Vec<i64>, i64, f64, f64)>,
    branches: Vec<(Vec<i64>, f64, Vec<f64>)>,
    density: Vec<[f64; 2]>,
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9, "{actual} != {expected}");
}

#[test]
fn relaxation_preserves_the_thermal_state() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let kernel = Kernel::new("thermal_wait", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        builder.wait(&mut drive, 200)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let equilibrium = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        t1_ns: &[80.0],
        t2_ns: &[120.0],
        thermal_populations: &[0.2],
        ..CpuProgramOptions::default()
    };
    let options = SimOptions {
        program: equilibrium,
        dt_ns: Some(0.25),
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &options).unwrap();
    close(result.level_population(0, 1).unwrap(), 0.2);
    let mut excited = [Complex64::default(); 4];
    excited[3].real = 1.0;
    let program = CpuProgramOptions {
        initial_density: &excited,
        ..equilibrium
    };
    let result = simulate(&scheduled, &SimOptions { program, ..options }).unwrap();
    close(
        result.level_population(0, 1).unwrap(),
        0.2 + 0.8 * (-100.0_f64 / 80.0).exp(),
    );
}

#[test]
fn expectation_stops_and_readout_match_the_python_ensemble() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let z = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-1.0, 0.0),
    ];
    for case in fixture.cases {
        let kernel = Kernel::new("turn_and_read", &target, |builder| {
            let q = builder.qudit(0)?;
            let mut d = builder.drive_line(&q)?;
            let mut r = builder.readout_line(&q)?;
            let wave = builder.square(40, case.angle / 20.0)?;
            builder.drive(&mut d, wave)?;
            builder.expectation(&[q], "pauli_z")?;
            builder.sync(&mut [(&mut d).into(), (&mut r).into()])?;
            let wave = builder.square(32, 0.05)?;
            builder.readout(&mut r, wave)?;
            builder.expectation(&[q], "pauli_z")?;
            Ok(())
        })
        .unwrap();
        let scheduled = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let result = simulate(
            &scheduled,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    ..CpuProgramOptions::default()
                },
                shots_count: Some(12),
                seed: Some(43),
                expectations: &[(0, &z), (1, &z)],
                ..SimOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.measurements.len(), case.measurements.len());
        for (actual, (readout, iteration, qudit, start, end)) in
            result.measurements.iter().zip(case.measurements)
        {
            assert_eq!(actual.readout, readout);
            assert_eq!(actual.iteration, iteration);
            assert_eq!(actual.qudit, qudit);
            close(actual.start_ns, start);
            close(actual.end_ns, end);
        }
        assert_eq!(result.branches.len(), case.branches.len());
        for (actual, (levels, probability, values)) in result.branches.iter().zip(case.branches) {
            assert_eq!(actual.levels, levels);
            close(actual.probability, probability);
            for (number, expected) in values.into_iter().enumerate() {
                close(actual.values[&(number as i64)].real, expected);
            }
        }
        for (actual, [real, imag]) in result.density.density().iter().zip(case.density) {
            close(actual.real, real);
            close(actual.imaginary, imag);
        }
        assert_eq!(result.records.unwrap().len(), 12);
    }
}
