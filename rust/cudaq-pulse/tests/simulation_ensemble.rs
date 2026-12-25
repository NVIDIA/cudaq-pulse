// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Scheduled, Target, compile,
    simulation::{
        BranchCoverage, Complex64, CpuProgramOptions, ReadoutAssignment, SimOptions,
        SimulationResult, qubit_gate_metrics, simulate,
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    target: serde_json::Value,
    cases: Vec<Case>,
}

#[test]
fn qubit_gate_metrics_rotate_the_output_into_the_requested_reference() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let idle = Kernel::new("gate_reference", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        builder.wait(&mut line, 8)
    })
    .unwrap();
    let program = compile(&idle, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            ..Default::default()
        },
        ..Default::default()
    };
    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let turn = 0.7_f64;
    let identity = [[one, zero], [zero, one]];
    let metrics = qubit_gate_metrics(&program, &options, identity, turn).unwrap();
    let phase_error = (turn / 2.0).sin().powi(2);
    close(metrics.error, 2.0 * phase_error / 3.0);
    close(metrics.leakage, 0.0);
    close(metrics.process_fidelity, 1.0 - phase_error);
    close(metrics.pauli_errors[0], 0.0);
    close(metrics.pauli_errors[1], 0.0);
    close(metrics.pauli_errors[2], phase_error);

    let expected = [[one, zero], [zero, Complex64::new(turn.cos(), -turn.sin())]];
    let metrics = qubit_gate_metrics(&program, &options, expected, turn).unwrap();
    close(metrics.error, 0.0);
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

    let noisy = SimOptions {
        readout_assignments: &[ReadoutAssignment {
            qudit: 0,
            probabilities: &[&[0.8, 0.2], &[0.3, 0.7]],
        }],
        ..options
    };
    let exact = simulate(&scheduled, &noisy).unwrap();
    close(exact.level_population(0, 0).unwrap(), 0.75);
    for (branch, probability) in exact.branches.iter().zip([0.4, 0.1, 0.15, 0.35]) {
        close(branch.probability, probability);
    }
    assert_eq!(exact.branches.len(), 4);
    let correct = exact
        .postselect(|branch| branch.levels == branch.true_levels())
        .unwrap();
    close(correct.acceptance, 0.75);
    close(correct.level_population(0, 0).unwrap(), 1.0);
    assert!(
        correct
            .records
            .as_ref()
            .is_some_and(|records| !records.is_empty())
    );
    assert_eq!(correct.records.as_deref(), correct.true_records());

    let sampled = simulate(
        &scheduled,
        &SimOptions {
            branches: BranchCoverage::Sampled,
            ..noisy
        },
    )
    .unwrap();
    let records = sampled.records.as_ref().unwrap();
    let true_records = sampled.true_records().unwrap();
    assert_eq!(records.len(), 96);
    assert_eq!(true_records.len(), records.len());
    assert!(
        records
            .iter()
            .zip(true_records)
            .any(|(reported, actual)| reported != actual)
    );
    let same = records
        .iter()
        .zip(true_records)
        .filter(|(reported, actual)| reported == actual)
        .count();
    close(sampled.level_population(0, 0).unwrap(), same as f64 / 96.0);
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

#[derive(Deserialize)]
struct Postselection {
    acceptance: f64,
    density: Vec<[f64; 2]>,
    branches: Vec<(Vec<i64>, f64, Vec<f64>)>,
}

fn postselection_program(expectation: bool) -> Scheduled {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let kernel = Kernel::new("measure_twice_and_turn", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut d = builder.drive_line(&qudit)?;
        let mut r = builder.readout_line(&qudit)?;
        for angle in [std::f64::consts::FRAC_PI_3, std::f64::consts::FRAC_PI_2] {
            let waveform = builder.square(40, angle / 20.0)?;
            builder.drive(&mut d, waveform)?;
            builder.sync(&mut [(&mut d).into(), (&mut r).into()])?;
            let waveform = builder.square(32, 0.05)?;
            builder.readout(&mut r, waveform)?;
            builder.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        }
        if expectation {
            builder.expectation(&[qudit], "pauli_z")?;
        }
        let waveform = builder.square(40, std::f64::consts::FRAC_PI_2 / 20.0)?;
        builder.drive(&mut d, waveform)
    })
    .unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn check_postselection(actual: &SimulationResult, expected: &Postselection) {
    close(actual.acceptance, expected.acceptance);
    assert_eq!(actual.branches.len(), expected.branches.len());
    for (branch, (levels, probability, values)) in actual.branches.iter().zip(&expected.branches) {
        assert_eq!(&branch.levels, levels);
        close(branch.probability, *probability);
        for (number, mean) in values.iter().enumerate() {
            close(branch.values[&(number as i64)].real, *mean);
        }
    }
    assert_eq!(actual.density.density().len(), expected.density.len());
    for (entry, [real, imaginary]) in actual.density.density().iter().zip(&expected.density) {
        close(entry.real, *real);
        close(entry.imaginary, *imaginary);
    }
}

#[test]
fn postselection_matches_python_conditional_states_and_acceptance() {
    let expected: std::collections::BTreeMap<String, Postselection> = serde_json::from_str(
        include_str!("../../../tests/parity/simulation_postselect.json"),
    )
    .unwrap();
    let z = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-1.0, 0.0),
    ];
    let result = simulate(
        &postselection_program(true),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..CpuProgramOptions::default()
            },
            shots_count: Some(96),
            seed: Some(7),
            dt_ns: Some(0.05),
            expectations: &[(0, &z)],
            ..SimOptions::default()
        },
    )
    .unwrap();
    let first = result.postselect(|branch| branch.levels[0] == 1).unwrap();
    check_postselection(&first, &expected["first"]);
    let both = first.postselect(|branch| branch.levels[1] == 0).unwrap();
    check_postselection(&both, &expected["both"]);
    close(both.expectation(0).unwrap().real, 1.0);
    assert_eq!(both.measurements, result.measurements);
    assert_eq!(both.times_ns, result.times_ns);
    assert_eq!(both.dims, result.dims);
    assert_eq!(both.qudits, result.qudits);
    let records: Vec<_> = result
        .records
        .as_ref()
        .unwrap()
        .iter()
        .filter(|row| row.as_slice() == [1, 0])
        .cloned()
        .collect();
    assert!(!records.is_empty());
    assert_eq!(both.records, Some(records));
    assert_eq!(both.true_records(), both.records.as_deref());
    assert_eq!(result.acceptance, 1.0);
    assert!(both.postselect(|_| false).is_err());
}

#[test]
fn sampled_postselection_acceptance_counts_kept_shots() {
    let result = simulate(
        &postselection_program(false),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..CpuProgramOptions::default()
            },
            branches: BranchCoverage::Sampled,
            shots_count: Some(128),
            seed: Some(7),
            dt_ns: Some(0.05),
            ..SimOptions::default()
        },
    )
    .unwrap();
    let first = result.postselect(|branch| branch.levels[0] == 1).unwrap();
    let both = first.postselect(|branch| branch.levels[1] == 0).unwrap();
    let records = both.records.as_ref().unwrap();
    assert!(!records.is_empty());
    assert!(records.iter().all(|row| row.as_slice() == [1, 0]));
    close(both.acceptance, records.len() as f64 / 128.0);
    close(both.branches[0].probability, 1.0);

    let mut ambiguous = result;
    let mut duplicate = ambiguous.branches[0].clone();
    duplicate.probability *= 0.25;
    ambiguous.branches[0].probability -= duplicate.probability;
    ambiguous.branches.push(duplicate.clone());
    // The record gives only the observed levels, which both branches share.
    let selected = ambiguous.postselect(|branch| *branch == duplicate).unwrap();
    assert!(selected.records.is_none());
}
