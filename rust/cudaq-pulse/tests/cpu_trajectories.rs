// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, ErrorKind, NS, compile, kernel,
    simulation::{Complex64, ExpectationWeight, SimOptions, simulate},
    system::QuantumSystem,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    system: serde_json::Value,
    shots: usize,
    seed: u64,
    dt_ns: f64,
    times_ns: [f64; 2],
    density: Vec<[f64; 2]>,
    values: Vec<f64>,
    counts: Vec<usize>,
    errors: Vec<f64>,
    postselection: serde_json::Value,
    rare_jump: RareJumpFixture,
}

#[derive(Deserialize)]
struct RareJumpFixture {
    negligible_until_ns: f64,
    allowed_error: f64,
    unresolved_at_ns: f64,
    required_shots: usize,
}

#[test]
fn model_selects_seeded_cpu_trajectories_and_reports_uncertainty() {
    #[kernel]
    fn decay_with_expectations() -> BuildResult<()> {
        let storage = qudit(0)?;
        let mut line = drive_line(&storage)?;
        expectation(&[storage], "centred_population")?;
        wait(&mut line, NS.checked_scale(120.0)?)?;
        expectation(&[storage], "centred_population")?;
        Ok(())
    }

    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/cpu_trajectory.json")).unwrap();
    let target = QuantumSystem::from_dict(&fixture.system)
        .unwrap()
        .target()
        .unwrap();
    let program = compile(
        &decay_with_expectations(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let state = [
        Complex64::default(),
        Complex64::new(1.0, 0.0),
        Complex64::default(),
    ];
    let mut observable = [Complex64::default(); 9];
    observable[0].real = -1.0;
    observable[8].real = 1.0;
    let operators = [(0, observable.as_slice()), (1, observable.as_slice())];
    let options = SimOptions {
        initial_state_vector: Some(&state),
        shots_count: Some(fixture.shots),
        dt_ns: Some(fixture.dt_ns),
        seed: Some(fixture.seed),
        expectations: &operators,
        ..SimOptions::default()
    };
    let missing_count = simulate(
        &program,
        &SimOptions {
            shots_count: None,
            ..options
        },
    )
    .unwrap_err();
    assert!(missing_count.to_string().contains("one per shot"));
    let result = simulate(&program, &options).unwrap();
    assert_eq!(result.trajectory_count(), Some(fixture.shots));
    assert_eq!(result.records.as_ref().unwrap().len(), fixture.shots);
    assert_eq!(result.times_ns, fixture.times_ns);
    assert_eq!(result.density.dimension(), 3);
    let expected = fixture.postselection;
    assert_eq!(expected["branches"], result.branches.len());
    let kept = result.postselect(|_| true).unwrap();
    assert_eq!(kept, result);
    assert_eq!(expected["kept_acceptance"], kept.acceptance);
    let error = result.postselect(|_| false).unwrap_err();
    let rejected = &expected["rejected"];
    assert_eq!(rejected["kind"], "InvalidValueError");
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
    assert!(error.error_code().is_none() && rejected["code"].is_null());
    assert!(error.location().is_none());
    // Python's text, with Rust's note on branches of probability 0.
    let (head, tail) = rejected["exact_message"]
        .as_str()
        .unwrap()
        .split_once("; ")
        .unwrap();
    let message = error.to_string();
    assert!(
        message.starts_with(head) && message.ends_with(tail),
        "{message}"
    );
    for (entry, [real, imaginary]) in result.density.density().iter().zip(fixture.density) {
        assert!((entry.real - real).hypot(entry.imaginary - imaginary) <= 1e-9);
    }
    for number in 0..2 {
        let statistic = result.expectation_statistics(number).unwrap();
        let index = number as usize;
        assert!((statistic.value.real - fixture.values[index]).abs() <= 1e-9);
        assert_eq!(
            statistic.weight,
            ExpectationWeight::Trajectories(fixture.counts[index])
        );
        assert!((statistic.error - fixture.errors[index]).abs() < 2e-5);
    }

    let short = SimOptions {
        program: cudaq_pulse::simulation::CpuProgramOptions {
            window_ns: Some([0.0, 4.0]),
            ..Default::default()
        },
        ..options
    };
    let first = simulate(&program, &short).unwrap();
    assert_eq!(first, simulate(&program, &short).unwrap());
    let other = simulate(
        &program,
        &SimOptions {
            seed: Some(fixture.seed + 1),
            ..short
        },
    )
    .unwrap();
    assert_ne!(first.density, other.density);

    let with_end = |end_ns| SimOptions {
        program: cudaq_pulse::simulation::CpuProgramOptions {
            window_ns: Some([0.0, end_ns]),
            ..options.program
        },
        ..options
    };
    let negligible = simulate(&program, &with_end(fixture.rare_jump.negligible_until_ns))
        .unwrap()
        .expectation_statistics(0)
        .unwrap();
    assert!((negligible.error - fixture.rare_jump.allowed_error).abs() < 2e-5);
    assert!(negligible.error - fixture.errors[0] > 4e-4);
    let error = simulate(&program, &with_end(fixture.rare_jump.unresolved_at_ns))
        .unwrap_err()
        .to_string();
    assert!(error.contains("decay on qudit 0"));
    assert!(error.contains(&format!(
        "use at least {}",
        fixture.rare_jump.required_shots
    )));
}

#[test]
fn larger_cpu_cat_registers_choose_the_same_solver_as_python() {
    #[derive(Deserialize)]
    struct LargeFixture {
        with_density: LargeCase,
        population_only: LargeCase,
        dense: LargeCase,
    }

    #[derive(Deserialize)]
    struct LargeCase {
        system: serde_json::Value,
        shots: Option<usize>,
        seed: u64,
        dt_ns: f64,
        times_ns: [f64; 2],
        dims: [usize; 2],
        initial_basis: usize,
        populations: [Vec<f64>; 2],
        has_density: bool,
    }

    #[kernel]
    fn decay_pair() -> BuildResult<()> {
        let storage = qudit(0)?;
        let buffer = qudit(1)?;
        let mut storage_line = drive_line(&storage)?;
        let mut buffer_line = drive_line(&buffer)?;
        wait(&mut storage_line, NS.checked_scale(40.0)?)?;
        wait(&mut buffer_line, NS.checked_scale(40.0)?)
    }

    let cases: LargeFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/cpu_trajectory_large.json"
    ))
    .unwrap();
    for fixture in [cases.with_density, cases.population_only, cases.dense] {
        let target = QuantumSystem::from_dict(&fixture.system)
            .unwrap()
            .target()
            .unwrap();
        let program = compile(&decay_pair(&target).unwrap(), &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let mut state = vec![Complex64::default(); fixture.dims.iter().product()];
        state[fixture.initial_basis].real = 1.0;
        let result = simulate(
            &program,
            &SimOptions {
                program: cudaq_pulse::simulation::CpuProgramOptions {
                    window_ns: (!fixture.has_density || fixture.shots.is_none())
                        .then_some(fixture.times_ns),
                    ..Default::default()
                },
                initial_state_vector: Some(&state),
                shots_count: fixture.shots,
                dt_ns: Some(fixture.dt_ns),
                seed: Some(fixture.seed),
                ..SimOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.trajectory_count(), fixture.shots);
        assert_eq!(result.times_ns, fixture.times_ns);
        assert_eq!(result.dims, fixture.dims);
        assert_eq!(result.density.dimension(), state.len());
        assert_eq!(result.density.try_density().is_ok(), fixture.has_density);
        if !fixture.has_density {
            assert!(result.density.density().is_empty());
            assert!(result.density.probability(0).is_none());
            assert!(result.code_state(0).is_err());
        }
        for (qudit, expected) in [0, 1].into_iter().zip(fixture.populations) {
            let actual = result.level_populations(qudit).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (left, right) in actual.into_iter().zip(expected) {
                assert!((left - right).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn cpu_trajectories_use_coherent_density_and_non_hermitian_expectations() {
    #[derive(Deserialize)]
    struct CoherentFixture {
        system: serde_json::Value,
        shots: usize,
        seed: u64,
        initial: Vec<[f64; 2]>,
        density: Vec<[f64; 2]>,
        value: [f64; 2],
        error: [f64; 2],
        count: usize,
        mixed_shots: usize,
        mixed_initial: Vec<[f64; 2]>,
        mixed_density: Vec<[f64; 2]>,
    }

    #[kernel]
    fn coherent_expectation() -> BuildResult<()> {
        let storage = qudit(0)?;
        let mut line = drive_line(&storage)?;
        expectation(&[storage], "coherence_operator")?;
        wait(&mut line, NS)
    }

    let fixture: CoherentFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/cpu_trajectory_coherent.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.system)
        .unwrap()
        .target()
        .unwrap();
    let program = compile(
        &coherent_expectation(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();

    let mut observable = [Complex64::default(); 9];
    observable[1] = Complex64::new(2.0, 1.0);
    observable[3] = Complex64::new(1.0, -0.5);
    let operators = [(0, observable.as_slice())];
    let run = |initial: &[[f64; 2]], shots| {
        let initial: Vec<_> = initial
            .iter()
            .map(|&[real, imaginary]| Complex64::new(real, imaginary))
            .collect();
        simulate(
            &program,
            &SimOptions {
                program: cudaq_pulse::simulation::CpuProgramOptions {
                    window_ns: Some([0.0, 0.0]),
                    initial_density: &initial,
                    ..Default::default()
                },
                shots_count: Some(shots),
                seed: Some(fixture.seed),
                expectations: &operators,
                ..SimOptions::default()
            },
        )
        .unwrap()
    };

    let result = run(&fixture.initial, fixture.shots);
    let statistics = result.expectation_statistics(0).unwrap();
    assert_eq!(
        statistics.weight,
        ExpectationWeight::Trajectories(fixture.count)
    );
    assert!((statistics.value.real - fixture.value[0]).abs() < 1e-9);
    assert!((statistics.value.imaginary - fixture.value[1]).abs() < 1e-9);
    let error = result.expectation_error(0).unwrap();
    assert!((error.real - fixture.error[0]).abs() < 2e-5);
    assert!((error.imaginary - fixture.error[1]).abs() < 2e-5);
    for (actual, [real, imaginary]) in result.density.density().iter().zip(fixture.density) {
        assert!((actual.real - real).hypot(actual.imaginary - imaginary) < 1e-9);
    }

    let mixed = run(&fixture.mixed_initial, fixture.mixed_shots);
    assert_eq!(mixed.trajectory_count(), Some(fixture.mixed_shots));
    for (actual, [real, imaginary]) in mixed.density.density().iter().zip(fixture.mixed_density) {
        assert!((actual.real - real).hypot(actual.imaginary - imaginary) < 0.08);
    }
}

#[test]
fn cpu_trajectories_match_python_through_a_shaped_drive() {
    #[derive(Deserialize)]
    struct DrivenFixture {
        system: serde_json::Value,
        shots: usize,
        seed: u64,
        dt_ns: f64,
        times_ns: [f64; 2],
        density: Vec<[f64; 2]>,
        values: [f64; 2],
        counts: [usize; 2],
        errors: [f64; 2],
    }

    #[kernel]
    fn shaped_drive_expectations() -> BuildResult<()> {
        let storage = qudit(0)?;
        let mut line = drive_line(&storage)?;
        expectation(&[storage], "pauli_y")?;
        let wave = gaussian(NS.checked_scale(32.0)?, 0.25, NS.checked_scale(8.0)?)?;
        drive(&mut line, wave)?;
        expectation(&[storage], "pauli_y")?;
        Ok(())
    }

    let fixture: DrivenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/cpu_trajectory_driven.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.system)
        .unwrap()
        .target()
        .unwrap();
    let program = compile(
        &shaped_drive_expectations(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let y = [
        Complex64::default(),
        Complex64::new(0.0, -1.0),
        Complex64::new(0.0, 1.0),
        Complex64::default(),
    ];
    let operators = [(0, y.as_slice()), (1, y.as_slice())];
    let result = simulate(
        &program,
        &SimOptions {
            shots_count: Some(fixture.shots),
            dt_ns: Some(fixture.dt_ns),
            seed: Some(fixture.seed),
            expectations: &operators,
            ..SimOptions::default()
        },
    )
    .unwrap();

    assert_eq!(result.times_ns, fixture.times_ns);
    for (entry, [real, imaginary]) in result
        .density
        .try_density()
        .unwrap()
        .iter()
        .zip(fixture.density)
    {
        assert!((entry.real - real).hypot(entry.imaginary - imaginary) < 2e-6);
    }
    for number in 0..2 {
        let statistic = result.expectation_statistics(number).unwrap();
        let index = number as usize;
        assert!((statistic.value.real - fixture.values[index]).abs() < 2e-6);
        assert_eq!(
            statistic.weight,
            ExpectationWeight::Trajectories(fixture.counts[index])
        );
        assert!((statistic.error - fixture.errors[index]).abs() < 1e-4);
    }
}
