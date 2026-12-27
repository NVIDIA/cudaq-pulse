// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::ErrorKind;
use cudaq_pulse::classical::calibration::*;
use cudaq_pulse::controller::{OpClass, OpCycles};
use serde::Deserialize;

type AdaptiveT1Row = (f64, f64, bool, f64, f64, f64, f64, f64);
type BinarySearchRow = (f64, f64, i8, f64, f64, f64, f64, f64, f64, f64, f64);
type DecayEstimateRow = (f64, f64, f64, f64, usize, f64, f64, bool);

#[derive(Deserialize)]
struct Oracle {
    t1: Vec<(f64, f64, bool, f64, f64, f64)>,
    adaptive_t1: Vec<AdaptiveT1Row>,
    t1_settings: Vec<[f64; 5]>,
    frequency: Vec<(f64, f64, bool, f64, f64, f64, f64)>,
    ramsey_settings: Vec<(f64, f64, f64, Option<f64>, f64, f64)>,
    binary_search: Vec<BinarySearchRow>,
    probabilities: Vec<[f64; 9]>,
    fringes: Vec<[f64; 8]>,
    bit_counts: Vec<(Vec<u8>, usize)>,
    decay_estimates: Vec<DecayEstimateRow>,
    sparse_phases: Vec<(f64, f64, f64, usize, f64, f64)>,
    pi_train_corrections: Vec<(f64, f64, usize, f64)>,
    ramsey_detunings: Vec<[f64; 4]>,
}

fn load() -> Oracle {
    serde_json::from_str(include_str!("../../../tests/parity/host_calibration.json")).unwrap()
}

#[test]
fn adaptive_t1_observation_preserves_early_return_and_short_circuiting() {
    let input = AdaptiveT1Step {
        shape: 2.0,
        rate: 100.0,
        excited: true,
        wait_ns: -1.0,
        error_1to0: 0.1,
        error_0to1: 0.1,
    };
    let bounds = [10.0, 100.0];
    let (result, operations) = input.measure(0.5, bounds);
    assert_eq!(result, input.evaluate(0.5, bounds));
    assert_eq!(result, [2.0, 100.0, 25.0]);
    assert_eq!(operations.get(OpClass::Compare), Some(4));
    assert_eq!(operations.get(OpClass::Branch), Some(6));
    assert_eq!(operations.total(), 12);
    assert_eq!(
        OpCycles::default()
            .replace(OpClass::Div, 8)
            .cycles_for(&operations),
        Some(19)
    );
}

#[test]
fn calibration_prior_diagnostics_match_python() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    for (name, error) in [
        (
            "calibration_gamma_prior",
            t1_update(-0.0, 10.0, true, 5.0).unwrap_err(),
        ),
        (
            "calibration_gaussian_prior",
            frequency_update(0.0, -1e-5, true, 5.0, 0.0).unwrap_err(),
        ),
    ] {
        assert_eq!(oracle[name]["kind"], "InvalidValueError");
        assert_eq!(error.kind(), ErrorKind::InvalidValue);
        assert_eq!(error.to_string(), oracle[name]["message"].as_str().unwrap());
    }
}

#[track_caller]
fn equal(actual: f64, expected: f64) {
    let difference = (actual - expected).abs();
    assert!(
        difference <= 1e-12 * expected.abs().max(1.0),
        "Rust {actual:.17e}, Python {expected:.17e}, difference {difference:.17e}"
    );
}

#[derive(Deserialize)]
struct SearchOracle {
    golden: SearchCase<f64>,
    simplex: Vec<SimplexCase>,
}

#[derive(Deserialize)]
struct SimplexCase {
    x0: Vec<f64>,
    step: f64,
    tolerance: f64,
    trajectory: SearchCase<Vec<f64>>,
}

#[derive(Deserialize)]
struct SearchCase<P> {
    initial: Vec<Option<f64>>,
    steps: Vec<SearchStep<P>>,
}

#[derive(Deserialize)]
struct SearchStep<P> {
    cost: f64,
    state: Vec<Option<f64>>,
    next: P,
    done: bool,
}

fn check_pack(values: &[f64], expected: &[Option<f64>]) {
    assert_eq!(values.len(), expected.len());
    for (&actual, expected) in values.iter().zip(expected) {
        if let Some(expected) = expected {
            equal(actual, *expected);
        } else {
            assert!(actual.is_nan());
        }
    }
}

fn check_golden_state(state: &GoldenSection, expected: &[Option<f64>]) {
    check_pack(&state.as_floats(), expected);
    check_pack(
        &[
            state.lo(),
            state.hi(),
            state.c(),
            state.d(),
            state.fc(),
            state.fd(),
            state.tolerance(),
        ],
        expected,
    );
}

fn check_simplex_state(state: &NelderMead, expected: &[Option<f64>]) {
    check_pack(&state.as_floats(), expected);
    let mut fields: Vec<_> = state.simplex().flatten().copied().collect();
    fields.extend(state.costs());
    fields.extend([
        f64::from(state.stage()),
        state.index() as f64,
        state.tolerance(),
    ]);
    fields.extend_from_slice(state.trial());
    fields.push(state.trial_cost());
    check_pack(&fields, expected);
}

#[test]
fn optimizer_states_and_steps_match_python() {
    let oracle: SearchOracle = serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_search.json"
    ))
    .unwrap();
    let mut state = GoldenSection::start(0.0, 1.0, 1e-4).unwrap();
    check_golden_state(&state, &oracle.golden.initial);
    let mut final_point = state.next_point();
    for step in oracle.golden.steps {
        let (updated, point, done) = golden_section_step(state, step.cost);
        equal(point, step.next);
        assert_eq!(done, step.done);
        assert_eq!(updated.converged(), step.done);
        equal(
            if done {
                updated.best()
            } else {
                updated.next_point()
            },
            step.next,
        );
        state = GoldenSection::from_floats(&updated.as_floats()).unwrap();
        check_golden_state(&state, &step.state);
        final_point = point;
    }
    let (settled, point, done) = golden_section_step(state, 1000.0);
    assert!(done);
    assert_eq!(point, final_point);
    check_pack(
        &settled.as_floats(),
        &state
            .as_floats()
            .map(|value| (!value.is_nan()).then_some(value)),
    );

    for case in oracle.simplex {
        let dim = case.x0.len();
        let mut state = NelderMead::start(&case.x0, case.step, case.tolerance).unwrap();
        assert_eq!(state.dim(), dim);
        assert_eq!(NelderMead::size(dim), Some(case.trajectory.initial.len()));
        check_simplex_state(&state, &case.trajectory.initial);
        for step in case.trajectory.steps {
            let (updated, next, done) = nelder_mead_step(state, step.cost);
            assert_eq!(next.len(), step.next.len());
            for (actual, &expected) in next.into_iter().zip(&step.next) {
                equal(actual, expected);
            }
            assert_eq!(done, step.done);
            assert_eq!(updated.converged(), step.done);
            let selected = if done {
                updated.best()
            } else {
                updated.next_point()
            };
            assert_eq!(selected.len(), step.next.len());
            for (&actual, &expected) in selected.iter().zip(&step.next) {
                equal(actual, expected);
            }
            state = NelderMead::from_floats(&updated.as_floats(), dim).unwrap();
            check_simplex_state(&state, &step.state);
        }
        assert!(state.converged());
    }
    assert!(GoldenSection::start(1.0, 0.0, 0.01).is_err());
    assert!(GoldenSection::from_floats(&[0.0; 6]).is_err());
    assert!(NelderMead::from_floats(&[0.0; 5], 2).is_err());
    assert!(NelderMead::start(&[], 0.5, 1e-6).is_err());
}

#[test]
fn controller_protocol_estimators_match_python() {
    let oracle = load();
    for (bits, expected) in oracle.bit_counts {
        assert_eq!(count_ones(&bits), expected);
    }
    for (first, second, third, spacing, shots, expected, uncertainty, success) in
        oracle.decay_estimates
    {
        let (actual, sigma, valid) = decay_time(first, second, third, spacing, shots);
        equal(actual, expected);
        equal(sigma, uncertainty);
        assert_eq!(valid, success);
    }
    for (minus, zero, plus, shots, expected, uncertainty) in oracle.sparse_phases {
        let (phase, sigma) = sparse_phase(minus, zero, plus, shots);
        equal(phase, expected);
        equal(sigma, uncertainty);
    }
    for (amplitude, theta, turns, expected) in oracle.pi_train_corrections {
        equal(pi_train_amplitude(amplitude, theta, turns), expected);
    }
    for [mean, theta, wait, expected] in oracle.ramsey_detunings {
        equal(ramsey_detuning(mean, theta, wait), expected);
    }
}

#[test]
fn t1_updates_and_settings_match_python() {
    let data = load();
    for (alpha, beta, excited, wait, shape, rate) in data.t1 {
        let (actual_shape, actual_rate) = t1_update(alpha, beta, excited, wait).unwrap();
        equal(actual_shape, shape);
        equal(actual_rate, rate);
    }
    for (alpha, beta, excited, wait, e10, e01, shape, rate) in data.adaptive_t1 {
        let (actual_shape, actual_rate) = adaptive_t1_update(alpha, beta, excited, wait, e10, e01);
        equal(actual_shape, shape);
        equal(actual_rate, rate);
    }
    for [shape, rate, scale, ideal, adaptive] in data.t1_settings {
        assert_eq!(t1_wait(shape, rate, scale).to_bits(), ideal.to_bits());
        assert_eq!(
            adaptive_t1_wait(shape, rate, scale).to_bits(),
            adaptive.to_bits()
        );
    }
    assert!(matches!(
        t1_update(0.0, 10.0, true, 5.0),
        Err(CalibrationError::GammaPrior { .. })
    ));
}

#[test]
fn frequency_estimators_and_probe_settings_match_python() {
    let data = load();
    for (mean, sigma, excited, wait, phase, after_mean, after_sigma) in data.frequency {
        let (actual_mean, actual_sigma) =
            frequency_update(mean, sigma, excited, wait, phase).unwrap();
        equal(actual_mean, after_mean);
        equal(actual_sigma, after_sigma);
    }
    for (mean, sigma, scale, cap, wait, phase) in data.ramsey_settings {
        let (actual_wait, actual_phase) = ramsey_setting(mean, sigma, scale, cap);
        assert_eq!(actual_wait.to_bits(), wait.to_bits());
        equal(actual_phase, phase);
    }
    for (
        mean,
        sigma,
        outcome,
        wait,
        offset,
        contrast,
        coherence,
        after_mean,
        after_sigma,
        next,
        phase,
    ) in data.binary_search
    {
        let (actual_mean, actual_sigma) =
            binary_search_update(mean, sigma, outcome, wait, offset, contrast, coherence);
        equal(actual_mean, after_mean);
        equal(actual_sigma, after_sigma);
        equal(binary_search_wait(sigma, coherence), next);
        equal(binary_search_phase(mean, wait), phase);
    }
    assert!(matches!(
        frequency_update(0.0, 0.0, true, 5.0, 0.0),
        Err(CalibrationError::GaussianPrior { .. })
    ));
}

#[test]
fn analytic_outcomes_and_three_point_estimators_match_python() {
    let data = load();
    for [
        wait,
        phase,
        detuning,
        t1,
        angle,
        scale,
        survival,
        ramsey,
        rabi,
    ] in data.probabilities
    {
        equal(survival_probability(wait, t1), survival);
        equal(ramsey_probability(wait, phase, detuning), ramsey);
        equal(rabi_probability(angle, scale), rabi);
    }
    for [a, b, c, spacing, theta, delta, decay, phase] in data.fringes {
        equal(three_point_decay(a, b, c, spacing), decay);
        equal(three_point_phase(a, b, c, theta, delta), phase);
    }
    assert_eq!(three_point_decay(0.5, 0.5, 0.5, 20.0), f64::INFINITY);
}
