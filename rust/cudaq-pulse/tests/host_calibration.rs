// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::classical::calibration::*;
use serde::Deserialize;

type AdaptiveT1Row = (f64, f64, bool, f64, f64, f64, f64, f64);
type BinarySearchRow = (f64, f64, i8, f64, f64, f64, f64, f64, f64, f64, f64);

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
}

fn load() -> Oracle {
    serde_json::from_str(include_str!("../../../tests/parity/host_calibration.json")).unwrap()
}

#[track_caller]
fn equal(actual: f64, expected: f64) {
    let difference = (actual - expected).abs();
    assert!(
        difference <= 1e-12 * expected.abs().max(1.0),
        "Rust {actual:.17e}, Python {expected:.17e}, difference {difference:.17e}"
    );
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
