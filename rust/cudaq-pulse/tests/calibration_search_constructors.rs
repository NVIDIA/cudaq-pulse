// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::classical::calibration::{
    GoldenSection, NelderMead, golden_section_step, nelder_mead_step,
};
use serde_json::Value;

#[test]
fn typed_calibration_search_constructors_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_search_constructors.json"
    ))
    .unwrap();

    let golden = GoldenSection::new(-2.0, 4.0, -0.5, 2.0, 0.4, 3.0, 0.01).unwrap();
    assert_floats(&golden.as_floats(), &fixture["golden"]["state"]);
    let (next_state, point, done) = golden_section_step(golden, 0.5);
    assert_floats(&next_state.as_floats(), &fixture["golden"]["next_state"]);
    assert!((point - fixture["golden"]["point"].as_f64().unwrap()).abs() < 1e-13);
    assert_eq!(done, fixture["golden"]["done"].as_bool().unwrap());

    let nelder = NelderMead::new(
        vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![1.0, 1.0]],
        vec![3.0, 2.0, 4.0],
        1,
        2,
        vec![2.0, -1.0],
        1.25,
        0.02,
    )
    .unwrap();
    for (name, cost) in [("nelder_expansion", 0.5), ("nelder_contraction", 5.0)] {
        let expected = &fixture[name];
        assert_floats(&nelder.as_floats(), &expected["state"]);
        let (next_state, point, done) = nelder_mead_step(nelder.clone(), cost);
        assert_floats(&next_state.as_floats(), &expected["next_state"]);
        assert_floats(&point, &expected["point"]);
        assert_eq!(done, expected["done"].as_bool().unwrap());
    }

    assert!(GoldenSection::new(-2.0, 4.0, -3.0, 2.0, 0.4, 3.0, 0.01).is_err());
    assert!(NelderMead::new(vec![vec![0.0]], vec![0.0], 0, 0, vec![0.0], 0.0, 0.01).is_err());
}

#[test]
fn nelder_mead_ignores_cost_after_convergence() {
    let state = NelderMead::start(&[1.0], 0.001, 0.01).unwrap();
    let (state, _, done) = nelder_mead_step(state, 0.0);
    assert!(!done);
    let (mut state, best, done) = nelder_mead_step(state, 1.0);
    assert!(done);
    let floats = |state: &NelderMead| {
        state
            .as_floats()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let converged = floats(&state);
    for cost in [-1.0, f64::NAN] {
        let (updated, point, done) = nelder_mead_step(state, cost);
        assert!(done);
        assert_eq!(point, best);
        assert_eq!(floats(&updated), converged);
        state = updated;
    }
}

fn assert_floats(actual: &[f64], expected: &Value) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (&actual, value) in actual.iter().zip(expected) {
        if let Some(expected) = value.as_f64() {
            assert!((actual - expected).abs() < 1e-13, "{actual} != {expected}");
        } else {
            assert!(actual.is_nan());
        }
    }
}
