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

#[test]
fn golden_section_rejects_malformed_packed_state() {
    let valid = [0.0, 4.0, 1.0, 3.0, f64::NAN, f64::INFINITY, 0.01];
    for (slot, value, diagnostic) in [
        (0, 5.0, "the search interval"),
        (1, f64::INFINITY, "the search interval"),
        (2, -1.0, "points must lie inside the interval"),
        (3, 0.5, "points must lie inside the interval"),
        (6, 0.0, "positive and finite"),
        (6, f64::NAN, "positive and finite"),
    ] {
        let mut malformed = valid;
        malformed[slot] = value;
        let error = GoldenSection::from_floats(&malformed).unwrap_err();
        assert!(
            error.to_string().contains(diagnostic),
            "slot {slot} set to {value:?}: {error}"
        );
    }
    assert!(GoldenSection::from_floats(&valid[..6]).is_err());
    let padded = [valid.as_slice(), &[99.0]].concat();
    let restored = GoldenSection::from_floats(&padded).unwrap();
    assert_eq!(
        restored.as_floats().map(f64::to_bits),
        valid.map(f64::to_bits)
    );
}

#[test]
fn nelder_mead_rejects_malformed_packed_state() {
    // One dimension gives two vertices and two costs before the stage.
    let valid = [
        0.0,
        1.0,
        f64::INFINITY,
        f64::NAN,
        0.0,
        1.0,
        0.0,
        0.0,
        f64::NAN,
    ];
    for (slot, value, diagnostic) in [
        (4, 5.0, "invalid stage"),
        (4, 1.5, "invalid stage"),
        (4, f64::NAN, "invalid stage"),
        (5, 0.5, "invalid coordinates, index or tolerance"),
        (5, -1.0, "invalid coordinates, index or tolerance"),
        (5, 2.0, "invalid coordinates, index or tolerance"),
        (6, -0.01, "invalid coordinates, index or tolerance"),
        (6, f64::INFINITY, "invalid coordinates, index or tolerance"),
        (0, f64::NAN, "invalid coordinates, index or tolerance"),
        (
            7,
            f64::NEG_INFINITY,
            "invalid coordinates, index or tolerance",
        ),
    ] {
        let mut malformed = valid;
        malformed[slot] = value;
        let error = NelderMead::from_floats(&malformed, 1).unwrap_err();
        assert!(
            error.to_string().contains(diagnostic),
            "slot {slot} set to {value:?}: {error}"
        );
    }
    assert!(NelderMead::from_floats(&valid[..8], 1).is_err());
    assert!(NelderMead::from_floats(&valid, 0).is_err());
    for dim in [usize::MAX, usize::MAX / 2] {
        assert_eq!(NelderMead::size(dim), None);
        let error = NelderMead::from_floats(&valid, dim).unwrap_err();
        assert!(error.to_string().contains("dimension is too large"));
    }
    let padded = [valid.as_slice(), &[99.0]].concat();
    let restored = NelderMead::from_floats(&padded, 1).unwrap();
    assert_eq!(
        restored
            .as_floats()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        valid.map(f64::to_bits)
    );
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
