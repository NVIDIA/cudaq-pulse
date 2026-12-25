// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    S,
    system::drift::{OrnsteinUhlenbeck, QuditParameter, Telegraph},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    telegraphs: Vec<TelegraphCase>,
    ou: Vec<OuCase>,
}

#[derive(Deserialize)]
struct TelegraphCase {
    seed: u128,
    qudit: i64,
    calibrated: f64,
    low_fraction: f64,
    dwell_seconds: f64,
    points: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct OuCase {
    seed: u128,
    qudit: i64,
    calibrated: f64,
    sigma: f64,
    correlation_seconds: f64,
    points: Vec<[f64; 2]>,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("../../../tests/parity/drift.json")).unwrap()
}

#[test]
fn telegraph_matches_python_across_windows_in_any_order() {
    for case in fixture().telegraphs {
        let dwell = S.checked_scale(case.dwell_seconds).unwrap();
        let history = Telegraph::seeded(
            case.seed,
            case.qudit,
            QuditParameter::T1Us,
            case.low_fraction,
            dwell,
        )
        .unwrap();
        for [age, expected] in case.points.iter().chain(case.points.iter().rev()).copied() {
            let actual = history
                .at(case.calibrated, &S.checked_scale(age).unwrap())
                .unwrap();
            assert_eq!(actual, expected, "seed {} at {age} s", case.seed);
        }
    }
}

#[test]
fn mean_reverting_history_matches_python_across_bridge_and_grid_points() {
    for case in fixture().ou {
        let correlation = S.checked_scale(case.correlation_seconds).unwrap();
        let history = OrnsteinUhlenbeck::seeded(
            case.seed,
            case.qudit,
            QuditParameter::FrequencyHz,
            case.sigma,
            correlation.clone(),
        )
        .unwrap();
        for [age, expected] in case.points.iter().chain(case.points.iter().rev()).copied() {
            let actual = history
                .at(case.calibrated, &S.checked_scale(age).unwrap())
                .unwrap();
            assert!(
                (actual - expected).abs() < 1e-10 * case.sigma,
                "seed {} at {age} s: Rust {actual:.14}, Python {expected:.14}",
                case.seed
            );
        }

        let independent = OrnsteinUhlenbeck::seeded(
            case.seed,
            case.qudit,
            QuditParameter::T1Us,
            case.sigma,
            correlation,
        )
        .unwrap();
        let age = S.checked_scale(case.points[0][0]).unwrap();
        assert_ne!(
            history.at(case.calibrated, &age).unwrap(),
            independent.at(case.calibrated, &age).unwrap()
        );
    }
}

#[test]
fn invalid_drift_parameters_are_rejected() {
    assert!(Telegraph::seeded(11, 0, QuditParameter::T1Us, 0.0, S).is_err());
    assert!(OrnsteinUhlenbeck::seeded(11, 0, QuditParameter::FrequencyHz, f64::NAN, S).is_err());
    assert!(
        OrnsteinUhlenbeck::seeded(
            11,
            0,
            QuditParameter::FrequencyHz,
            20e3,
            S.checked_scale(0.0).unwrap()
        )
        .is_err()
    );
}
