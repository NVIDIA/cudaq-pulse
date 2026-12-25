// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    S,
    system::drift::{
        ConstantRate, DriftParameter, LogWalk, OrnsteinUhlenbeck, QuditParameter, RandomWalk,
        ReadoutParameter, Telegraph,
    },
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

#[derive(Deserialize)]
struct NestedFixture {
    guide: GuideReference,
    walk: Vec<[f64; 2]>,
    log_walk: Vec<[f64; 2]>,
    constant_rate: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct GuideReference {
    calibrated: [f64; 3],
    points: Vec<[f64; 5]>,
}

fn nested_fixture() -> NestedFixture {
    serde_json::from_str(include_str!("../../../tests/parity/nested_drift.json")).unwrap()
}

#[test]
fn named_readout_and_coupling_histories_match_python() {
    let reference = nested_fixture().guide;
    let frequency = OrnsteinUhlenbeck::seeded(
        5,
        0,
        QuditParameter::FrequencyHz,
        200e3,
        S.checked_scale(10.0).unwrap(),
    )
    .unwrap();
    let shift = RandomWalk::seeded(
        5,
        DriftParameter::Readout(3, ReadoutParameter::DispersiveShiftHz),
        20e3,
        S.checked_scale(3600.0).unwrap(),
    )
    .unwrap();
    let coupling = OrnsteinUhlenbeck::seeded_for(
        5,
        DriftParameter::CouplingStrength([14, 4]),
        5e4,
        S.checked_scale(3600.0).unwrap(),
    )
    .unwrap();
    let [f0, chi, g] = reference.calibrated;
    for &[seconds, true_f0, true_chi, true_g, _] in reference.points.iter().rev() {
        let age = S.checked_scale(seconds).unwrap();
        assert!((frequency.at(f0, &age).unwrap() - true_f0).abs() < 2e-6);
        assert!((shift.at(chi, &age).unwrap() - true_chi).abs() < 1e-7);
        assert!((coupling.at(g, &age).unwrap() - true_g).abs() < 1e-7);
    }
}

#[test]
fn brownian_walks_and_constant_rate_match_python_in_any_order() {
    let reference = nested_fixture();
    let walk = RandomWalk::seeded(
        17,
        DriftParameter::Readout(3, ReadoutParameter::DispersiveShiftHz),
        12.5,
        S.checked_scale(0.5).unwrap(),
    )
    .unwrap();
    let noise = LogWalk::seeded(
        71,
        DriftParameter::AmplifierNoiseTemperature(3, 1),
        0.15,
        S.checked_scale(3600.0).unwrap(),
    )
    .unwrap();
    let gain = ConstantRate::seeded(
        71,
        DriftParameter::AmplifierGain(3, 0),
        0.3,
        S.checked_scale(3600.0).unwrap(),
    )
    .unwrap();
    for [age, expected] in reference.walk {
        assert!(
            (walk.at(-4000.0, &S.checked_scale(age).unwrap()).unwrap() - expected).abs() < 1e-8
        );
    }
    for [age, expected] in reference.log_walk {
        assert!((noise.at(3.0, &S.checked_scale(age).unwrap()).unwrap() - expected).abs() < 1e-12);
    }
    for [age, expected] in reference.constant_rate {
        assert!((gain.at(20.0, &S.checked_scale(age).unwrap()).unwrap() - expected).abs() < 1e-12);
    }
}
