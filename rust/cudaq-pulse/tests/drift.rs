// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    S, Time,
    system::{
        QuantumSystem,
        drift::{
            ConstantRate, Drift, DriftLaw, DriftParameter, LogWalk, OrnsteinUhlenbeck,
            ParameterDrift, QuditParameter, RandomWalk, ReadoutParameter, Telegraph,
        },
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    law_display: Vec<String>,
    telegraphs: Vec<TelegraphCase>,
    ou: Vec<OuCase>,
    parameter_defaults: ParameterDefaults,
}

#[derive(Deserialize)]
struct ParameterDefaults {
    seed: u128,
    points: Vec<[f64; 4]>,
    snapshot: String,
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
fn seeded_law_properties_and_display_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let time = Time::from_ratio(1_230_001.into(), 1000.into())?;
    let field = DriftParameter::Qudit(0, QuditParameter::FrequencyHz);
    let telegraph = Telegraph::seeded_for(42, field, 0.25, time.clone())?;
    let mean_reverting = OrnsteinUhlenbeck::seeded_for(42, field, 20e3, time.clone())?;
    let walk = RandomWalk::seeded(42, field, 12.5, time.clone())?;
    let log_walk = LogWalk::seeded(42, field, 0.15, time.clone())?;
    let rate = ConstantRate::seeded(42, field, 3e-5, time.clone())?;
    let partial = ParameterDrift::new(
        None,
        Some(DriftLaw::Telegraph {
            low_fraction: 0.25,
            dwell: time.clone(),
        }),
        None,
    )?;

    for stated_time in [
        telegraph.dwell_time(),
        mean_reverting.correlation_time(),
        walk.per(),
        log_walk.per(),
        rate.per(),
    ] {
        assert_eq!(stated_time, &time);
    }
    assert_eq!(telegraph.low_fraction(), 0.25);
    assert_eq!(
        [
            mean_reverting.sigma(),
            walk.sigma(),
            log_walk.sigma(),
            rate.sigma()
        ],
        [20e3, 12.5, 0.15, 3e-5]
    );
    assert_eq!(
        [
            telegraph.to_string(),
            mean_reverting.to_string(),
            walk.to_string(),
            log_walk.to_string(),
            rate.to_string(),
            ParameterDrift::default().to_string(),
            partial.to_string()
        ],
        fixture().law_display.as_slice(),
    );
    Ok(())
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

#[test]
fn parameter_drift_defaults_match_python_frequency_lifetime_and_relative_amplitude()
-> Result<(), Box<dyn std::error::Error>> {
    let expected = fixture().parameter_defaults;
    let system = QuantumSystem::from_dict(&serde_json::json!({
        "format": "cudaq-pulse.system/1",
        "name": "parameter-drift-reference",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0,
            "frequency_hz": 5e9,
            "anharmonicity_hz": -200e6,
            "t1_us": 30.0,
            "t2_star_us": 20.0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.25}
        }]
    }))?;
    let transmon = ParameterDrift::default();
    assert!(matches!(
        transmon.frequency(),
        Some(DriftLaw::OrnsteinUhlenbeck { sigma: 20000.0, .. })
    ));
    assert!(matches!(
        transmon.t1(),
        Some(DriftLaw::Telegraph {
            low_fraction: 0.5,
            ..
        })
    ));
    assert!(matches!(
        transmon.amplitude(),
        Some(DriftLaw::OrnsteinUhlenbeck { sigma: 0.002, .. })
    ));
    assert!(ParameterDrift::new(None, None, None).is_err());
    assert!(ParameterDrift::new(transmon.t1().cloned(), None, None).is_err());
    let frequency_only = ParameterDrift::new(transmon.frequency().cloned(), None, None)?;
    assert_eq!(frequency_only.laws_for(0).count(), 1);

    let drift = Drift::new(transmon.laws_for(0), expected.seed)?;
    let age = S.checked_scale(1.25)?;
    let snapshot = drift.at(&system, &age)?;
    assert_eq!(snapshot.age(), &age);
    assert_eq!(snapshot.to_string(), expected.snapshot);
    for [seconds, frequency, lifetime, amplitude] in expected.points {
        let snapshot = drift.at(&system, &S.checked_scale(seconds)?)?;
        let qudit = &snapshot.true_qudits()[&0];
        assert!((qudit.frequency.compiler_hz() - frequency).abs() < 2e-6);
        assert_eq!(qudit.t1_us.as_f64(), Some(lifetime));
        assert!(
            (qudit
                .drive
                .as_ref()
                .unwrap()
                .amplitude_scale_rad_per_ns
                .unwrap()
                - amplitude)
                .abs()
                < 1e-12
        );
    }
    Ok(())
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
fn drifted_truth_matches_the_python_system_without_changing_the_compile_target()
-> Result<(), Box<dyn std::error::Error>> {
    let reference = nested_fixture().guide;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let drive = DriftParameter::Qudit(0, QuditParameter::FrequencyHz);
    let receiver = DriftParameter::Readout(3, ReadoutParameter::DispersiveShiftHz);
    // Python accepts either order and seeds the history from the calibrated pair.
    let exchange = DriftParameter::CouplingStrength([4, 14]);
    let history = Drift::new(
        [
            (
                drive,
                DriftLaw::OrnsteinUhlenbeck {
                    sigma: 200e3,
                    correlation_time: S.checked_scale(10.0)?,
                },
            ),
            (
                receiver,
                DriftLaw::RandomWalk {
                    sigma: 20e3,
                    per: S.checked_scale(3600.0)?,
                },
            ),
            (
                exchange,
                DriftLaw::OrnsteinUhlenbeck {
                    sigma: 5e4,
                    correlation_time: S.checked_scale(3600.0)?,
                },
            ),
        ],
        5,
    )?;
    assert_eq!(history.seed(), 5);
    assert_eq!(
        history.laws().map(|(field, _)| field).collect::<Vec<_>>(),
        [drive, receiver, exchange]
    );

    let calibrated = system.target()?.canonical_json();
    let before = system.as_dict();
    for &[
        seconds,
        expected_frequency,
        expected_readout,
        expected_coupling,
        _,
    ] in reference.points.iter().rev()
    {
        let snapshot = history.at(&system, &S.checked_scale(seconds)?)?;
        assert!(std::ptr::eq(snapshot.calibrated(), &system));
        let qudits = snapshot.true_qudits();
        let resonator = qudits[&3].readout.as_ref().unwrap();
        let coupling = snapshot
            .true_couplings()
            .iter()
            .find(|c| matches!(c.qudits, [4, 14] | [14, 4]))
            .unwrap();
        assert!((qudits[&0].frequency.compiler_hz() - expected_frequency).abs() < 2e-6);
        assert!(
            (resonator.fields()["dispersive_shift_hz"].as_f64().unwrap() - expected_readout).abs()
                < 1e-7
        );
        assert!((coupling.strength_hz.unwrap() - expected_coupling).abs() < 1e-7);
        assert_eq!(snapshot.true_qudits()[&1], system.qudits()[&1]);
        assert_eq!(snapshot.target()?.canonical_json(), calibrated);
    }
    assert_eq!(system.as_dict(), before);
    assert!(history.at(&system, &S.checked_scale(-1.0)?).is_err());
    Ok(())
}

#[cfg(feature = "macros")]
#[test]
fn drifted_simulation_uses_true_frequencies_with_the_same_recorded_ramsey_pulses()
-> Result<(), Box<dyn std::error::Error>> {
    use std::f64::consts::PI;

    use cudaq_pulse::{
        CompileOptions, compile, kernel,
        simulation::{CpuProgramOptions, SimOptions},
    };

    #[kernel]
    fn ramsey() {
        let mut control = drive_line(&qudit(0)?)?;
        let half_pi = square(40, PI / 40.0)?;
        drive(&mut control, half_pi)?;
        wait(&mut control, 2000)?;
        drive(&mut control, half_pi)?;
    }

    let reference = nested_fixture().guide;
    let calibrated = QuantumSystem::from_dict(&serde_json::json!({
        "name": "drift-probe",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0, "frequency_hz": reference.calibrated[0], "anharmonicity_hz": -184e6,
            "t1_us": 0.0, "t2_star_us": 0.0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}
        }]
    }))?;
    let target = calibrated.target()?;
    let program = compile(&ramsey(&target)?, &CompileOptions::default())?.lower(&[])?;
    let drift = Drift::new(
        [(
            DriftParameter::Qudit(0, QuditParameter::FrequencyHz),
            DriftLaw::OrnsteinUhlenbeck {
                sigma: 200e3,
                correlation_time: S.checked_scale(10.0)?,
            },
        )],
        5,
    )?;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            drive_scale_rad_per_ns: &[1.0],
            ..Default::default()
        },
        shots_count: Some(400),
        dt_ns: Some(0.25),
        seed: Some(5),
        ..Default::default()
    };
    for index in [0, 20, 47, 90] {
        let [seconds, _, _, _, expected] = reference.points[index];
        let snapshot = drift.at(&calibrated, &S.checked_scale(seconds)?)?;
        let result = snapshot.simulate(&program, &options)?;
        let excited = result.level_population(0, 1).unwrap();
        assert!(
            (excited - expected).abs() < 1e-5,
            "{seconds} s: {excited} vs {expected}"
        );
    }
    Ok(())
}

#[cfg(feature = "macros")]
#[test]
fn drifted_simulation_uses_true_iq_receivers_without_changing_compiled_readouts()
-> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::{
        CompileOptions, compile, kernel,
        simulation::{
            CpuProgramOptions, IqAmplifier, IqCallbackModel, IqReceiver, IqResonator, SimOptions,
        },
    };

    #[kernel]
    fn measure() {
        let mut line = readout_line(&qudit(0)?)?;
        let pulse = square(250, 0.05)?;
        readout(&mut line, pulse)?;
    }

    let calibrated = QuantumSystem::from_dict(&serde_json::json!({
        "name": "drift-receiver",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -184e6,
            "t1_us": 0.0, "t2_star_us": 0.0,
            "readout": {
                "kind": "dispersive", "frequency_hz": 6.3e9,
                "dispersive_shift_hz": -2e6, "linewidth_hz": 6.3e6,
                "photons_at_unit_amplitude": 1600.0, "phase_rad": 0.05,
                "delay_ns": 3.0, "loss_db": 0.5,
                "amplifiers": [{"gain_db": 20.0, "noise_temperature_k": 0.5}]
            }
        }]
    }))?;
    let calibration = calibrated.target()?;
    let program = compile(&measure(&calibration)?, &CompileOptions::default())?.lower(&[])?;
    let phase = DriftParameter::Readout(0, ReadoutParameter::PhaseRad);
    let gain = DriftParameter::AmplifierGain(0, 0);
    let drift = Drift::new(
        [phase, gain].map(|parameter| (parameter, DriftLaw::ConstantRate { sigma: 0.3, per: S })),
        5,
    )?;
    let age = S.checked_scale(2.0)?;
    let snapshot = drift.at(&calibrated, &age)?;
    let phase_rad = ConstantRate::seeded(5, phase, 0.3, S)?.at(0.05, &age)?;
    let gain_db = ConstantRate::seeded(5, gain, 0.3, S)?.at(20.0, &age)?;
    assert_ne!(phase_rad, 0.05);
    assert_ne!(gain_db, 20.0);

    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        shots_count: Some(16),
        seed: Some(19),
        iq: true,
        ..Default::default()
    };
    let inferred = snapshot.simulate(&program, &options)?;
    let models = [IqCallbackModel {
        qudit: 0,
        resonator: IqResonator {
            dispersive_shift_hz: -2e6,
            linewidth_hz: 6.3e6,
            photons_at_unit_amplitude: 1600.0,
            efficiency: 0.5,
        },
        receiver: IqReceiver {
            resonator_frequency_hz: Some(6.3e9),
            phase_rad,
            delay_ns: 3.0,
            loss_db: 0.5,
            amplifiers: &[IqAmplifier {
                gain_db,
                noise_temperature_k: 0.5,
            }],
            ..Default::default()
        },
    }];
    let explicit = snapshot.simulate(
        &program,
        &SimOptions {
            iq_callbacks: &models,
            ..options
        },
    )?;
    assert_eq!(inferred.iq()?, explicit.iq()?);
    assert_eq!(inferred.iq()?.len(), 16);
    assert_eq!(
        snapshot.target()?.canonical_json(),
        calibration.canonical_json()
    );
    Ok(())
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
