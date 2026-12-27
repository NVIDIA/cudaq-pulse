// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::system::{Amplifier, QuantumSystem};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Case {
    case: String,
    system: Value,
    drive: String,
    readout: String,
    properties: Value,
    replacement: String,
    amplifiers: Vec<AmplifierCase>,
}

#[derive(Deserialize)]
struct AmplifierCase {
    gain_db: f64,
    noise_temperature_k: f64,
    text: String,
}

#[test]
fn readout_properties_and_replacement_match_python() {
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/parity/drive_readout_display.json"
    ))
    .unwrap();
    for case in cases {
        let system = QuantumSystem::from_dict(&case.system).unwrap();
        let readout = system.qudit(0).unwrap().readout.as_ref().unwrap();
        let actual = json!({
            "dispersive_shift_hz": readout.dispersive_shift_hz(),
            "linewidth_hz": readout.linewidth_hz(),
            "efficiency": readout.efficiency(),
            "confusion": readout.confusion(),
            "depletion_ns": readout.depletion_ns(),
            "delay_ns": readout.delay_ns(),
            "phase_rad": readout.phase_rad(),
            "loss_db": readout.loss_db(),
            "photons_at_unit_amplitude": readout.photons_at_unit_amplitude(),
        });
        assert_eq!(actual, case.properties, "{}", case.case);

        let updates = json!({"delay_ns": 42.5, "confusion": [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]]});
        let changed = readout.replace(updates.as_object().unwrap()).unwrap();
        assert_eq!(changed.to_string(), case.replacement, "{}", case.case);
        assert_eq!(changed.delay_ns(), 42.5);
        assert_eq!(changed.confusion().unwrap().len(), 3);
        assert_eq!(readout.to_string(), case.readout);
        let invalid = json!({"delay_ns": -1.0});
        assert!(readout.replace(invalid.as_object().unwrap()).is_err());
    }
}

#[test]
fn drive_and_readout_display_match_python() {
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/parity/drive_readout_display.json"
    ))
    .unwrap();
    for case in cases {
        let system = QuantumSystem::from_dict(&case.system)
            .unwrap_or_else(|error| panic!("{}: {error}", case.case));
        let qudit = system.qudit(0).unwrap();
        let readout = qudit.readout.as_ref().unwrap();
        assert_eq!(
            qudit.drive.as_ref().unwrap().to_string(),
            case.drive,
            "{}",
            case.case
        );
        assert_eq!(readout.to_string(), case.readout, "{}", case.case);
        let actual: Vec<_> = readout.amplifiers().collect();
        assert_eq!(actual.len(), case.amplifiers.len(), "{}", case.case);
        for (stage, expected) in actual.into_iter().zip(case.amplifiers) {
            assert_eq!(
                [stage.gain_db, stage.noise_temperature_k],
                [expected.gain_db, expected.noise_temperature_k],
                "{}",
                case.case,
            );
            assert_eq!(stage.to_string(), expected.text, "{}", case.case);
            assert_eq!(
                Amplifier::new(expected.gain_db, expected.noise_temperature_k).to_string(),
                expected.text,
                "{}",
                case.case,
            );
        }
    }
}
