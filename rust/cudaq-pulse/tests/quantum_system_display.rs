// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::system::{Frequency, Problem, ProblemKind, QuantumSystem, SystemError};
use serde_json::{Value, json};

#[test]
fn system_definition_diagnostic_display_matches_python() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    let single = Problem {
        path: "controllers[0].drives".into(),
        kind: ProblemKind::Invalid,
        message: "no drives are assigned".into(),
        fix: Some("assign a drive line".into()),
    };
    let many = (0..13)
        .map(|index| Problem {
            path: if index == 0 {
                String::new()
            } else {
                format!("lines[{index}]")
            },
            kind: ProblemKind::Invalid,
            message: format!("invalid line Ω{index}"),
            fix: None,
        })
        .collect();
    for (case, error) in [
        ("empty definition report", SystemError::Definition(vec![])),
        (
            "one definition problem",
            SystemError::Definition(vec![single]),
        ),
        ("truncated definition report", SystemError::Definition(many)),
    ] {
        assert_eq!(
            error.to_string(),
            expected[case].as_str().unwrap(),
            "{case}"
        );
    }
}

#[test]
fn unknown_system_diagnostic_display_matches_python() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    for (case, name) in [
        ("unknown system with a suggestion", "transmon_17"),
        (
            "unknown system without a suggestion",
            "unknown \"dev'ice\" Ω",
        ),
    ] {
        let Err(error) = QuantumSystem::from_spec(name) else {
            panic!("{name} unexpectedly resolved to a registered quantum system");
        };
        assert!(matches!(&error, SystemError::UnknownSystem(found) if found == name));
        assert_eq!(
            error.to_string(),
            expected[case].as_str().unwrap(),
            "{case}"
        );
    }
}

#[test]
fn quantum_system_display_uses_the_logical_layout() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    let registered = QuantumSystem::from_spec("transmon_surface17").unwrap();
    assert_eq!(
        registered.to_string(),
        expected["registered system"].as_str().unwrap(),
    );
    let subset = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "lab Ω",
        "qudits": [
            {"index": 0, "frequency_hz": 5e9, "t1_us": 0.0, "t2_star_us": 0.0},
            {"index": 1, "frequency_hz": 5.2e9, "t1_us": 0.0, "t2_star_us": 0.0}
        ],
        "layout": [1],
        "clock_ghz": 1.25
    }))
    .unwrap();
    assert_eq!(
        subset.to_string(),
        expected["inline system with a subset of carriers"]
            .as_str()
            .unwrap(),
    );
    assert_eq!(subset.name(), "lab Ω");
    assert_eq!(subset.layout(), &[1]);
    assert_eq!(subset.qudits().len(), 2);
    assert_eq!(subset.clock_ghz(), 1.25);
    let qudits = [
        (
            "registered qudit handle",
            registered.qudit_handle(3).unwrap(),
        ),
        (
            "qudit handle in a subset layout",
            subset.qudit_handle(-1).unwrap(),
        ),
    ];
    for (case, qudit) in qudits {
        assert_eq!(
            qudit.to_string(),
            expected[case].as_str().unwrap(),
            "{case}"
        );
    }

    let offset = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/offset.system.json"
    ))
    .unwrap();
    let shared = QuantumSystem::from_dict(&offset).unwrap();
    let atom = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/neutral-atom.system.json"
    ))
    .unwrap();
    let local = QuantumSystem::from_dict(&atom).unwrap();
    for (case, owner, index) in [
        ("registered qudit handle", &registered, 3),
        ("qudit handle in a subset layout", &subset, -1),
        ("qudit with a shared frequency reference", &shared, 0),
        ("qudit with its own carrier frequency", &local, 0),
    ] {
        let qudit = owner.qudit_handle(index).unwrap();
        let row = &expected["qudit handle attributes"][case];
        assert_eq!(qudit.carrier(), row["index"].as_i64().unwrap(), "{case}");
        assert_eq!(
            qudit.logical() as u64,
            row["logical"].as_u64().unwrap(),
            "{case}"
        );
        assert_eq!(
            qudit.carrier_kind(),
            row["carrier"].as_str().unwrap(),
            "{case}"
        );
        assert!(std::ptr::eq(qudit.system(), owner), "{case}");
        assert_eq!(
            qudit.system().name(),
            row["system"].as_str().unwrap(),
            "{case}"
        );
        let (frame, hz) = match qudit.dressed_frequency() {
            Frequency::Absolute(hz) => ("absolute", Some(hz)),
            Frequency::Offset(hz) => ("shared_reference", Some(hz)),
            Frequency::OwnCarrier => ("own_carrier", None),
        };
        assert_eq!(frame, row["frame"].as_str().unwrap(), "{case}");
        match (hz, row["hz"].as_f64()) {
            (Some(actual), Some(expected)) => assert!((actual - expected).abs() < 1e-5, "{case}"),
            (None, None) => (),
            _ => panic!("frequency presence differs for {case}"),
        }
    }
}

#[test]
fn physical_qudit_display_matches_python_fields_and_calibrations() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    let mut oscillator: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))
    .unwrap();
    oscillator["qudits"][0]["metadata"] = json!({
        "sample": [true, null, "lab's Ω", 0.0],
        "nested": {"error": false}
    });
    let atom = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/neutral-atom.system.json"
    ))
    .unwrap();
    let offset = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/offset.system.json"
    ))
    .unwrap();
    for (case, system) in [
        (
            "registered physical qudit",
            QuantumSystem::from_spec("transmon_surface17"),
        ),
        (
            "oscillator with transition decay",
            QuantumSystem::from_dict(&oscillator),
        ),
        ("physical qudit on a site", QuantumSystem::from_dict(&atom)),
        (
            "physical qudit with an offset",
            QuantumSystem::from_dict(&offset),
        ),
    ] {
        let system = system.unwrap();
        assert_eq!(
            system.qudit(0).unwrap().to_string(),
            expected[case].as_str().unwrap(),
            "{case}"
        );
    }
}
