// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::controller::{ProgramCut, Shot, ShotOptions, ShotTones};
use cudaq_pulse::system::QuantumSystem;
use serde_json::{Value, json};

fn system_with_shot(shot: Value) -> Value {
    json!({
        "format": "cudaq-pulse.system/1",
        "name": "shot_settings",
        "qudits": [{"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8,
                    "t1_us": 0.0, "t2_star_us": 0.0}],
        "control_system": {"controllers": [{"shot": shot}]},
    })
}

#[test]
fn shot_settings_round_trip_the_python_controller_dictionary() {
    let settings = ShotOptions {
        overhead: 2000.0,
        result_transfer: 50.0,
        period: Some(1000.0),
        programs_per_shot: Some(3),
        program_gap: Some(0.0),
        tones_across_programs: Some(ShotTones::Restart),
        outcomes_across_programs: true,
        cut_at: ProgramCut::Idle,
    };
    let shot = Shot::new(settings.clone()).unwrap();
    let python = json!({
        "overhead": 2000.0, "result_transfer": 50.0, "period": 1000.0,
        "programs_per_shot": 3, "program_gap": 0.0, "tones_across_programs": "restart",
        "outcomes_across_programs": true, "cut_at": "idle",
    });
    assert_eq!(shot.as_dict(), python);
    assert_eq!(Shot::from_dict(&python).unwrap().options(), &settings);
    assert_eq!(Shot::default().as_dict(), json!({}));

    let system = QuantumSystem::from_dict(&system_with_shot(python.clone())).unwrap();
    assert_eq!(system.controller_shot(0).unwrap(), shot);
    assert_eq!(
        system.as_dict()["control_system"]["controllers"][0]["shot"],
        python
    );
    assert!(system.controller_shot(1).is_none());

    let ordinary = QuantumSystem::from_dict(&system_with_shot(json!({"overhead": 0}))).unwrap();
    assert!(ordinary.controller_shot(0).is_none());
    assert!(
        ordinary.as_dict()["control_system"]["controllers"][0]
            .get("shot")
            .is_none()
    );
    assert_eq!(
        system.target().unwrap().canonical_json(),
        ordinary.target().unwrap().canonical_json()
    );
}

#[test]
fn shot_settings_reject_invalid_controller_fields() {
    for shot in [
        json!([]),
        json!({"overhead": true}),
        json!({"result_transfer": -1.0}),
        json!({"period": 0.0}),
        json!({"program_gap": -1}),
        json!({"programs_per_shot": 0}),
        json!({"programs_per_shot": 1.5}),
        json!({"tones_across_programs": "preserve"}),
        json!({"cut_at": "end"}),
        json!({"outcomes_across_programs": 1}),
        json!({"extra": false}),
    ] {
        assert!(Shot::from_dict(&shot).is_err());
        let Err(error) = QuantumSystem::from_dict(&system_with_shot(shot)) else {
            panic!("system accepted invalid shot settings");
        };
        assert_eq!(
            error.problems()[0].path,
            "control_system.controllers[0].shot"
        );
    }
    assert!(
        Shot::new(ShotOptions {
            overhead: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
}
