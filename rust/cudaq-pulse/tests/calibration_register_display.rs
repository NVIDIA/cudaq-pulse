// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    classical::calibration::{GoldenSection, NelderMead},
    compiler::Pass,
    simulation::BranchCoverage,
    system::QuantumSystem,
};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_register_display.json"
    ))
    .unwrap()
}

#[test]
fn calibration_and_register_display_match_python() {
    let registered = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
        "calibration": "transmon_surface17",
    }))
    .unwrap();
    let explicit = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "calibration": "transmon_surface17",
        "measurement_run": "2025-flux-tuning",
    }))
    .unwrap();
    let inline: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/measurement-data.json"
    ))
    .unwrap();
    let inline = QuantumSystem::from_dict(&inline).unwrap();

    let register = registered.register(&[1, 0, 1]).unwrap();
    assert_eq!(register.carriers(), [0, 2, 0]);
    let actual = [
        (
            "shipped calibration",
            registered.measurement_calibration().unwrap().to_string(),
        ),
        (
            "explicit measurement run",
            explicit.measurement_calibration().unwrap().to_string(),
        ),
        (
            "inline calibration",
            inline.measurement_calibration().unwrap().to_string(),
        ),
        (
            "empty register",
            registered.register(&[]).unwrap().to_string(),
        ),
        ("logical register", register.to_string()),
    ];
    let expected = golden();
    let expected = expected["calibration and registers"].as_object().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (case, observed) in actual {
        assert_eq!(observed, expected[case].as_str().unwrap(), "{case}");
    }
}

#[test]
fn calibration_search_display_matches_python_wire_states() {
    let initial = GoldenSection::start(-0.0, 1.0, 0.01).unwrap();
    let restored =
        GoldenSection::from_floats(&[0.0, 4.0, 1.25, 2.75, -0.0, f64::INFINITY, 1e-6]).unwrap();
    let one_dimension = NelderMead::start(&[-0.0], 1.0, 0.1).unwrap();
    let two_dimensions = NelderMead::from_floats(
        &[
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0, 0.05, -1.0, 0.25, 0.125,
        ],
        2,
    )
    .unwrap();
    let actual = [
        ("initial golden section", initial.to_string()),
        ("restored golden section", restored.to_string()),
        ("one-dimensional simplex", one_dimension.to_string()),
        ("restored simplex", two_dimensions.to_string()),
    ];
    let expected = golden();
    let expected = expected["calibration searches"].as_object().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (case, observed) in actual {
        assert_eq!(observed, expected[case].as_str().unwrap(), "{case}");
    }
}

#[test]
fn simulation_and_compile_option_display_match_python() {
    let expected = golden();
    let branches = [
        ("ALL", BranchCoverage::All),
        ("SAMPLED", BranchCoverage::Sampled),
    ];
    let names = expected["branches"].as_object().unwrap();
    assert_eq!(branches.len(), names.len());
    for (name, coverage) in branches {
        assert_eq!(coverage.to_string(), names[name].as_str().unwrap());
    }

    let passes = [
        ("VERIFY", Pass::Verify),
        ("FOLD_CONSTANTS", Pass::FoldConstants),
        ("REMOVE_UNUSED", Pass::RemoveUnused),
        ("MERGE_WAITS", Pass::MergeWaits),
        ("SIMPLIFY_CONTROL_FLOW", Pass::SimplifyControlFlow),
        ("FOLD_PHASES", Pass::FoldPhases),
        ("FUSE_PULSES", Pass::FusePulses),
        ("HOIST_LOOP_INVARIANTS", Pass::HoistLoopInvariants),
    ];
    let names = expected["passes"].as_object().unwrap();
    assert_eq!(passes.len(), names.len());
    for (name, pass) in passes {
        assert_eq!(pass.to_string(), names[name].as_str().unwrap());
    }
}
