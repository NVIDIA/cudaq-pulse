// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, fs, path::Path};

use cudaq_pulse::{
    Target,
    system::{ProblemKind, QuantumSystem},
};
use serde_json::Value;

const SYSTEMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/parity/systems");

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn compare_derived(actual: &Value, saved: &Value, case: &str) {
    let actual = actual.as_object().unwrap();
    let saved = saved.as_object().unwrap();
    assert_eq!(actual.len(), saved.len(), "{case}");
    for (field, expected) in saved {
        let actual = actual[field].as_array().unwrap();
        let expected = expected.as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{case} {field}");
        for (actual, expected) in actual.iter().zip(expected) {
            let mut actual = actual.clone();
            let mut expected = expected.clone();
            let a = actual["frequency_hz"].take().as_f64().unwrap();
            let e = expected["frequency_hz"].take().as_f64().unwrap();
            assert_eq!(actual, expected, "{case} {field}");
            assert!(
                (a - e).abs() <= 1e-12 * e.abs(),
                "{case} {field} {expected}: got {a}, expected {e}",
            );
        }
    }
}

fn compare_system_fields(actual: &Value, expected: &Value, case: &str) {
    let actual = actual.as_object().unwrap();
    let expected = expected.as_object().unwrap();
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (field, value) in expected {
        assert_eq!(&actual[field], value, "{case} {field}");
    }
}

fn compare_target(actual: &Target, saved: &Value, case: &str) -> String {
    let mut actual: Value = serde_json::from_str(&actual.canonical_json()).unwrap();
    compare_derived(&actual["derived_numeric"], &saved["derived_numeric"], case);
    actual["derived_numeric"] = saved["derived_numeric"].clone();
    compare_system_fields(&actual, saved, case);
    Target::from_json(actual.to_string())
        .unwrap()
        .canonical_json()
}

#[test]
fn inline_systems_match_python() {
    let fixtures = Path::new(SYSTEMS);
    let mut count = 0;
    for entry in fixtures.read_dir().unwrap() {
        let path = entry.unwrap().path();
        let Some(name) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".target.json"))
        else {
            continue;
        };
        count += 1;
        let source = fixtures.join(format!("{name}.json"));
        let normalized = fixtures.join(format!("{name}.system.json"));
        let system = QuantumSystem::load(&source).unwrap_or_else(|error| panic!("{name}: {error}"));
        let bytes = fs::read_to_string(&path).unwrap();
        let saved: Value = serde_json::from_str(&bytes).unwrap();
        let actual = system.target().unwrap();
        assert_eq!(compare_target(&actual, &saved, name), bytes, "{name}");

        let normalized = if normalized.is_file() {
            &normalized
        } else {
            &source
        };
        compare_system_fields(&system.as_dict(), &read_json(normalized), name);
    }
    assert!(count > 0, "no inline system fixtures found");
}

#[test]
fn logical_frame_frequencies_match_python() {
    let fixtures = Path::new(SYSTEMS);
    let saved = read_json(&fixtures.join("frame_frequencies.json"));
    for (name, expected) in saved["registered"].as_object().unwrap() {
        let system = QuantumSystem::from_dict(&serde_json::json!({
            "format": "cudaq-pulse.system/1", "name": name
        }))
        .unwrap();
        let expected: Vec<f64> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(system.qudit_freq(), expected, "{name}");
    }
    for (name, expected) in saved["inline"].as_object().unwrap() {
        let system = QuantumSystem::load(fixtures.join(format!("{name}.json"))).unwrap();
        let expected: Vec<f64> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(system.qudit_freq(), expected, "{name}");
    }
}

#[test]
#[ignore = "nightly run supplies seeded Python oracle cases"]
fn nightly_inline_systems_match_python() {
    let file =
        std::env::var_os("CUDAQ_PULSE_NIGHTLY_SYSTEM_CASES").expect("path of Python oracle cases");
    let cases = read_json(Path::new(&file));
    let cases = cases.as_array().unwrap();
    assert!(!cases.is_empty());
    for (index, case) in cases.iter().enumerate() {
        let input: Value = serde_json::from_str(case["input"].as_str().unwrap()).unwrap();
        let label = format!("{} case {index}", input["name"]);
        let system =
            QuantumSystem::from_dict(&input).unwrap_or_else(|error| panic!("{label}: {error}"));
        let target = system.target().unwrap();
        let saved = Target::from_json(case["target"].to_string()).unwrap();
        assert_eq!(
            compare_target(&target, &case["target"], &label),
            saved.canonical_json(),
            "{label}"
        );
        compare_system_fields(&system.as_dict(), &case["system"], &label);
    }
}

#[test]
fn inline_system_problem_paths_match_python() {
    let problems = read_json(&Path::new(SYSTEMS).join("problems.json"));
    for case in problems.as_array().unwrap() {
        let error = QuantumSystem::from_dict(&case["input"]).err().unwrap();
        let name = case["name"].as_str().unwrap();
        let kind = match case["kind"].as_str() {
            Some("invalid") => ProblemKind::Invalid,
            Some("unsupported") => ProblemKind::Unsupported,
            _ => panic!("{name}: unexpected problem classification"),
        };
        let expected: BTreeSet<_> = case["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        let actual: BTreeSet<_> = error
            .problems()
            .iter()
            .map(|problem| {
                assert_eq!(problem.kind, kind, "{name}: {problem:?}");
                problem.path.as_str()
            })
            .collect();
        assert_eq!(actual, expected, "{name}");
    }
}
