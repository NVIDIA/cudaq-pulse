// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{ErrorKind, system::QuantumSystem};
use serde_json::{Value, json};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn checked_qudit_lookups_match_python() {
    let system = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [4, 5],
    }))
    .unwrap();
    assert_eq!(system.qudit_at(0).unwrap().index, 4);
    assert_eq!(system.qudit_at(-2).unwrap().index, 4);
    assert_eq!(system.qudit_at(-1).unwrap().index, 5);
    assert_eq!(system.qudit_by_label("D6").unwrap().index, 5);
    assert_eq!(system.qudit(0).unwrap().label, "D1");
    assert!(system.qudit(99).is_none());

    let expected: Value = serde_json::from_str(ORACLE).unwrap();
    for (name, kind, python_kind, error) in [
        (
            "lookup_qudit_index",
            ErrorKind::IndexOutOfRange,
            "IndexOutOfRangeError",
            system.qudit_at(2).unwrap_err(),
        ),
        (
            "lookup_qudit_label",
            ErrorKind::NotFound,
            "NotFoundError",
            system.qudit_by_label("d6").unwrap_err(),
        ),
        (
            "lookup_omitted_qudit",
            ErrorKind::NotFound,
            "NotFoundError",
            system.qudit_by_label("D1").unwrap_err(),
        ),
    ] {
        assert_eq!(expected[name]["kind"], python_kind);
        assert_eq!(error.kind(), kind);
        assert_eq!(error.error_code(), None);
        assert_eq!(
            error.to_string(),
            expected[name]["message"].as_str().unwrap()
        );
    }
    let negative = system.qudit_at(isize::MIN).unwrap_err();
    assert_eq!(negative.kind(), ErrorKind::IndexOutOfRange);
    assert!(
        system
            .qudit_by_label("D60")
            .unwrap_err()
            .to_string()
            .contains("did you mean 'D6'?")
    );
    let empty = QuantumSystem::from_dict(&json!({"name": "empty", "qudits": []})).unwrap();
    assert_eq!(
        empty.qudit_at(0).unwrap_err().to_string(),
        "qudit index 0 is out of range: the quantum system has no qudits"
    );
    assert_eq!(
        empty.qudit_by_label("").unwrap_err().to_string(),
        "quantum system 'empty' has no qudit labelled ''; its qudits have no labels"
    );
}
