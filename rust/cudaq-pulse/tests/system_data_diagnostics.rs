// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use cudaq_pulse::system::{ProblemKind, QuantumSystem, SystemError};
use serde_json::{Value, json};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn system_data_type_matches_python() {
    let expected: Value = serde_json::from_str(ORACLE).unwrap();
    let Err(error) = QuantumSystem::from_dict(&json!([1])) else {
        panic!("an array is not a system definition mapping");
    };
    assert_eq!(expected["system_data_type"]["kind"], "InvalidTypeError");
    assert!(matches!(error, SystemError::InvalidType("list")));
    assert_eq!(
        error.to_string(),
        expected["system_data_type"]["message"].as_str().unwrap()
    );
    for (input, kind) in [
        (Value::Null, "NoneType"),
        (json!(true), "bool"),
        (json!(1), "int"),
        (json!(1.0), "float"),
        (serde_json::from_str("1e999").unwrap(), "float"),
        (serde_json::from_str("99999999999999999999").unwrap(), "int"),
        (json!("system"), "str"),
    ] {
        assert!(matches!(
            QuantumSystem::from_dict(&input),
            Err(SystemError::InvalidType(found)) if found == kind
        ));
    }

    let array_file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/systems/problems.json");
    assert!(matches!(
        QuantumSystem::load(array_file),
        Err(SystemError::Definition(problems)) if !problems.is_empty()
    ));
}

#[test]
fn unknown_system_name_matches_python() {
    let expected: Value = serde_json::from_str(ORACLE).unwrap();
    let Err(error) = QuantumSystem::from_spec("transmon_17") else {
        panic!("transmon_17 is not registered");
    };
    assert_eq!(
        expected["unknown_system_name"]["kind"],
        "UnknownQuantumSystemError"
    );
    assert!(matches!(&error, SystemError::UnknownSystem(name) if name == "transmon_17"));
    let text = error.to_string();
    assert!(text.starts_with(expected["unknown_system_name"]["message"].as_str().unwrap()));
    assert!(text.ends_with("atom_array, cat_chain, transmon_lattice, transmon_surface17"));
    assert!(matches!(
        QuantumSystem::from_spec("transmon_lattice:5"),
        Err(SystemError::Definition(problems))
            if problems.iter().any(|problem| problem.kind == ProblemKind::Unsupported)
    ));
    assert!(matches!(
        QuantumSystem::from_spec("missing-system-test-file.json"),
        Err(SystemError::Io(_))
    ));
    assert!(matches!(
        QuantumSystem::from_dict(&json!({"name": "transmon_17"})),
        Err(SystemError::Definition(_))
    ));
    assert_eq!(
        QuantumSystem::from_spec("transmon_surface17")
            .unwrap()
            .name(),
        "transmon_surface17"
    );
}
