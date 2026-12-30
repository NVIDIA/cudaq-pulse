// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    error::Error as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use cudaq_pulse::system::{Problem, ProblemKind, QuantumSystem, SystemError};
use serde_json::{Value, json};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn definition_error_summary_matches_python() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["system_definition_message"];
    let problem = Problem {
        path: "readout.gain".into(),
        kind: ProblemKind::Invalid,
        message: "expected a positive gain".into(),
        value: None,
        fix: Some("use a gain above zero".into()),
    };
    for (name, message, problems) in [
        ("custom", "invalid readout settings", vec![problem.clone()]),
        ("default", "", vec![problem.clone()]),
        ("summary_only", "invalid readout settings", Vec::new()),
    ] {
        let error = SystemError::definition_with_message(message, problems.clone());
        assert_eq!(error.to_string(), expected[name].as_str().unwrap());
        assert_eq!(error.problems(), problems);
        assert!(error.location().is_none());
    }
}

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
    assert_eq!(
        error.location().is_none(),
        expected["system_data_type"]["location"].is_null()
    );
    assert_eq!(
        error.problems().len(),
        expected["system_data_type"]["problems"]
            .as_array()
            .unwrap()
            .len()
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
    let error = QuantumSystem::load(array_file).err().unwrap();
    assert!(matches!(error, SystemError::FileDefinition(_)));
    assert!(!error.problems().is_empty());
    assert!(error.location().is_some());
}

#[test]
fn file_problem_locations_and_json_diagnostics_match_python() {
    struct TemporaryDirectory(PathBuf);

    impl Drop for TemporaryDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let path = std::env::temp_dir().join(format!(
        "cudaq-pulse-system-file-diagnostics-{}",
        std::process::id()
    ));
    fs::create_dir(&path).unwrap();
    let directory = TemporaryDirectory(path);
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_system_file_diagnostics.json"
    ))
    .unwrap();

    for (name, case) in fixture.as_object().unwrap() {
        let path = directory.0.join(case["filename"].as_str().unwrap());
        let text = case["text"].as_str().unwrap();
        fs::write(&path, text).unwrap();
        let error = QuantumSystem::load(&path).err().unwrap();
        let mut output = Vec::new();
        let status = cudaq_pulse::doctor::run(
            [
                std::ffi::OsStr::new("--json"),
                std::ffi::OsStr::new("--system"),
                path.as_os_str(),
            ],
            &mut output,
        )
        .unwrap();
        assert_eq!(status, 1, "{name}");
        let doctor: Value = serde_json::from_slice(&output).unwrap();
        let reported = doctor["problems"].as_array().unwrap();
        fs::write(&path, "").unwrap();
        let expected = case["problems"].as_array().unwrap();
        let located = error.located_problems().collect::<Vec<_>>();
        assert_eq!(error.problems().len(), expected.len(), "{name}: {error}");
        assert_eq!(located.len(), expected.len(), "{name}: {error}");
        assert_eq!(reported.len(), expected.len(), "{name}: {doctor}");
        assert_eq!(error.location(), located.first().copied(), "{name}");
        let count = expected.len();
        let noun = if count == 1 { "problem" } else { "problems" };
        let mut displayed = format!("{count} {noun} in quantum system file {}:", path.display());
        for ((found, oracle), reported) in located.iter().zip(expected).zip(reported) {
            assert_eq!(found.file, path.as_path(), "{name}");
            assert_eq!(found.problem.path, oracle["path"], "{name}");
            let expected_source = text.lines().nth(found.line - 1).unwrap_or("").trim();
            assert_eq!(found.source, expected_source, "{name}");
            assert_eq!(
                reported["source"].as_str().unwrap_or(""),
                expected_source,
                "{name}"
            );
            assert_eq!(
                found.line,
                oracle["line"].as_u64().unwrap() as usize,
                "{name}"
            );
            assert_eq!(
                found.column,
                oracle["column"].as_u64().unwrap() as usize,
                "{name}"
            );
            if let Some(message) = oracle["message"].as_str() {
                assert_eq!(found.problem.message, message, "{name}");
            }
            if let Some(value) = oracle.get("value") {
                assert_eq!(found.problem.value.as_ref(), Some(value), "{name}");
            }
            if oracle["value_is_unset"] == true {
                assert_eq!(found.problem.value, None, "{name}");
            }
            displayed.push_str(&format!(
                "\n  {}:{}:{}: {}",
                path.display(),
                found.line,
                found.column,
                found.problem,
            ));
        }
        assert_eq!(error.to_string(), displayed, "{name}");
        assert_eq!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<serde_json::Error>())
                .is_some(),
            serde_json::from_str::<Value>(text).is_err(),
            "{name}",
        );
    }

    let definition =
        serde_json::from_str::<Value>(fixture["layout"]["text"].as_str().unwrap()).unwrap();
    let error = QuantumSystem::from_dict(&definition).err().unwrap();
    assert!(matches!(error, SystemError::Definition(_)));
    assert!(error.location().is_none());
    assert_eq!(error.located_problems().count(), 0);

    let path = directory.0.join("invalid-utf8.json");
    let mut bytes = String::from("{\r\n\"é").into_bytes();
    bytes.extend_from_slice(b"\xff\": 1}");
    fs::write(&path, bytes).unwrap();
    let error = QuantumSystem::load(&path).err().unwrap();
    let location = error.location().unwrap();
    assert_eq!(error.problems().len(), 1);
    assert_eq!(location.file, path.as_path());
    assert_eq!((location.line, location.column), (2, 3));
    assert!(location.problem.message.starts_with("not valid UTF-8:"));
    assert!(error.source().unwrap().is::<std::str::Utf8Error>());
}

#[test]
fn unconfigured_process_system_diagnostic_matches_python() {
    const SYSTEM_ENV: &str = "CUDAQ_PULSE_QUANTUM_SYSTEM";
    if std::env::var_os(SYSTEM_ENV).is_some_and(|spec| !spec.is_empty()) {
        // Run in an isolated process so other tests keep their original environment.
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "unconfigured_process_system_diagnostic_matches_python",
            ])
            .env_remove(SYSTEM_ENV)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }

    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["no_process_system"];
    assert_eq!(expected["kind"], "NoProcessQuantumSystemError");
    let error = QuantumSystem::from_env()
        .err()
        .expect("no environment setting");
    assert!(matches!(error, SystemError::NoProcessSystem));
    assert_eq!(error.to_string(), expected["message"].as_str().unwrap());
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.problems().len(),
        expected["problems"].as_array().unwrap().len()
    );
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
    let metadata = &expected["unknown_system_name"];
    assert_eq!(error.location().is_none(), metadata["location"].is_null());
    assert_eq!(
        error.problems().len(),
        metadata["problems"].as_array().unwrap().len()
    );
    let text = error.to_string();
    assert!(text.starts_with(expected["unknown_system_name"]["message"].as_str().unwrap()));
    assert!(text.ends_with("atom_array, cat_chain, transmon_lattice, transmon_surface17"));
    let lattice = QuantumSystem::from_spec("transmon_lattice:5").unwrap();
    assert_eq!(lattice.layout(), &[0, 1, 2, 3, 4]);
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
