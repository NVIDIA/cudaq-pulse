// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::Path, process::Command};

use serde_json::Value;

#[test]
fn doctor_checks_compilation_cpu_and_the_process_system() {
    let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
        .args(["--allow-no-gpu", "--json"])
        .env("CUDAQ_PULSE_QUANTUM_SYSTEM", "transmon_lattice:4")
        .env_remove("CUDM_RUNTIME_LIB")
        .env_remove("CUDAQ_PULSE_CUDA")
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(output.status.success(), "{report}");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["compiler"]["ok"], true);
    assert_eq!(report["cpu_simulation"]["ok"], true);
    assert_eq!(
        report["process_quantum_system"]["name"],
        "transmon_lattice:4"
    );
    assert_eq!(
        report["process_quantum_system"]["layout"],
        serde_json::json!([0, 1, 2, 3])
    );
}

#[test]
fn doctor_reads_system_files_and_reports_missing_paths() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/systems/surface17-inline.json");
    for (path, code) in [(file.clone(), 0), (file.with_extension("absent.json"), 1)] {
        let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
            .args(["--json", "--system"])
            .arg(path)
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(output.status.code(), Some(code), "{report}");
        assert_eq!(report["exit_code"], code);
        if code == 0 {
            assert_eq!(report["name"], "transmon_surface17");
            assert_eq!(report["layout"].as_array().unwrap().len(), 17);
        } else {
            assert!(
                report["error"]
                    .as_str()
                    .unwrap()
                    .contains("could not read quantum system")
            );
        }
    }
}
