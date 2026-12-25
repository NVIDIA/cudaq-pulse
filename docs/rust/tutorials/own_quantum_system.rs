// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{env, fs};

use cudaq_pulse::{Gate, GateCalibration, system::QuantumSystem};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:qudits]
    docs_snippets::region("qudits"); // docs:hide
    let x_pulse = json!({
        "gate": "x",
        "duration_ns": 40.0,
        "sigma_ns": 10.0,
        "amplitude": null,
    });
    let qudit_0 = json!({
        "index": 0,
        "frequency_hz": 5.1e9,
        "t1_us": 60.0,
        "t2_star_us": 40.0,
        "anharmonicity_hz": -2.2e8,
        "calibrations": [x_pulse],
    });
    let qudit_1 = json!({
        "index": 1,
        "frequency_hz": 5.3e9,
        "t1_us": 45.0,
        "t2_star_us": 30.0,
        "anharmonicity_hz": -2.1e8,
        "calibrations": [x_pulse],
    });
    // [/docs:qudits]

    // [docs:pair]
    docs_snippets::region("pair"); // docs:hide
    let pair = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "my_pair",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [qudit_0, qudit_1],
        "couplings": [{"qudits": [0, 1], "strength_hz": 3.0e6}],
    }))?;
    println!(
        "<QuantumSystem {} ({} qudits)>",
        pair.name(),
        pair.qudits().len()
    );
    // [/docs:pair]

    // [docs:calibrated]
    docs_snippets::region("calibrated"); // docs:hide
    let target = pair.target()?;
    let Some(GateCalibration::Drag(x_cal)) = target.gate_calibration(0, Gate::X, [0, 1]) else {
        panic!("qudit 0 needs an X calibration");
    };
    println!(
        "{:.1} ns DRAG, amplitude {:.4}",
        x_cal.duration_ns, x_cal.amplitude
    );
    // [/docs:calibrated]

    // [docs:save]
    docs_snippets::region("save"); // docs:hide
    let path = env::temp_dir().join(format!("cudaq-pulse-my-pair-{}.json", std::process::id()));
    let text = serde_json::to_string_pretty(&pair.as_dict())?;
    fs::write(&path, text)?;
    let loaded = QuantumSystem::load(&path)?;
    fs::remove_file(&path)?;
    println!("same system: {}", loaded.as_dict() == pair.as_dict());
    println!("format: {}", loaded.as_dict()["format"].as_str().unwrap());
    // [/docs:save]

    // [docs:validation]
    docs_snippets::region("validation"); // docs:hide
    let mut input = pair.as_dict();
    input["layout"] = json!([0, 99, 99]);
    let Err(error) = QuantumSystem::from_dict(&input) else {
        panic!("the system must reject nonexistent carriers");
    };
    for problem in error.problems() {
        println!("{}: {}", problem.path, problem.message);
    }
    // [/docs:validation]
    Ok(())
}
