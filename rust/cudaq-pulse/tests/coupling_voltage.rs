// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, Error, Param, Target, compile, kernel,
};
use serde_json::{Value, json};

#[test]
fn a_coupling_voltage_limit_uses_every_carrier_of_the_output() {
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/coupling_lines_transmons_wired.json"
    ))
    .unwrap();
    document["coupling_lines"] = json!([
        {
            "controller": 0,
            "qudits": [14],
            "sample_rate": [1, 1],
            "limits": {"amplitude_per_volt": 1.0, "max_volts": 0.5},
        },
        {
            "controller": 0,
            "qudits": [14, 15],
            "sample_rate": [1, 2],
            "limits": {"amplitude_per_volt": -0.52, "max_volts": 0.5, "max_volts_per_ns": 0.61},
        },
    ]);
    let target = Target::from_json(document.to_string()).unwrap();
    #[kernel]
    fn two_coupling_outputs() -> BuildResult<()> {
        let q14 = qudit(14)?;
        let q15 = qudit(15)?;
        let mut flux = coupling_line(&[q14])?;
        let mut exchange = coupling_line(&[q15, q14])?;
        let drive = square(40, 0.31)?;
        drive_coupling(&mut flux, drive)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let drive = square(40, &amplitude)?;
        drive_coupling(&mut exchange, drive)
    }
    let kernel = two_coupling_outputs(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled.lower(&[Argument::Float(0.2)]).unwrap();
    let error = compiled.lower(&[Argument::Float(0.31)]).unwrap_err();
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = error
    else {
        panic!("expected a coupling voltage limit, received {error}");
    };
    assert_eq!(
        violations,
        [
            "line 1 (coupling of qudits 14 and 15): the drive at 0 reaches 0.596154 V; the line plays at most 0.5 V (CouplingLine((14, 15)).max_volts; 0.31 at -0.52 per volt)"
        ],
    );
}
