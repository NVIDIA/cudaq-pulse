// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, ErrorCode, ErrorKind, Kernel, Param, compile, system::QuantumSystem,
};
use serde_json::json;

#[test]
fn bound_waveforms_use_the_targets_memory_limit() {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "small_waveform_memory",
        "model": {"kind": "transmon"},
        "clock_ghz": 1.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {
            "controllers": [{"waveform_memory_samples": 20}],
        },
    }))
    .unwrap();
    let target = system.target().unwrap();
    let kernel = Kernel::new("two_shapes", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let width = Param::<f64>::new(0, "width");
        let fixed = builder.gaussian(20, 0.25, 5.0)?;
        let varied = builder.gaussian(20, 0.25, &width)?;
        builder.drive(&mut line, fixed)?;
        builder.drive(&mut line, varied)
    })
    .unwrap();

    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let same_shape = [Argument::Float(5.0)];
    let distinct_shapes = [Argument::Float(6.0)];
    compiled.lower(&same_shape).unwrap();
    let error = compiled.lower(&distinct_shapes).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(error.error_code(), Some(ErrorCode::LimitExceeded));
    assert!(error.to_string().contains("40 samples"));

    let unchecked = CompileOptions {
        check_program_limits: false,
        ..Default::default()
    };
    compile(&kernel, &unchecked)
        .unwrap()
        .lower(&distinct_shapes)
        .unwrap();
}
