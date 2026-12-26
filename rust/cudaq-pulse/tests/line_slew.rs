// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, Error, Kernel, Param, Target, compile,
    system::QuantumSystem,
};
use serde_json::{Value, json};

fn target(controller: Value) -> Target {
    QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "drive_slew",
        "model": {"kind": "transmon"},
        "clock_ghz": 1.0,
        "qudits": [
            {
                "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
                "t1_us": 0.0, "t2_star_us": 0.0,
            },
            {
                "index": 1, "frequency_hz": 5.1e9, "anharmonicity_hz": -2.0e8,
                "t1_us": 0.0, "t2_star_us": 0.0,
            },
        ],
        "control_system": {"controllers": [controller]},
    }))
    .unwrap()
    .target()
    .unwrap()
}

fn lower(controller: Value, carriers: &[i64], amplitude: f64) -> Result<(), CompileError> {
    let target = target(controller);
    let kernel = Kernel::new("square", &target, |builder| {
        let amplitude = Param::<f64>::new(0, "amplitude");
        for &carrier in carriers {
            let qudit = builder.qudit(carrier)?;
            let mut line = builder.drive_line(&qudit)?;
            let pulse = builder.square(40, &amplitude)?;
            builder.drive(&mut line, pulse)?;
        }
        Ok(())
    })
    .unwrap();
    compile(&kernel, &CompileOptions::default())?.lower(&[Argument::Float(amplitude)])?;
    Ok(())
}

fn violations(error: CompileError) -> Vec<String> {
    match error {
        CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        } => violations,
        other => panic!("expected a controller limit, received {other}"),
    }
}

#[test]
fn a_line_override_and_an_unlimited_line_use_their_own_slew_limits() {
    let expected = [
        "line 1 (drive of qudit 1): the drive at 0 changes by 0.1 per ns from idle at its start; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
        "line 1 (drive of qudit 1): the drive at 0 changes by 0.1 per ns into idle at its end; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
    ];
    for override_value in [json!(0.2), json!("inf")] {
        let controller = json!({
            "max_slew_per_ns": 0.05,
            "drive_lines": [{"qudit": 0, "max_slew_per_ns": override_value}, 1],
            "readout_lines": [0, 1],
        });
        lower(controller.clone(), &[0], 0.1).unwrap();
        lower(controller.clone(), &[0, 1], 0.05).unwrap();
        let error = lower(controller, &[0, 1], 0.1).unwrap_err();
        assert_eq!(violations(error), expected);
    }
    lower(
        json!({"drive_lines": [0, 1], "readout_lines": [0, 1]}),
        &[0, 1],
        0.1,
    )
    .unwrap();

    let universal = lower(json!({"max_slew_per_ns": 0.05}), &[0, 1], 0.1).unwrap_err();
    let all = violations(universal);
    assert_eq!(&all[2..], expected);
    assert_eq!(
        all[0],
        expected[0].replace("line 1 (drive of qudit 1)", "line 0 (drive of qudit 0)")
    );
    assert_eq!(
        all[1],
        expected[1].replace("line 1 (drive of qudit 1)", "line 0 (drive of qudit 0)")
    );
}

#[test]
fn the_controller_sample_rate_sets_the_slew_and_reports_the_line_override() {
    let controller = json!({
        "sample_rate_ghz": 2.0,
        "drive_lines": [{"qudit": 0, "max_slew_per_ns": 0.15}, 1],
        "readout_lines": [0, 1],
    });
    assert_eq!(
        violations(lower(controller, &[0, 1], 0.1).unwrap_err()),
        [
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns from idle at its start; the line drives at most 0.15 per ns (DriveLine.max_slew_per_ns)",
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns into idle at its end; the line drives at most 0.15 per ns (DriveLine.max_slew_per_ns)",
        ],
    );
}

#[test]
fn adjacent_drives_check_the_change_in_the_played_phase() {
    let target = target(json!({"max_slew_per_ns": 0.05}));
    let kernel = Kernel::new("phase_step", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let pulse = builder.square(40, 0.04)?;
        builder.drive(&mut line, pulse)?;
        builder.shift_phase(line.tone(), std::f64::consts::PI)?;
        builder.drive(&mut line, pulse)
    })
    .unwrap();
    let error = compile(&kernel, &CompileOptions::default()).unwrap_err();
    assert_eq!(
        violations(error),
        [
            "line 0 (drive of qudit 0): the drive at 40 changes by 0.08 per ns from the drive at 0 it follows; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)"
        ],
    );
}

#[test]
fn the_largest_change_between_samples_is_checked() {
    let target = target(json!({"max_slew_per_ns": 0.05}));
    let kernel = Kernel::new("sample_step", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let waveform = builder.custom_samples(&[0.02, 0.08, 0.04])?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let error = compile(&kernel, &CompileOptions::default()).unwrap_err();
    assert_eq!(
        violations(error),
        [
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.06 per ns within its envelope; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)"
        ],
    );
}
