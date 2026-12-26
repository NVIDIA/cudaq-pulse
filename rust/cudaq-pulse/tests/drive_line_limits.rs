// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, Error, Kernel, KernelBuilder, Param,
    Target, compile, system::QuantumSystem,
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
            {
                "index": 2, "frequency_hz": 5.2e9, "anharmonicity_hz": -2.0e8,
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

fn lower_shifted(controller: Value, carriers: &[i64], shift_hz: f64) -> Result<(), CompileError> {
    let target = target(controller);
    let kernel = Kernel::new("shifted_drive", &target, |builder| {
        let shift = Param::<f64>::new(0, "shift");
        for &carrier in carriers {
            let qudit = builder.qudit(carrier)?;
            let mut line = builder.drive_line(&qudit)?;
            builder.shift_frequency(line.tone(), &shift)?;
            let pulse = builder.square(40, 0.01)?;
            builder.drive(&mut line, pulse)?;
        }
        Ok(())
    })
    .unwrap();
    compile(&kernel, &CompileOptions::default())?.lower(&[Argument::Float(shift_hz)])?;
    Ok(())
}

#[test]
fn frequency_offset_inherits_the_default_and_honors_an_override_or_infinity() {
    for override_value in [json!(6.0e8), json!("inf")] {
        let controller = json!({
            "max_frequency_offset_hz": 4.0e8,
            "drive_lines": [{"qudit": 0, "max_frequency_offset_hz": override_value}, 1],
            "readout_lines": [0, 1],
        });
        lower_shifted(controller.clone(), &[0], 5.0e8).unwrap();
        lower_shifted(controller.clone(), &[0, 1], 4.0e8).unwrap();
        assert_eq!(
            violations(lower_shifted(controller, &[0, 1], 5.0e8).unwrap_err()),
            [
                "line 1 (drive of qudit 1): the drive at 0 plays its tone at 5600000000 Hz, 5e+08 Hz from the line's 5100000000 Hz; the line plays at most 4e+08 Hz from it (Controller.max_frequency_offset_hz)"
            ],
        );
    }
    lower_shifted(
        json!({"drive_lines": [0, 1], "readout_lines": [0, 1]}),
        &[0, 1],
        5.0e8,
    )
    .unwrap();
}

#[test]
fn frequency_offset_can_be_zero_or_set_by_a_drive_line() {
    let zero = json!({"max_frequency_offset_hz": 0.0});
    lower_shifted(zero.clone(), &[0, 1], 0.0).unwrap();
    assert_eq!(
        violations(lower_shifted(zero, &[0, 1], 1.0e6).unwrap_err()),
        [
            "line 0 (drive of qudit 0): the drive at 0 plays its tone at 5001000000 Hz, 1e+06 Hz from the line's 5000000000 Hz; the line plays at most 0 Hz from it (Controller.max_frequency_offset_hz)",
            "line 1 (drive of qudit 1): the drive at 0 plays its tone at 5101000000 Hz, 1e+06 Hz from the line's 5100000000 Hz; the line plays at most 0 Hz from it (Controller.max_frequency_offset_hz)",
        ],
    );
    let override_only = json!({
        "drive_lines": [{"qudit": 0, "max_frequency_offset_hz": 4.0e8}, 1],
        "readout_lines": [0, 1],
    });
    lower_shifted(override_only.clone(), &[0], -3.0e8).unwrap();
    assert_eq!(
        violations(lower_shifted(override_only, &[0], 5.0e8).unwrap_err()),
        [
            "line 0 (drive of qudit 0): the drive at 0 plays its tone at 5500000000 Hz, 5e+08 Hz from the line's 5000000000 Hz; the line plays at most 4e+08 Hz from it (DriveLine.max_frequency_offset_hz)"
        ],
    );
}

#[test]
fn a_named_lines_offset_uses_its_own_transition_frequency() {
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    document["control_system"]["controllers"][0]["limits"]["max_frequency_offset_hz"] =
        json!(5.0e7);
    let target = Target::from_json(document.to_string()).unwrap();
    let kernel = Kernel::new("shift_ef", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line_named(&qudit, "ef")?;
        let shift = Param::<f64>::new(0, "shift");
        builder.shift_frequency(line.tone(), &shift)?;
        let pulse = builder.square(40, 0.01)?;
        builder.drive(&mut line, pulse)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled.lower(&[Argument::Float(0.0)]).unwrap();
    assert_eq!(
        violations(compiled.lower(&[Argument::Float(6.0e7)]).unwrap_err()),
        [
            "drive line 'ef' of qudit 0 (line 0): the drive at 0 plays its tone at 3760973469 Hz, 6e+07 Hz from the line's 3700973469 Hz; the line plays at most 5e+07 Hz from it (Controller.max_frequency_offset_hz)"
        ],
    );
}

#[test]
fn an_offset_limit_requires_the_drive_frequency_to_be_known_before_execution() {
    let run = |controller| {
        let target = target(controller);
        let kernel = Kernel::new("runtime_shift", &target, |builder| {
            let qudit = builder.qudit(0)?;
            let mut line = builder.drive_line(&qudit)?;
            let mut readout = builder.readout_line(&qudit)?;
            let pulse = builder.square(40, 0.01)?;
            let measured = builder.readout(&mut readout, pulse)?;
            builder.sync(&mut [(&mut readout).into(), (&mut line).into()])?;
            let tone = line.tone();
            builder.if_(measured, |builder, measured| {
                if measured {
                    builder.shift_frequency(tone, 1.0e6)?;
                }
                Ok(())
            })?;
            builder.drive(&mut line, pulse)
        })
        .unwrap();
        compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        Ok::<_, CompileError>(())
    };
    assert_eq!(
        violations(run(json!({"max_frequency_offset_hz": 1.0e8})).unwrap_err()),
        [
            "line 0 (drive of qudit 0): the drive at 40 plays a tone whose frequency is not known before it runs; the line plays at most 1e+08 Hz from it (Controller.max_frequency_offset_hz): give it a frequency known when the kernel is lowered, or give the line max_frequency_offset_hz=math.inf (no limit)"
        ],
    );
    run(json!({
        "max_frequency_offset_hz": 1.0e8,
        "drive_lines": [{"qudit": 0, "max_frequency_offset_hz": "inf"}, 1],
        "readout_lines": [0, 1],
    }))
    .unwrap();
}

fn shared_controller(limit: f64, qudits: &[i64]) -> Value {
    json!({
        "drive_lines": [{
            "qudits": qudits,
            "max_concurrent_tones": qudits.len(),
            "max_slew_per_ns": limit,
        }],
        "readout_lines": qudits,
    })
}

fn check_drives(
    controller: Value,
    build: impl FnOnce(&mut KernelBuilder<'_>) -> BuildResult<()>,
) -> Result<(), CompileError> {
    let target = target(controller);
    let kernel = Kernel::new("output_limits", &target, build).unwrap();
    compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    Ok(())
}

fn shared_slew(change: &str, at: &str, others: &str, limit: &str) -> String {
    format!(
        "line 0 (drive of qudit 0): the drive at 0 changes by {change} per ns at its {at} together with the drives of qudit {others} on its output, the sum of its tones; the line drives at most {limit} per ns (DriveLine.max_slew_per_ns)"
    )
}

fn shared_squares(limit: f64, first_amplitude: f64, gap: Option<i64>) -> Result<(), CompileError> {
    check_drives(shared_controller(limit, &[0, 1]), |builder| {
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let mut x = builder.drive_line(&q0)?;
        let mut y = builder.drive_line(&q1)?;
        let first = builder.square(40, first_amplitude)?;
        let second = builder.square(40, 0.1)?;
        if let Some(gap) = gap {
            builder.drive(&mut x, first)?;
            builder.sync(&mut [(&mut x).into(), (&mut y).into()])?;
            if gap > 0 {
                builder.wait(&mut y, gap)?;
            }
        } else {
            builder.sync(&mut [(&mut x).into(), (&mut y).into()])?;
            builder.drive(&mut x, first)?;
        }
        builder.drive(&mut y, second)
    })
}

#[test]
fn squares_on_a_shared_output_add_at_coincident_edges_and_handovers() {
    assert_eq!(
        violations(shared_squares(0.15, 0.1, None).unwrap_err()),
        [
            shared_slew("0.2", "start", "1", "0.15"),
            shared_slew("0.2", "end", "1", "0.15"),
        ],
    );
    assert_eq!(
        violations(shared_squares(0.15, 0.1, Some(0)).unwrap_err()),
        [shared_slew("0.2", "end", "1", "0.15")],
    );
    shared_squares(0.2, 0.1, None).unwrap();
    shared_squares(0.1, 0.1, Some(4)).unwrap();
    assert_eq!(
        violations(shared_squares(0.15, 0.2, None).unwrap_err()),
        [
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns from idle at its start; the line drives at most 0.15 per ns (DriveLine.max_slew_per_ns)".to_owned(),
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.2 per ns into idle at its end; the line drives at most 0.15 per ns (DriveLine.max_slew_per_ns)".to_owned(),
            shared_slew("0.3", "start", "1", "0.15"),
            shared_slew("0.3", "end", "1", "0.15"),
        ],
    );
}

#[test]
fn shared_samples_and_three_tone_steps_match_the_python_diagnostics() {
    let sampled = check_drives(shared_controller(0.1, &[0, 1]), |builder| {
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let mut x = builder.drive_line(&q0)?;
        let mut y = builder.drive_line(&q1)?;
        builder.sync(&mut [(&mut x).into(), (&mut y).into()])?;
        let wave = builder.custom_samples(&[0.02, 0.08, 0.04])?;
        builder.drive(&mut x, wave)?;
        builder.drive(&mut y, wave)
    });
    assert_eq!(
        violations(sampled.unwrap_err()),
        [shared_slew("0.12", "sample 1", "1", "0.1")],
    );

    let three = check_drives(shared_controller(0.12, &[0, 1, 2]), |builder| {
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let q2 = builder.qudit(2)?;
        let mut x = builder.drive_line(&q0)?;
        let mut y = builder.drive_line(&q1)?;
        let mut z = builder.drive_line(&q2)?;
        builder.sync(&mut [(&mut x).into(), (&mut y).into(), (&mut z).into()])?;
        let long = builder.square(40, 0.05)?;
        let short = builder.square(20, 0.05)?;
        builder.drive(&mut x, long)?;
        builder.drive(&mut y, long)?;
        builder.drive(&mut z, short)
    });
    assert_eq!(
        violations(three.unwrap_err()),
        [shared_slew("0.15", "end", "1, 2", "0.12")],
    );
}

#[test]
fn steps_on_opposite_branch_arms_do_not_add_on_a_shared_output() {
    check_drives(shared_controller(0.15, &[0, 1]), |builder| {
        let q0 = builder.qudit(0)?;
        let q1 = builder.qudit(1)?;
        let mut x = builder.drive_line(&q0)?;
        let mut y = builder.drive_line(&q1)?;
        let mut readout = builder.readout_line(&q0)?;
        let probe = builder.square(40, 0.01)?;
        let measured = builder.readout(&mut readout, probe)?;
        builder.sync(&mut [(&mut readout).into(), (&mut x).into(), (&mut y).into()])?;
        let pulse = builder.square(40, 0.1)?;
        builder.if_(measured, |builder, measured| {
            if measured {
                builder.drive(&mut x, pulse)
            } else {
                builder.drive(&mut y, pulse)
            }
        })
    })
    .unwrap();
}

#[test]
fn mixed_analog_violations_are_ordered_by_line_then_limit() {
    let mixed = |controller| {
        check_drives(controller, |builder| {
            let q0 = builder.qudit(0)?;
            let q1 = builder.qudit(1)?;
            let mut x = builder.drive_line(&q0)?;
            let mut y = builder.drive_line(&q1)?;
            builder.shift_frequency(x.tone(), 5.0e8)?;
            builder.shift_frequency(y.tone(), 5.0e8)?;
            builder.sync(&mut [(&mut x).into(), (&mut y).into()])?;
            let pulse = builder.square(40, 0.1)?;
            builder.drive(&mut x, pulse)?;
            builder.drive(&mut y, pulse)
        })
    };
    let offset0 = "line 0 (drive of qudit 0): the drive at 0 plays its tone at 5500000000 Hz, 5e+08 Hz from the line's 5000000000 Hz; the line plays at most 4e+08 Hz from it (Controller.max_frequency_offset_hz)";
    let offset1 = "line 1 (drive of qudit 1): the drive at 0 plays its tone at 5600000000 Hz, 5e+08 Hz from the line's 5100000000 Hz; the line plays at most 4e+08 Hz from it (Controller.max_frequency_offset_hz)";
    assert_eq!(
        violations(
            mixed(json!({
                "max_slew_per_ns": 0.05,
                "max_frequency_offset_hz": 4.0e8,
                "drive_lines": [0, 1],
                "readout_lines": [0, 1],
            }))
            .unwrap_err()
        ),
        [
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns from idle at its start; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
            "line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns into idle at its end; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
            offset0,
            "line 1 (drive of qudit 1): the drive at 0 changes by 0.1 per ns from idle at its start; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
            "line 1 (drive of qudit 1): the drive at 0 changes by 0.1 per ns into idle at its end; the line drives at most 0.05 per ns (Controller.max_slew_per_ns)",
            offset1,
        ],
    );
    let mut shared = shared_controller(0.15, &[0, 1]);
    shared["max_frequency_offset_hz"] = json!(4.0e8);
    assert_eq!(
        violations(mixed(shared).unwrap_err()),
        [
            shared_slew("0.2", "start", "1", "0.15"),
            shared_slew("0.2", "end", "1", "0.15"),
            offset0.to_owned(),
            offset1.to_owned(),
        ],
    );
}
