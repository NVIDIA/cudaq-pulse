// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, Error, ErrorCode, ErrorKind, Kernel, Param, Schedule,
    Target, compile, system::QuantumSystem,
};
use serde_json::{Value, json};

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

fn pulse_target(fixture: &str, limits: &[(i64, bool)]) -> Target {
    let targets: Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json")).unwrap();
    let mut target = targets[fixture].clone();
    for (controller, &(max_pulses, runs_loops)) in target["control_system"]["controllers"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(limits)
    {
        controller["limits"]["max_pulses"] = json!(max_pulses);
        let advertised = controller["limits"]["supports"].as_array_mut().unwrap();
        advertised.retain(|cap| cap != "loop");
        if runs_loops {
            advertised.push(json!("loop"));
        }
    }
    Target::from_json(target.to_string()).unwrap()
}

fn limit_message(error: CompileError) -> String {
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = error
    else {
        panic!("expected a controller limit, received {error}");
    };
    let [message]: [String; 1] = violations.try_into().unwrap();
    message
}

#[test]
fn a_nested_loop_counts_first_rounds_or_all_executions() {
    let make = |target: &Target| -> Result<(), CompileError> {
        let kernel = Kernel::new("nested_pulse_train", target, |builder| {
            let qudit = builder.qudit(0)?;
            let mut drive = builder.drive_line(&qudit)?;
            let pulse = builder.square(8, 0.25)?;
            builder.wait(&mut drive, 16)?;
            builder.repeat(0, 1000, 1, |builder| {
                builder.repeat(0, 100, 1, |builder| {
                    builder.drive(&mut drive, pulse)?;
                    builder.wait(&mut drive, 8)?;
                    builder.drive(&mut drive, pulse)?;
                    builder.wait(&mut drive, 8)
                })
            })?;
            builder.drive(&mut drive, pulse)
        })
        .unwrap();
        compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        Ok(())
    };
    make(&pulse_target("single", &[(3, true)])).unwrap();
    let error = make(&pulse_target("single", &[(2, true)])).unwrap_err();
    assert_eq!(
        limit_message(error),
        concat!(
            "controllers[0] (toy.sequencer): 3 drives and readouts, ",
            "a rolled loop's body counted once; the controller holds at most 2"
        )
    );
    let error = make(&pulse_target("single", &[(256, false)])).unwrap_err();
    assert_eq!(
        limit_message(error),
        concat!(
            "controllers[0] (toy.sequencer): 200001 drives and readouts; ",
            "the controller plays at most 256. It does not support 'loop', ",
            "so rolled loops are unrolled for it: the loop of 1000 iterations ",
            "from cycle 16 plays 199998 more"
        )
    );
}

#[test]
fn distinct_controllers_count_their_pulses_in_a_mixed_period_loop() {
    let make = |target: &Target| -> Result<(), CompileError> {
        let kernel = Kernel::new("mixed_periods", target, |builder| {
            let left = builder.qudit(0)?;
            let right = builder.qudit(2)?;
            let mut drive = builder.drive_line(&left)?;
            let mut readout = builder.readout_line(&right)?;
            let short = builder.square(8, 0.25)?;
            let long = builder.square(16, 0.25)?;
            builder.repeat(0, 1000, 1, |builder| {
                builder.drive(&mut drive, short)?;
                builder.readout(&mut readout, long)?;
                Ok(())
            })
        })
        .unwrap();
        let options = CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        };
        compile(&kernel, &options)?.lower(&[])?;
        Ok(())
    };
    make(&pulse_target("clocked", &[(1000, false), (1, true)])).unwrap();
    let error = make(&pulse_target("clocked", &[(1000, false), (999, false)])).unwrap_err();
    assert_eq!(
        limit_message(error),
        concat!(
            "controllers[1] (toy.sequencer): 1000 drives and readouts; ",
            "the controller plays at most 999. It does not support 'loop', ",
            "so rolled loops are unrolled for it: the loop of 1000 iterations ",
            "from cycle 0 plays 999 more"
        )
    );
}

#[test]
fn large_pulse_train_counts_executions_without_expanding() {
    let target = pulse_target("single", &[(1_000_000_000, false)]);
    let kernel = Kernel::new("large_pulse_train", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let pulse = builder.square(8, 0.25)?;
        builder.repeat(0, 1_000_000_001, 1, |builder| {
            builder.drive(&mut line, pulse)
        })
    })
    .unwrap();
    let check = || compile(&kernel, &CompileOptions::default())?.lower(&[]);
    assert_eq!(
        limit_message(check().unwrap_err()),
        concat!(
            "controllers[0] (toy.sequencer): 1000000001 drives and readouts; ",
            "the controller plays at most 1000000000. It does not support 'loop', ",
            "so rolled loops are unrolled for it: the loop of 1000000001 iterations ",
            "from cycle 0 plays 1000000000 more"
        )
    );
}
