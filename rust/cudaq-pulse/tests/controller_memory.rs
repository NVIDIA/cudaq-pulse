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

fn target_fixture(fixture: &str) -> Value {
    let targets: Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json")).unwrap();
    targets[fixture].clone()
}

#[test]
fn concrete_waveforms_use_the_targets_envelope_limit() {
    let mut document = target_fixture("single");
    document["control_system"]["controllers"][0]["limits"]["max_amplitude"] = json!(0.5);
    let target = Target::from_json(document.to_string()).unwrap();
    let kernel = Kernel::new("envelope_limit", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let scale = Param::<f64>::new(0, "scale").expr();
        let waveform = builder.square_complex(8, scale.clone() * 0.6, scale * 0.8)?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled.lower(&[Argument::Float(0.5)]).unwrap();
    let message = limit_message(compiled.lower(&[Argument::Float(1.0)]).unwrap_err());
    assert_eq!(
        message,
        concat!(
            "controllers[0] (toy.sequencer): line 0 (drive of qudit 0): the drive at 0 ",
            "peaks at amplitude 1; the controller plays at most 0.5 (Controller.max_amplitude)"
        )
    );
}

fn pulse_target(fixture: &str, limits: &[(i64, bool)]) -> Target {
    let mut target = target_fixture(fixture);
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

#[test]
fn mixed_period_loops_check_waveforms_and_oscillators_per_controller() {
    let make = |scope: &str, first_memory: i64, second_memory: i64, tones: i64| {
        let mut target = target_fixture("clocked");
        let controllers = target["control_system"]["controllers"]
            .as_array_mut()
            .unwrap();
        for controller in controllers.iter_mut() {
            controller["limits"]["max_pulses"] = Value::Null;
        }
        controllers[0]["limits"]["waveform_memory_samples"] = json!(first_memory);
        controllers[0]["limits"]["waveform_memory"] = json!(scope);
        controllers[1]["limits"]["waveform_memory_samples"] = json!(second_memory);
        controllers[1]["limits"]["max_frequencies_per_line"] = json!(tones);
        let target = Target::from_json(target.to_string()).unwrap();
        let kernel = Kernel::new("memory_by_owner", &target, |builder| {
            let a = builder.qudit(0)?;
            let b = builder.qudit(1)?;
            let c = builder.qudit(2)?;
            let mut left = builder.drive_line(&a)?;
            let mut middle = builder.drive_line(&b)?;
            let mut right = builder.drive_line(&c)?;
            let fixed = builder.square(16, 0.25)?;
            let short = builder.gaussian(16, 0.25, 4)?;
            let first = builder.gaussian(24, 0.25, 4)?;
            let second = builder.gaussian(24, 0.25, 5)?;
            builder.repeat(0, 1000, 1, |builder| {
                builder.drive(&mut left, fixed)?;
                builder.drive(&mut middle, short)?;
                builder.set_frequency(right.tone(), 5.6e9)?;
                builder.drive(&mut right, first)?;
                builder.set_frequency(right.tone(), 5.601e9)?;
                builder.drive(&mut right, second)
            })
        })
        .unwrap();
        let options = CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        };
        compile(&kernel, &options)?.lower(&[])?;
        Ok::<(), CompileError>(())
    };
    make("per_line", 16, 48, 2).unwrap();
    make("shared", 32, 48, 2).unwrap();
    assert_eq!(
        limit_message(make("shared", 31, 48, 2).unwrap_err()),
        concat!(
            "controllers[0] (toy.sequencer): its waveforms take 32 samples; ",
            "the controller's shared waveform memory holds 31"
        )
    );
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = make("per_line", 16, 47, 1).unwrap_err()
    else {
        panic!("expected waveform and oscillator limit violations");
    };
    assert_eq!(
        violations,
        [
            "controllers[1] (toy.sequencer): line 2: 2 tone frequencies; the controller holds 1 per line",
            "controllers[1] (toy.sequencer): line 2: its waveforms take 48 samples; the controller's waveform memory holds 47",
        ]
    );
}
