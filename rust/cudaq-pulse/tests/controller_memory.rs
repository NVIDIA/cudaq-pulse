// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, ControllerLimits, Error, ErrorCode,
    ErrorKind, LoopMode, Param, Schedule, Scheduled, Target, compile,
    controller::WaveformMemoryScope, kernel, system::QuantumSystem,
};
use serde_json::{Value, json};

fn limit_fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/waveform_memory_scope.json"
    ))
    .unwrap()
}

#[test]
fn waveform_memory_scope_and_bounds_match_python() {
    let fixture = limit_fixture();
    for (name, variant) in [
        ("PER_LINE", WaveformMemoryScope::PerLine),
        ("SHARED", WaveformMemoryScope::Shared),
    ] {
        assert_eq!(
            variant.to_string(),
            fixture["members"][name].as_str().unwrap()
        );
        assert_eq!(
            serde_json::to_value(variant).unwrap(),
            fixture["members"][name]
        );
        assert_eq!(
            ControllerLimits::default()
                .with_waveform_memory_scope(variant)
                .waveform_memory_scope(),
            variant
        );
    }

    #[kernel]
    fn two_shapes() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut left = drive_line(&a)?;
        let mut right = drive_line(&b)?;
        drive(&mut left, square(16, 0.25)?)?;
        drive(&mut right, gaussian(16, 0.25, 4)?)
    }

    let mut source = fixture["source"].clone();
    for (name, case) in fixture["cases"].as_object().unwrap() {
        source["control_system"] = json!({"controllers": [case["input"]]});
        let system = QuantumSystem::from_dict(&source).unwrap();
        let scope = system.controller_waveform_memory(0).unwrap();
        assert_eq!(
            scope,
            serde_json::from_value(case["scope"].clone()).unwrap()
        );
        assert_eq!(
            system.controller_waveform_memory_samples(0),
            case["samples"].as_i64()
        );
        assert_eq!(system.controller_waveform_memory(1), None);
        assert_eq!(
            system.as_dict()["control_system"]["controllers"][0]["waveform_memory"],
            case["serialized_scope"]
        );

        let target = system.target().unwrap();
        let kernel = two_shapes(&target).unwrap();
        let result =
            compile(&kernel, &CompileOptions::default()).and_then(|compiled| compiled.lower(&[]));
        assert_resource_diagnostics(result, &case["violations"], name);
    }

    for (field, values) in fixture["rejected"].as_object().unwrap() {
        for value in values.as_array().unwrap() {
            source["control_system"] = json!({"controllers": [{}]});
            source["control_system"]["controllers"][0][field] = value.clone();
            let Err(error) = QuantumSystem::from_dict(&source) else {
                panic!("{field} accepted {value}");
            };
            assert!(error.to_string().contains(field), "{error}");
        }
    }
}

#[test]
fn controller_circuit_limits_match_python() {
    let fixture = limit_fixture();
    let mut source = fixture["source"].clone();

    #[kernel]
    fn two_tones() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        drive(&mut line, square(16, 0.25)?)?;
        set_frequency(line.tone(), 5.001e9)?;
        drive(&mut line, gaussian(16, 0.125, 4)?)
    }

    for (name, case) in fixture["related"].as_object().unwrap() {
        source["control_system"] = json!({"controllers": [case["input"]]});
        let system = QuantumSystem::from_dict(&source).unwrap();
        let wanted = &case["limits"];
        assert_eq!(
            system.controller_max_pulses(0),
            wanted["max_pulses"].as_i64()
        );
        assert_eq!(
            system.controller_max_frequencies_per_line(0),
            wanted["max_frequencies_per_line"].as_i64()
        );
        assert_eq!(
            system.controller_max_amplitude(0),
            wanted["max_amplitude"].as_f64()
        );

        let target = system.target().unwrap();
        let kernel = two_tones(&target).unwrap();
        let result =
            compile(&kernel, &CompileOptions::default()).and_then(|compiled| compiled.lower(&[]));
        assert_resource_diagnostics(result, &case["violations"], name);
    }
}

fn assert_resource_diagnostics(
    result: Result<Scheduled, CompileError>,
    expected: &Value,
    name: &str,
) {
    let expected = expected.as_array().unwrap();
    match result {
        Ok(_) => assert!(expected.is_empty(), "{name}: expected {expected:?}"),
        Err(CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        }) => {
            assert_eq!(violations.len(), expected.len(), "{name}");
            for (actual, expected) in violations.iter().zip(expected) {
                let actual = actual.strip_prefix("controllers[0]: ").unwrap_or(actual);
                assert_eq!(actual, expected.as_str().unwrap(), "{name}");
            }
        }
        Err(error) => panic!("{name}: unexpected {error}"),
    }
}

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
    #[kernel]
    fn two_shapes() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let width = Param::<f64>::new(0, "width");
        let fixed = gaussian(20, 0.25, 5.0)?;
        let varied = gaussian(20, 0.25, &width)?;
        drive(&mut line, fixed)?;
        drive(&mut line, varied)
    }
    let kernel = two_shapes(&target).unwrap();

    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let same_shape = [Argument::Float(5.0)];
    let distinct_shapes = [Argument::Float(6.0)];
    compiled.lower(&same_shape).unwrap();
    let error = compiled.lower(&distinct_shapes).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(error.error_code(), Some(ErrorCode::ControllerLimit));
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
    #[kernel]
    fn envelope_limit() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let scale = Param::<f64>::new(0, "scale").expr();
        let waveform = square_complex(8, scale.clone() * 0.6, scale * 0.8)?;
        drive(&mut line, waveform)
    }
    let kernel = envelope_limit(&target).unwrap();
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
    #[kernel]
    fn nested_pulse_train() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(8, 0.25)?;
        wait(&mut line, 16)?;
        repeat(0..1000, LoopMode::Recorded, {
            repeat(0..100, LoopMode::Recorded, {
                drive(&mut line, pulse)?;
                wait(&mut line, 8)?;
                drive(&mut line, pulse)?;
                wait(&mut line, 8)?;
            })?;
        })?;
        drive(&mut line, pulse)
    }
    let make = |target: &Target| -> Result<(), CompileError> {
        let kernel = nested_pulse_train(target).unwrap();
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
    #[kernel]
    fn mixed_periods() -> BuildResult<()> {
        let left = qudit(0)?;
        let right = qudit(2)?;
        let mut line = drive_line(&left)?;
        let mut probe = readout_line(&right)?;
        let short = square(8, 0.25)?;
        let long = square(16, 0.25)?;
        repeat(0..1000, LoopMode::Recorded, {
            drive(&mut line, short)?;
            readout(&mut probe, long)?;
        })
    }
    let make = |target: &Target| -> Result<(), CompileError> {
        let kernel = mixed_periods(target).unwrap();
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
    #[kernel]
    fn large_pulse_train() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(8, 0.25)?;
        repeat(0..1_000_000_001, LoopMode::Recorded, {
            drive(&mut line, pulse)?;
        })
    }
    let kernel = large_pulse_train(&target).unwrap();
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
    #[kernel]
    fn memory_by_owner() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let c = qudit(2)?;
        let mut left = drive_line(&a)?;
        let mut middle = drive_line(&b)?;
        let mut right = drive_line(&c)?;
        let fixed = square(16, 0.25)?;
        let short = gaussian(16, 0.25, 4)?;
        let first = gaussian(24, 0.25, 4)?;
        let second = gaussian(24, 0.25, 5)?;
        repeat(0..1000, LoopMode::Recorded, {
            drive(&mut left, fixed)?;
            drive(&mut middle, short)?;
            set_frequency(right.tone(), 5.6e9)?;
            drive(&mut right, first)?;
            set_frequency(right.tone(), 5.601e9)?;
            drive(&mut right, second)?;
        })
    }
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
        let kernel = memory_by_owner(&target).unwrap();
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
