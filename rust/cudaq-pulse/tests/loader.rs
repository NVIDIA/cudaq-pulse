// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    EventKind, IrLevel, LoadOptions, LoadValue, LoadedArgumentKind, Module, ReadOptions, Scheduled,
    Target, Time,
    export::{ControllerProgram, ExportOptions, sample_waveform},
    load,
};

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");
const TIMED: &[u8] = include_bytes!("../../../tests/parity/fixtures/load_timed.mlir");
const TIMED_NUMERIC: &[u8] =
    include_bytes!("../../../tests/parity/fixtures/load_timed_numeric.mlir");
const WIDTH: &[u8] = include_bytes!("../../../tests/parity/fixtures/load_width.mlir");
const NUMERIC: &[u8] = include_bytes!("../../../tests/parity/fixtures/load_numeric.mlir");
const CALIBRATION_CALLS: &[u8] =
    include_bytes!("../../../tests/parity/fixtures/load_calibration_calls.mlir");
const CALIBRATION_X: &str = include_str!("../../../tests/parity/fixtures/load_calibration_x.mlir");

fn assert_events(program: &Scheduled, expected: &[(&str, i64, i64, i64)]) {
    let events = program.events(100).unwrap();
    let rows = events
        .root_events()
        .iter()
        .map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(duration),
                ..
            } => (
                kind.as_str(),
                *qudit,
                event.start_cycles.unwrap(),
                *duration,
            ),
            _ => panic!("expected a timed event on one carrier"),
        })
        .collect::<Vec<_>>();
    assert_eq!(rows, expected);
}

#[test]
fn timed_load_matches_python_schedule_and_placement() {
    let target = Target::from_json(TARGET).unwrap();
    let options = LoadOptions::new("round", target.clock_ghz(), 2);
    let program = load(TIMED, &target, &[2, 0], &options).unwrap();
    assert!(program.carriers().is_empty());
    assert_eq!(program.qudits(), [0, 2]);
    assert_events(
        &program,
        &[
            ("drive", 2, 0, 16),
            ("drive", 0, 16, 16),
            ("readout", 0, 32, 64),
        ],
    );
    assert_eq!(program.duration().unwrap(), Time::from(48));
    assert_eq!(program.metrics().op_count, 3);
    assert_eq!(program.compile_timings().total_ms(), 0.0);
    assert_eq!(
        program.compile_report().to_string(),
        "<CompileMetrics 3 ops, 0.00 ms: trace 0.00, ffi 0.00, passes 0.00, schedule 0.00>"
    );
    assert!(
        !program
            .mlir(IrLevel::Pulse)
            .unwrap()
            .contains("made.channel")
    );
    let exported = program
        .export_v2(&ExportOptions::new("transmon_surface17", &target))
        .unwrap();
    assert_eq!(
        ControllerProgram::from_bytes(&exported).unwrap().qudits,
        [0, 2]
    );

    let bytecode = Module::read(TIMED, &ReadOptions::default())
        .unwrap()
        .serialize()
        .unwrap();
    let restored = load(&bytecode, &target, &[2, 0], &options).unwrap();
    assert_eq!(program.events(100).unwrap(), restored.events(100).unwrap());
}

#[test]
fn unscheduled_load_uses_the_requested_policy_and_named_length() {
    let target = Target::from_json(TARGET).unwrap();
    for width in [16, 32] {
        let values = [("width", LoadValue::Integer(width))];
        let options = LoadOptions {
            schedule: Some("asap"),
            values: &values,
            ..LoadOptions::new("shot", target.clock_ghz(), 2)
        };
        let program = load(WIDTH, &target, &[0, 2], &options).unwrap();
        assert_events(&program, &[("drive", 0, 0, width), ("drive", 2, 0, width)]);
        assert_eq!(program.duration_cycles().unwrap(), width);
    }
}

#[test]
fn delayed_target_load_matches_python_under_single_and_mixed_clocks() {
    use serde::Deserialize;
    use std::collections::BTreeMap;

    #[derive(Deserialize)]
    struct Case {
        target: serde_json::Value,
        schedules: BTreeMap<String, Vec<(String, i64, i64, i64)>>,
    }

    let cases: BTreeMap<String, Case> =
        serde_json::from_str(include_str!("../../../tests/parity/line_delays.json")).unwrap();
    for Case { target, schedules } in cases.into_values() {
        let target = Target::from_json(target.to_string()).unwrap();
        for (policy, rows) in schedules {
            let values = [("width", LoadValue::Integer(16))];
            let options = LoadOptions {
                schedule: Some(&policy),
                values: &values,
                ..LoadOptions::new("shot", target.clock_ghz(), 2)
            };
            let program = load(WIDTH, &target, &[0, 1], &options).unwrap();
            let expected = rows
                .iter()
                .map(|(kind, qudit, start, duration)| (kind.as_str(), *qudit, *start, *duration))
                .collect::<Vec<_>>();
            assert_events(&program, &expected);
        }
    }
}

#[test]
fn timed_load_and_numeric_rebind_apply_the_written_line_delay_once() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/line_delays.json")).unwrap();
    for case in ["single", "mixed"] {
        let target = Target::from_json(cases[case]["target"].to_string()).unwrap();
        let options = LoadOptions {
            values: &[("amplitude", LoadValue::Float(0.125))],
            ..LoadOptions::new("shot", target.clock_ghz(), 2)
        };
        let original = load(TIMED_NUMERIC, &target, &[0, 1], &options).unwrap();
        let rebound = original
            .rebind(&[("amplitude", LoadValue::Float(0.25))])
            .unwrap();
        let rebound_again = rebound
            .rebind(&[("amplitude", LoadValue::Float(0.375))])
            .unwrap();
        for (program, amplitude) in [(original, 0.125), (rebound, 0.25), (rebound_again, 0.375)] {
            assert_events(&program, &[("drive", 0, 8, 16), ("drive", 1, 16, 16)]);
            assert!(
                program
                    .mlir(IrLevel::Pulse)
                    .unwrap()
                    .contains("schedule_state<placed>")
            );
            let detail = program.detail().unwrap();
            for pulse in &detail.pulses {
                let waveform = detail.waveform(pulse.waveform.unwrap()).unwrap();
                assert_eq!(
                    sample_waveform(waveform, 16, 1, 1).unwrap().re,
                    [amplitude; 16]
                );
            }
        }
    }
}

#[test]
fn loaded_waveform_samples_retain_their_signature_kind() {
    let source = Module::read(
        br#"
module attributes {pulse.param_names = ["alpha", "width", "shape"]} {
  func.func @pick(%a: f64, %q: !pulse.qudit, %n: i64, %shape: !pulse.waveform) {
    return
  }
}
"#,
        &ReadOptions::default(),
    )
    .unwrap();
    let mut values = [
        ("shape", LoadValue::Float(0.25)),
        ("width", LoadValue::Integer(16)),
        ("alpha", LoadValue::Float(0.25)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        ..LoadOptions::new("pick", 2.0, 1)
    };
    let wrong_type = source
        .load_function(&LoadOptions {
            values: &values,
            ..options
        })
        .unwrap_err();
    assert!(
        wrong_type
            .to_string()
            .contains("the value 'shape' of pick is a waveform, and values= gives it a number")
    );

    let samples = [0.25, 0.5];
    values[0].1 = LoadValue::WaveformSamples(&samples);
    let loaded = source
        .load_function(&LoadOptions {
            values: &values,
            ..options
        })
        .unwrap();
    let arguments = loaded.loaded_arguments().unwrap();
    drop(loaded);
    assert_eq!(
        arguments
            .iter()
            .map(|argument| (argument.name.as_str(), argument.kind))
            .collect::<Vec<_>>(),
        [
            ("alpha", LoadedArgumentKind::Float),
            ("shape", LoadedArgumentKind::Waveform),
        ]
    );
}

#[test]
fn timed_load_binds_and_rebinds_mixed_waveform_arguments() {
    let ir = br#"
module attributes {pulse.param_names = ["gain", "left", "right"]} {
  func.func @shot(%gain: f64, %q: !pulse.qudit, %left: !pulse.waveform, %right: !pulse.waveform)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %line, %tone = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %baseline = pulse.square %n, %gain, %zero : i64, f64, f64 -> !pulse.waveform
    %sum = pulse.add %left, %right : !pulse.waveform
    %wave = pulse.add %sum, %baseline : !pulse.waveform
    %next, %changed = pulse.drive %line, %wave, %tone <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
        !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
"#;
    let target = Target::from_json(TARGET).unwrap();
    let left = std::array::from_fn::<_, 16, _>(|index| index as f64 / 128.0);
    let right = [0.125; 16];
    let values = [
        ("right", LoadValue::WaveformSamples(&right)),
        ("gain", LoadValue::Float(0.25)),
        ("left", LoadValue::WaveformSamples(&left)),
    ];
    let options = LoadOptions {
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 1)
    };
    let original = load(ir, &target, &[0], &options).unwrap();
    assert_eq!(original.generic().parameters(), ["gain", "left", "right"]);
    assert!(original.generic().scheduled().unwrap());
    let samples = |program: &Scheduled| {
        assert_events(program, &[("drive", 0, 0, 16)]);
        let detail = program.detail().unwrap();
        let wave = detail.waveform(detail.pulses[0].waveform.unwrap()).unwrap();
        sample_waveform(wave, 16, 1, 1).unwrap().re
    };
    let expected = left.map(|sample| sample + 0.375);
    assert_eq!(samples(&original), expected);

    let changed = [0.0625; 16];
    let replacement = [
        LoadValue::Float(0.125),
        LoadValue::WaveformSamples(&changed),
        LoadValue::WaveformSamples(&right),
    ];
    let rebound = original.generic().bind(&replacement).unwrap();
    let revised_values = [
        ("gain", replacement[0]),
        ("left", replacement[1]),
        ("right", replacement[2]),
    ];
    let fresh = load(
        ir,
        &target,
        &[0],
        &LoadOptions {
            values: &revised_values,
            ..options
        },
    )
    .unwrap();
    assert_eq!(samples(&rebound), [0.3125; 16]);
    assert_eq!(rebound.detail().unwrap(), fresh.detail().unwrap());
    assert_eq!(samples(&original), expected);
    for invalid in [
        LoadValue::Float(0.25),
        LoadValue::WaveformSamples(&[]),
        LoadValue::WaveformSamples(&[f64::NAN; 16]),
    ] {
        assert!(
            original
                .rebind(&[("left", invalid)])
                .unwrap_err()
                .to_string()
                .contains("waveform argument")
        );
    }
    assert!(
        original
            .rebind(&[("left", LoadValue::WaveformSamples(&[0.125; 8]))])
            .unwrap_err()
            .to_string()
            .contains("requires a load with a scheduling policy")
    );
}

#[test]
fn waveform_length_changes_reschedule_an_unscheduled_entry() {
    let ir = br#"
module attributes {pulse.param_names = ["shape"]} {
  func.func @shot(%shape: !pulse.waveform, %q: !pulse.qudit) {
    %line, %tone = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %next, %changed = pulse.drive %line, %shape, %tone : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
"#;
    let target = Target::from_json(TARGET).unwrap();
    let values = [("shape", LoadValue::WaveformSamples(&[0.125; 16]))];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 1)
    };
    let original = load(ir, &target, &[0], &options).unwrap();
    assert_eq!(original.generic().parameters(), ["shape"]);
    assert_events(&original, &[("drive", 0, 0, 16)]);
    let longer = [("shape", LoadValue::WaveformSamples(&[0.25; 32]))];
    let rebound = original.rebind(&longer).unwrap();
    let fresh = load(
        ir,
        &target,
        &[0],
        &LoadOptions {
            values: &longer,
            ..options
        },
    )
    .unwrap();
    assert_events(&rebound, &[("drive", 0, 0, 32)]);
    assert_eq!(rebound.detail().unwrap(), fresh.detail().unwrap());
    assert_events(&original, &[("drive", 0, 0, 16)]);
}

#[test]
fn loaded_numeric_arguments_keep_signature_order_after_length_folding() {
    let target = Target::from_json(TARGET).unwrap();
    let values = [
        ("second", LoadValue::Float(0.375)),
        ("width", LoadValue::Integer(16)),
        ("first", LoadValue::Float(0.125)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let loaded = Module::read(NUMERIC, &ReadOptions::default())
        .unwrap()
        .load_function(&options)
        .unwrap();
    let arguments = loaded.loaded_arguments().unwrap();
    drop(loaded);
    assert_eq!(
        arguments
            .iter()
            .map(|argument| (argument.name.as_str(), argument.kind))
            .collect::<Vec<_>>(),
        [
            ("first", LoadedArgumentKind::Float),
            ("second", LoadedArgumentKind::Float)
        ]
    );

    let program = load(NUMERIC, &target, &[0, 2], &options).unwrap();
    assert_events(&program, &[("drive", 0, 0, 16), ("drive", 2, 0, 16)]);
    let bytes = program
        .export_v2(&ExportOptions::new("transmon_surface17", &target))
        .unwrap();
    let exported = ControllerProgram::from_bytes(&bytes).unwrap();
    for (event, amplitude) in exported.events.iter().zip([0.125, 0.375]) {
        let waveform = &exported.waveforms[event.waveform.unwrap()];
        let samples = sample_waveform(waveform, 16, 1, 1).unwrap();
        assert_eq!(samples.re, vec![amplitude; 16]);
    }
    assert_eq!(exported.events.len(), 2);
}

#[test]
fn loaded_calibration_calls_use_the_module_scheduler() {
    let mut target: serde_json::Value = serde_json::from_str(TARGET).unwrap();
    target["calibration_definitions"] = serde_json::json!({ "x": CALIBRATION_X });
    let values = [
        ("width", LoadValue::Integer(24)),
        ("amplitude", LoadValue::Float(0.25)),
    ];
    for (policy, lanes, second_start) in [("asap", 4, 0), ("rcp", 1, 24)] {
        target["control_system"]["drive_lanes"] = serde_json::json!(lanes);
        let target = Target::from_json(target.to_string()).unwrap();
        for copy_called_functions in [false, true] {
            let options = LoadOptions {
                copy_called_functions,
                schedule: Some(policy),
                values: &values,
                ..LoadOptions::new("shot", target.clock_ghz(), 2)
            };
            let program = load(CALIBRATION_CALLS, &target, &[0, 2], &options)
                .unwrap_or_else(|error| panic!("{policy}, copy={copy_called_functions}: {error}"));
            assert_events(
                &program,
                &[("drive", 0, 0, 24), ("drive", 2, second_start, 24)],
            );
            let schedule = program.schedule().unwrap();
            assert!(!program.rescheduled());
            assert_eq!(schedule.len(), 2);
            let events = schedule.iter().collect::<Vec<_>>();
            for (event, (line, qudit, start)) in
                events.iter().zip([(0, 0, 0), (1, 2, second_start)])
            {
                assert_eq!(event.operation(), Some("drive"));
                assert_eq!(event.line(), Some(line));
                assert_eq!(event.qudit(), Some(qudit));
                assert_eq!(event.start(), Some(start));
                assert_eq!(event.duration_cycles(), Some(24));
            }
            assert_eq!(program.duration_cycles().unwrap(), second_start + 24);
        }
    }
}

#[test]
fn rebind_loaded_numbers_preserves_placement_and_prior_programs() {
    let target = Target::from_json(TARGET).unwrap();
    let values = [
        ("first", LoadValue::Float(0.125)),
        ("width", LoadValue::Integer(16)),
        ("second", LoadValue::Float(0.375)),
    ];
    let options = LoadOptions {
        schedule: Some("rcp"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let original = load(NUMERIC, &target, &[2, 0], &options).unwrap();
    let new = original
        .rebind(&[("first", LoadValue::Float(0.25))])
        .unwrap();
    let generic = original.generic();
    assert_eq!(generic.parameters(), ["first", "second"]);
    let bound = generic
        .bind(&[LoadValue::Float(0.25), LoadValue::Float(0.375)])
        .unwrap();
    assert_eq!(
        bound.mlir(IrLevel::Pulse).unwrap(),
        new.mlir(IrLevel::Pulse).unwrap()
    );
    assert!(generic.bind(&[LoadValue::Float(0.25)]).is_err());
    assert_eq!(new.events(10).unwrap(), original.events(10).unwrap());
    let bytes = new
        .export_v2(&ExportOptions::new("transmon_surface17", &target))
        .unwrap();
    let exported = ControllerProgram::from_bytes(&bytes).unwrap();
    assert!(
        exported
            .waveforms
            .iter()
            .any(|waveform| { sample_waveform(waveform, 16, 1, 1).unwrap().re == vec![0.25; 16] })
    );

    let longer = new.rebind(&[("width", LoadValue::Integer(24))]).unwrap();
    assert_eq!(original.duration_cycles().unwrap(), 16);
    assert_eq!(new.duration_cycles().unwrap(), 16);
    assert_eq!(longer.duration_cycles().unwrap(), 24);
    assert!(
        original
            .rebind(&[("missing", LoadValue::Float(1.0))])
            .is_err()
    );
    assert!(
        original
            .rebind(&[("first", LoadValue::Float(f64::NAN))])
            .is_err()
    );
}

#[test]
fn rebind_checks_gaussian_sigma_after_a_valid_binding() {
    let target = Target::from_json(TARGET).unwrap();
    let source = str::from_utf8(NUMERIC).unwrap().replace(
        "pulse.square %width, %first, %zero",
        "pulse.gaussian %width, %second, %first",
    );
    let values = [
        ("first", LoadValue::Float(4.0)),
        ("width", LoadValue::Integer(16)),
        ("second", LoadValue::Float(0.375)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let program = load(source.as_bytes(), &target, &[2, 0], &options).unwrap();
    let rebound = program.rebind(&[("first", LoadValue::Float(5.0))]).unwrap();
    let error = rebound
        .rebind(&[("first", LoadValue::Float(0.0))])
        .unwrap_err();
    assert!(error.to_string().contains("sigma must be positive"));
}

#[test]
fn rebind_loaded_definitions_preserves_values_and_qudit_order() {
    let mut target: serde_json::Value = serde_json::from_str(TARGET).unwrap();
    target["calibration_definitions"] = serde_json::json!({ "x": CALIBRATION_X });
    let target = Target::from_json(target.to_string()).unwrap();
    let values = [
        ("width", LoadValue::Integer(24)),
        ("amplitude", LoadValue::Float(0.25)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let original = load(CALIBRATION_CALLS, &target, &[2, 0], &options).unwrap();
    let changed = CALIBRATION_X.replace("arith.constant 0.0", "arith.constant 0.125");
    let rebound = original.rebind_definitions(&[("x", &changed)]).unwrap();
    assert_eq!(original.events(10).unwrap(), rebound.events(10).unwrap());
    let export = ExportOptions::new("transmon_surface17", &target);
    assert_ne!(
        original.export_v2(&export).unwrap(),
        rebound.export_v2(&export).unwrap()
    );
    let new_width = rebound
        .rebind(&[("width", LoadValue::Integer(32))])
        .unwrap();
    assert_eq!(original.duration_cycles().unwrap(), 24);
    assert_eq!(new_width.duration_cycles().unwrap(), 32);
    assert!(
        original
            .rebind_definitions(&[("cx", CALIBRATION_X)])
            .is_err()
    );
}
