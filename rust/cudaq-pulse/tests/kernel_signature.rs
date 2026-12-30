// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, LoadValue, NumericType, Param, Target, compile, kernel,
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[kernel]
fn displayed() -> BuildResult<()> {
    let mut line = drive_line(&qudit(0)?)?;
    drive(&mut line, square(40, 0.25)?)
}

#[kernel]
fn host_float_arithmetic(
    theta: f64,
    operation: fn(f64) -> f64,
    reason: &'static str,
) -> BuildResult<()> {
    let theta = Param::<f64>::static_value(theta, reason);
    let mut line = drive_line(&qudit(0)?)?;
    shift_phase(line.tone(), operation(theta))?;
    drive(&mut line, square(40, 0.1)?)
}

#[kernel]
fn literal_phase(phase: f64) -> BuildResult<()> {
    let mut line = drive_line(&qudit(0)?)?;
    shift_phase(line.tone(), phase)?;
    drive(&mut line, square(40, 0.1)?)
}

#[test]
fn host_float_arithmetic_matches_python_static_specialization()
-> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    type Operation = (&'static str, fn(f64) -> f64);
    let operations: [Operation; 6] = [
        ("the operator %", |theta| {
            theta.rem_euclid(std::f64::consts::TAU)
        }),
        ("the operator %", |theta| {
            let remainder = 7.5 % theta;
            if theta < 0.0 && remainder > 0.0 {
                remainder + theta
            } else {
                remainder
            }
        }),
        ("the operator %", |theta| (theta + 0.3).rem_euclid(2.0)),
        ("the operator //", |theta| (theta / 0.5).floor() * 0.5),
        ("the operator **", |theta| theta.powi(2)),
        ("the operator **", |theta| 2.0_f64.powf(theta)),
    ];
    // The corresponding Python cases are in tests/kernel/test_static_parameter_warning.py.
    let cases = [
        (
            3.7,
            [
                3.7,
                0.09999999999999964,
                0.0,
                3.5,
                13.690000000000001,
                12.99603834169977,
            ],
        ),
        (
            -9.2,
            [
                3.366370614359173,
                -1.6999999999999993,
                1.1000000000000014,
                -9.5,
                84.63999999999999,
                0.0017002940689377433,
            ],
        ),
        (6.0, [6.0, 1.5, 0.2999999999999998, 6.0, 36.0, 64.0]),
    ];
    for (theta, python_phases) in cases {
        for ((reason, operation), expected) in operations.into_iter().zip(python_phases) {
            let phase = operation(theta);
            assert!((phase - expected).abs() < 1e-12, "{theta} in {reason}");
            let recorded = host_float_arithmetic(&target, theta, operation, reason)?;
            assert_eq!(
                recorded.packed_words(),
                literal_phase(&target, phase)?.packed_words()
            );
            assert!(recorded.parameters().is_empty());
            let [warning] = recorded.warnings() else {
                panic!("expected one specialization warning");
            };
            assert_eq!(warning.parameter, "theta");
            assert_eq!(warning.operation, reason);
            assert!(warning.location.file().ends_with("kernel_signature.rs"));
        }
    }
    Ok(())
}

#[test]
fn recorded_and_compiled_kernel_display_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/kernel_signature.json"))?;
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let kernel = displayed(&target)?;
    assert_eq!(kernel.to_string(), expected["displayed"]["kernel_display"]);
    let compiled = compile(&kernel, &CompileOptions::default())?;
    assert_eq!(
        compiled.to_string(),
        expected["displayed"]["compiled_display"]
    );
    let typed = declared(&target, 40)?;
    let signature: String = typed.to_string().split_whitespace().collect();
    assert_eq!(
        signature,
        "<pulsekerneldeclared(#[runtime]amplitude:f64,#[runtime]carrier:Qudit,duration:i64,#[runtime]register:[Qudit;2],#[runtime]offset:f64)>"
    );
    Ok(())
}

#[kernel(signature = FIXED_SIGNATURE)]
fn fixed(q: i64, duration: i64) -> BuildResult<()> {
    let carrier = qudit(q)?;
    let mut line = drive_line(&carrier)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    drive(&mut line, square(duration, amplitude.expr())?)
}

#[kernel(signature = PLACED_SIGNATURE)]
fn placed(duration: i64) -> BuildResult<()> {
    let carrier = runtime_qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    drive(&mut line, square(duration, amplitude.expr())?)
}

#[kernel(signature = DECLARED_STATIC, runtime_signature = DECLARED_RUNTIME)]
fn declared(
    #[runtime] amplitude: f64,
    #[runtime] carrier: Qudit,
    duration: i64,
    #[runtime] register: [Qudit; 2],
    #[runtime] offset: f64,
) -> BuildResult<()> {
    let mut main = drive_line(&carrier)?;
    drive(&mut main, square(duration, amplitude)?)?;
    let mut first = drive_line(&register[0])?;
    drive(&mut first, square(duration, offset.clone())?)?;
    let mut second = drive_line(&register[1])?;
    drive(&mut second, square(duration, offset)?)
}

#[kernel(signature = ARRAY_STATIC, runtime_signature = ARRAY_RUNTIME)]
fn float_array(
    #[runtime] first: f64,
    #[runtime] carrier: Qudit,
    #[runtime] middle: [f64; 2],
    width: i64,
    #[runtime] last: f64,
) -> BuildResult<()> {
    let mut line = drive_line(&carrier)?;
    for amplitude in [first].into_iter().chain(middle).chain([last]) {
        drive(&mut line, square(width, amplitude)?)?;
    }
    Ok(())
}

#[kernel(runtime_signature = INTEGER_RUNTIME)]
fn integer_duration(
    #[runtime] cycles: i64,
    #[runtime] _empty: [Qudit; 0],
    #[runtime] _empty_numbers: [f64; 0],
    #[runtime] _unused: f64,
) -> BuildResult<i64> {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    drive(&mut line, square(cycles, 0.125)?)?;
    Ok(7)
}

#[derive(Deserialize)]
struct Signature {
    #[serde(rename = "static")]
    static_names: Vec<String>,
    runtime: Vec<String>,
    runtime_numeric_slots: Vec<String>,
    runtime_carrier_slots: i64,
}

#[test]
fn static_arguments_and_runtime_slots_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let expected: BTreeMap<String, Signature> =
        serde_json::from_str(include_str!("../../../tests/parity/kernel_signature.json"))?;
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let declared_kernel = declared(&target, 40)?;
    let linked = compile(&declared_kernel, &CompileOptions::default())?;
    let lowered =
        linked.lower_placed(&[Argument::Float(0.125), Argument::Float(0.25)], &[0, 1, 2])?;
    assert!(lowered.duration_cycles()? >= 40);
    assert!(
        DECLARED_RUNTIME
            .iter()
            .copied()
            .eq(expected["declared"].runtime.iter().map(String::as_str))
    );
    for (name, static_names, recorded) in [
        ("fixed", FIXED_SIGNATURE, fixed(&target, 0, 40)?),
        ("placed", PLACED_SIGNATURE, placed(&target, 40)?),
        ("declared", DECLARED_STATIC, declared_kernel),
        ("float_array", ARRAY_STATIC, float_array(&target, 40)?),
    ] {
        let expected = &expected[name];
        let numeric = expected.runtime_numeric_slots.iter().map(String::as_str);
        assert!(
            static_names
                .iter()
                .copied()
                .eq(expected.static_names.iter().map(String::as_str)),
            "{name}"
        );
        assert!(recorded.runtime_parameter_names().eq(numeric), "{name}");
        assert_eq!(
            recorded.runtime_qudit_count(),
            expected.runtime_carrier_slots,
            "{name}"
        );
    }
    Ok(())
}

#[test]
fn declared_float_array_has_one_name_and_consecutive_numeric_slots()
-> Result<(), Box<dyn std::error::Error>> {
    let expected: BTreeMap<String, Signature> =
        serde_json::from_str(include_str!("../../../tests/parity/kernel_signature.json"))?;
    let expected = &expected["float_array"];
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let recorded = float_array(&target, 40)?;
    assert!(
        ARRAY_RUNTIME
            .iter()
            .copied()
            .eq(expected.runtime.iter().map(String::as_str))
    );
    for (index, parameter) in recorded.parameters().iter().enumerate() {
        assert_eq!(parameter.index, index);
        assert_eq!(parameter.dtype, NumericType::F64);
    }
    let compiled = compile(&recorded, &CompileOptions::default())?;
    let amplitudes = [0.0625, 0.125, 0.25, 0.5].map(Argument::Float);
    let lowered = compiled.lower_placed(&amplitudes, &[0])?;
    assert!(
        lowered
            .generic()
            .parameters()
            .into_iter()
            .eq(expected.runtime_numeric_slots.iter().map(String::as_str))
    );
    assert_eq!(lowered.duration_cycles()?, 160);
    Ok(())
}

#[test]
fn rebind_updates_a_compiled_float_array_item_by_name() -> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn two_pulses(#[runtime] amps: [f64; 2]) -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        for amplitude in amps {
            drive(&mut line, square(40, amplitude)?)?;
        }
        Ok(())
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let compiled = compile(&two_pulses(&target)?, &CompileOptions::default())?;
    let original = compiled.lower(&[Argument::Float(0.125), Argument::Float(0.25)])?;
    let fresh = compiled.lower(&[Argument::Float(0.125), Argument::Float(0.375)])?;
    let rebound = original.rebind(&[("amps[1]", LoadValue::Float(0.375))])?;

    assert_eq!(original.generic().parameters(), ["amps[0]", "amps[1]"]);
    assert_eq!(rebound.events(10)?, original.events(10)?);
    let export = cudaq_pulse::export::ExportOptions::new("transmon_surface17", &target);
    assert_eq!(rebound.export_v2(&export)?, fresh.export_v2(&export)?);
    assert_ne!(rebound.export_v2(&export)?, original.export_v2(&export)?);
    assert!(
        original
            .rebind(&[("amps[2]", LoadValue::Float(0.375))])
            .is_err()
    );
    Ok(())
}

#[test]
fn declared_integer_and_unused_numeric_keep_their_slots() -> Result<(), Box<dyn std::error::Error>>
{
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let kernel = integer_duration(&target)?;
    assert_eq!(
        INTEGER_RUNTIME,
        ["cycles", "_empty", "_empty_numbers", "_unused"]
    );
    assert_eq!(kernel.runtime_qudit_count(), 0);
    assert_eq!(kernel.parameters()[0].index, 0);
    assert_eq!(kernel.parameters()[0].dtype, NumericType::I64);
    assert_eq!(kernel.parameters()[1].index, 1);
    assert_eq!(kernel.parameters()[1].dtype, NumericType::F64);
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let lowered = compiled.lower(&[Argument::Integer(40), Argument::Float(0.25)])?;
    assert_eq!(lowered.duration_cycles()?, 40);
    Ok(())
}

#[test]
fn runtime_name_can_match_a_conditionally_absent_static_binding()
-> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn drive_with_host_scale(
        #[cfg(any())] (amplitude, _): (f64, u8),
        #[cfg_attr(all(), cfg(any()))] amplitude: f64,
        (scale, duration): (f64, i64),
        #[runtime] amplitude: f64,
    ) -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        drive(&mut line, square(duration, amplitude * scale)?)
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let kernel = drive_with_host_scale(&target, (0.5, 40))?;
    assert!(kernel.runtime_parameter_names().eq(["amplitude"]));
    let compiled = compile(&kernel, &CompileOptions::default())?;
    assert_eq!(
        compiled
            .lower(&[Argument::Float(0.25)])?
            .duration_cycles()?,
        40
    );
    Ok(())
}
