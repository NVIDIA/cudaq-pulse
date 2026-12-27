// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]
#![expect(
    clippy::mutable_key_type,
    reason = "QuditHandle identity uses the immutable system definition and physical carrier"
)]

use std::{collections::HashMap, sync::OnceLock};

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileError, CompileOptions, EventKind, IrLevel, Param,
    Schedule, Target, compile, kernel,
    system::{QuantumSystem, QuditHandle, Register, RegisterCompileError},
};
use serde_json::json;

#[kernel]
fn pair(first_cycles: i64) -> BuildResult<()> {
    let first = runtime_qudit(0)?;
    let second = runtime_qudit(1)?;
    let mut first_output = drive_line(&first)?;
    let mut second_output = drive_line(&second)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    drive(&mut first_output, square(first_cycles, amplitude.expr())?)?;
    drive(&mut second_output, square(60, 0.25)?)
}

#[kernel]
fn fixed(carrier: i64) -> BuildResult<()> {
    let qubit = qudit(carrier)?;
    let mut output = drive_line(&qubit)?;
    drive(&mut output, square(40, 0.2)?)
}

#[kernel]
fn captured_pair<'host>(
    first: QuditHandle<'host>,
    next: &HashMap<QuditHandle<'host>, QuditHandle<'host>>,
) -> BuildResult<()> {
    let second = next[&first];
    let mut first_output = drive_line(&bound_qudit(first)?)?;
    let mut second_output = drive_line(&bound_qudit(second)?)?;
    drive(&mut first_output, square(40, 0.2)?)?;
    drive(&mut second_output, square(60, 0.25)?)
}

#[test]
fn captured_handles_infer_one_system_and_reject_mixed_targets()
-> Result<(), Box<dyn std::error::Error>> {
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let equal_system = QuantumSystem::from_spec("transmon_surface17")?;
    let first = system.qudit_handle(0)?;
    let second = equal_system.qudit_handle(1)?;
    let next = HashMap::from([(equal_system.qudit_handle(0)?, second)]);
    assert_eq!(next[&first], second);
    let register = Register::from_qudits([first, next[&first]])?;
    assert_eq!(register.carriers(), [0, 1]);
    let options = CompileOptions::default();
    let program = register
        .compile(|target| captured_pair(target, first, &next), &options)?
        .lower(&[])?;
    let mut drives: Vec<_> = program
        .events(10)?
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(carrier),
                duration_cycles: Some(duration),
                ..
            } if kind == "drive" => Some((*carrier, *duration)),
            _ => None,
        })
        .collect();
    drives.sort_unstable();
    assert_eq!(drives, [(0, 40), (1, 60)]);

    let other = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
    }))?;
    let foreign = other.qudit_handle(0)?;
    assert!(matches!(
        Register::from_qudits([first, foreign]),
        Err(RegisterCompileError::MixedSystems { .. })
    ));
    assert!(matches!(
        Register::from_qudits([]),
        Err(RegisterCompileError::NoQudits)
    ));
    assert!(matches!(
        captured_pair(&other.target()?, first, &next),
        Err(BuildError::QuantumSystemMismatch { carrier: 0, .. })
    ));
    let foreign_capture = HashMap::from([(first, foreign)]);
    assert!(matches!(
        register.compile(
            |target| captured_pair(target, first, &foreign_capture),
            &options
        ),
        Err(RegisterCompileError::Record(
            BuildError::QuantumSystemMismatch { carrier: 2, .. }
        ))
    ));
    Ok(())
}

#[test]
fn register_infers_its_target_and_preserves_carrier_order() {
    let system = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
    }))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let inferred = {
        let register = system.register(&[0, 1]).unwrap();
        assert_eq!(register.carriers(), [2, 0]);
        register
            .compile(|target| pair(target, 40), &options)
            .unwrap()
    };
    let argument = [Argument::Float(0.125)];
    let actual = inferred.lower(&argument).unwrap();

    let target = system.target().unwrap();
    let explicit = compile(&pair(&target, 40).unwrap(), &options).unwrap();
    let expected = explicit.lower_placed(&argument, &[2, 0]).unwrap();
    assert_eq!(
        actual.mlir(IrLevel::Pulse).unwrap(),
        expected.mlir(IrLevel::Pulse).unwrap()
    );

    let events = actual.events(10).unwrap();
    let mut drives: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(carrier),
                duration_cycles: Some(duration),
                ..
            } if kind == "drive" => Some((*duration, *carrier)),
            _ => None,
        })
        .collect();
    drives.sort_unstable();
    assert_eq!(drives, [(40, 2), (60, 0)]);
}

#[test]
fn register_infers_a_target_for_a_fixed_carrier_kernel() {
    let system = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let register = system.register(&[0, 1]).unwrap();
    let options = CompileOptions::default();
    let recorded = register
        .compile(|target| fixed(target, 2), &options)
        .unwrap();
    let scheduled = recorded.lower(&[]).unwrap();

    let target = system.target().unwrap();
    let expected = compile(&fixed(&target, 2).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    assert_eq!(
        scheduled.mlir(IrLevel::Pulse).unwrap(),
        expected.mlir(IrLevel::Pulse).unwrap()
    );
}

#[test]
fn register_reports_recording_placement_and_target_mismatch() {
    static OTHER: OnceLock<Target> = OnceLock::new();
    let system = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let register = system.register(&[0]).unwrap();
    let options = CompileOptions::default();

    assert!(matches!(
        register.compile(|target| fixed(target, -1), &options),
        Err(RegisterCompileError::Record(BuildError::InvalidInput(_)))
    ));
    assert!(matches!(
        register.compile(|target| pair(target, 40), &options),
        Err(RegisterCompileError::Compile(CompileError::CarrierCount {
            expected: 2,
            found: 1
        }))
    ));
    let other = OTHER.get_or_init(|| system.target().unwrap());
    assert!(matches!(
        register.compile(|_| fixed(other, 0), &options),
        Err(RegisterCompileError::TargetMismatch)
    ));
}
