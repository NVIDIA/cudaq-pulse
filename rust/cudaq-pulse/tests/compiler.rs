// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, Definition, DefinitionLines, EventKind, IrLevel,
    Kernel, NS, Param, Target, compile,
};

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");

#[test]
fn compile_and_lower_reuses_a_concrete_schedule() {
    let target = Target::from_json(TARGET).unwrap();
    let amplitude = Param::<f64>::new(0, "amplitude");
    let kernel = Kernel::new("rabi", &target, |builder| {
        let carrier = builder.qudit(0)?;
        let mut line = builder.drive_line(&carrier)?;
        let waveform = builder.square(NS.checked_scale(40.0)?, amplitude.expr())?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    assert_eq!(compiled.metrics().parameter_count, 1);
    assert_eq!(compiled.parameters()[0].name.as_ref(), "amplitude");
    assert!(matches!(
        compiled.lower(&[]),
        Err(CompileError::ArgumentCount { .. })
    ));
    assert!(matches!(
        compiled.lower(&[Argument::Integer(1)]),
        Err(CompileError::ArgumentType { .. })
    ));

    let first = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let repeated = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let other = compiled.lower(&[Argument::Float(0.25)]).unwrap();
    assert_eq!(
        first.mlir(IrLevel::Pulse).unwrap(),
        repeated.mlir(IrLevel::Pulse).unwrap()
    );
    assert_ne!(
        first.mlir(IrLevel::Pulse).unwrap(),
        other.mlir(IrLevel::Pulse).unwrap()
    );
    assert_eq!(first.events(10).unwrap(), other.events(10).unwrap());
    let events = first.events(10).unwrap();
    assert_eq!(events.root_events().len(), 1);
    assert!(matches!(&events.root_events()[0].kind, EventKind::Timed {
        kind, qudit: Some(0), duration_cycles: Some(80), ..
    } if kind == "drive"));
}

#[test]
fn compile_resolves_named_target_calibrations() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/systems/calibration.target.json"
    ))
    .unwrap();
    let definition = Definition {
        name: "gate",
        value_types: &[],
        qudit_lines: &[DefinitionLines {
            drive: true,
            readout: false,
        }],
        coupling_lines: &[],
        measurements: 0,
        readouts: 0,
    };
    let kernel = Kernel::new("calibrated", &target, |builder| {
        let carrier = builder.qudit(0)?;
        builder.call(&definition, &[carrier], &[])?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let mut line = builder.drive_line(&carrier)?;
        let pulse = builder.square(20, amplitude.expr())?;
        builder.drive(&mut line, pulse)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let events = scheduled.events(10).unwrap();
    assert_eq!(events.root_events().len(), 2);
    assert!(matches!(&events.root_events()[0].kind, EventKind::Timed {
        kind, qudit: Some(0), duration_cycles: Some(40), ..
    } if kind == "drive"));
}
