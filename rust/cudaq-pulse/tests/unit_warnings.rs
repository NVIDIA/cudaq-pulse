// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, Gate, IrLevel, Kernel, KernelBuilder, NS, Param,
    RoundDirection, Target, UnitWarning, compile, system::QuantumSystem,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Warning {
    message: String,
}

fn target(clock_ghz: f64) -> Target {
    QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "unit_warning_reference",
        "clock_ghz": clock_ghz,
        "qudits": [{"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -3e8,
                    "t1_us": 50, "t2_star_us": 30}]
    }))
    .unwrap()
    .target()
    .unwrap()
}

fn compare(case: &str, actual: &[UnitWarning], lines: &[u32]) {
    let expected: BTreeMap<String, Vec<Warning>> =
        serde_json::from_str(include_str!("../../../tests/parity/unit_warnings.json")).unwrap();
    let expected = &expected[case];
    assert_eq!(actual.len(), expected.len(), "{case}: {actual:?}");
    assert_eq!(actual.len(), lines.len());
    for ((warning, reference), line) in actual.iter().zip(expected).zip(lines) {
        assert_eq!(warning.to_string(), reference.message);
        assert_eq!(warning.location.file(), file!());
        assert_eq!(warning.location.line(), *line);
    }
}

fn record_bare(builder: &mut KernelBuilder<'_>, lines: &mut Vec<u32>) -> BuildResult<()> {
    let qudit = builder.qudit(0)?;
    let mut drive = builder.drive_line(&qudit)?;
    lines.push(line!() + 1);
    let wave = builder.square(20, 0.1)?;
    builder.drive(&mut drive, wave)?;
    lines.push(line!() + 1);
    builder.wait(&mut drive, 100)?;
    lines.push(line!() + 1);
    let wave = builder.drag(NS.checked_scale(16.0)?, 0.6, NS.checked_scale(2.0)?, 0.3)?;
    builder.drive(&mut drive, wave)?;
    lines.push(line!() + 1);
    let wave = builder.gaussian(NS.checked_scale(40.0)?, 0.1, 10.0)?;
    builder.drive(&mut drive, wave)?;
    lines.push(line!() + 1);
    let wave = builder.gaussian_square(NS.checked_scale(40.0)?, 0.1, NS.checked_scale(2.0)?, 20)?;
    builder.drive(&mut drive, wave)?;
    let tone = drive.tone();
    lines.push(line!() + 1);
    builder.shift_frequency(tone, 5)?;
    lines.push(line!() + 1);
    builder.set_frequency(tone, 5000.1)
}

#[test]
fn opt_in_diagnostics_survive_compilation_without_changing_the_program() {
    let target = target(2.0);
    let unchecked = Kernel::new("bare", &target, |builder| {
        record_bare(builder, &mut Vec::new())
    })
    .unwrap();
    let mut lines = Vec::new();
    let checked = Kernel::new("bare", &target, |builder| {
        builder.enable_unit_warnings();
        record_bare(builder, &mut lines)?;
        assert_eq!(builder.unit_warnings().len(), lines.len());
        Ok(())
    })
    .unwrap();
    assert!(unchecked.unit_warnings().is_empty());
    assert_eq!(checked.packed_words(), unchecked.packed_words());
    compare("bare", checked.unit_warnings(), &lines);
    let opts = CompileOptions::default();
    let unchecked = compile(&unchecked, &opts).unwrap();
    let compiled = compile(&checked, &opts).unwrap();
    assert!(unchecked.unit_warnings().is_empty());
    assert_eq!(compiled.unit_warnings(), checked.unit_warnings());
    assert_eq!(
        compiled.lower(&[]).unwrap().mlir(IrLevel::Pulse).unwrap(),
        unchecked.lower(&[]).unwrap().mlir(IrLevel::Pulse).unwrap(),
    );
}

fn helper(builder: &mut KernelBuilder<'_>, line: &mut DriveLine) -> BuildResult<u32> {
    let source = line!() + 1;
    builder.wait(line, 40)?;
    Ok(source)
}

#[test]
fn warning_locations_follow_helpers_and_waveform_operands() {
    let target = target(2.0);
    let mut helper_line = 0;
    let kernel = Kernel::new("helper", &target, |builder| {
        builder.enable_unit_warnings();
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        helper_line = helper(builder, &mut line)?;
        Ok(())
    })
    .unwrap();
    compare("helper", kernel.unit_warnings(), &[helper_line]);

    let mut lines = Vec::new();
    let kernel = Kernel::new("shapes", &target, |builder| {
        builder.enable_unit_warnings();
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        lines.push(line!() + 1);
        let wave = builder.cosine(16, 0.1)?;
        builder.drive(&mut drive, wave)?;
        lines.extend([line!() + 1; 2]);
        let wave = builder.tanh_ramp(40, 0.1, 4)?;
        builder.drive(&mut drive, wave)?;
        lines.push(line!() + 1);
        let wave = builder.custom(12, |_| 0.1)?;
        builder.drive(&mut drive, wave)
    })
    .unwrap();
    compare("shapes", kernel.unit_warnings(), &lines);
}

#[test]
fn diagnostic_numbers_match_python_on_a_sub_ghz_clock() {
    let target = target(0.5);
    let mut lines = Vec::new();
    let kernel = Kernel::new("metric", &target, |builder| {
        builder.enable_unit_warnings();
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        lines.push(line!() + 1);
        builder.wait(&mut drive, 13)?;
        lines.push(line!() + 1);
        builder.shift_frequency(drive.tone(), -1e-5)?;
        lines.push(line!() + 1);
        builder.wait(&mut drive, 1_500_000)
    })
    .unwrap();
    compare("metric", kernel.unit_warnings(), &lines);
}

#[test]
fn target_system_preserves_bare_carriers_and_explicit_units_stay_quiet() {
    let registered = json!({"format": "cudaq-pulse.system/1", "name": "transmon_surface17"});
    let inline = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))
    .unwrap();
    for definition in [registered, inline] {
        let target = QuantumSystem::from_dict(&definition)
            .unwrap()
            .target()
            .unwrap();
        let mut source = 0;
        let kernel = Kernel::new("carrier", &target, |builder| {
            builder.enable_unit_warnings();
            let qudit = builder.qudit(0)?;
            let drive = builder.drive_line(&qudit)?;
            source = line!() + 1;
            builder.shift_frequency(drive.tone(), 5)
        })
        .unwrap();
        compare("carrier", kernel.unit_warnings(), &[source]);

        let silent = Kernel::new("silent", &target, |builder| {
            builder.enable_unit_warnings();
            let qudit = builder.qudit(0)?;
            let mut drive = builder.drive_line(&qudit)?;
            let wave = builder.square(NS.checked_scale(20.0)?, 0.1)?;
            builder.drive(&mut drive, wave)?;
            builder.wait(&mut drive, 0)?;
            let rounded = builder.round_duration(
                (&mut drive).into(),
                NS.checked_scale(10.3)?,
                RoundDirection::Nearest,
            )?;
            builder.wait(&mut drive, rounded)?;
            let time = Param::<i64>::new(0, "time");
            builder.wait(&mut drive, time.expr())?;
            let flip = drive.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(&mut drive, flip)?;
            builder.shift_frequency(drive.tone(), 5e6)?;
            builder.shift_frequency(drive.tone(), 0)?;
            builder.set_frequency(drive.tone(), 6e9)
        })
        .unwrap();
        assert!(silent.unit_warnings().is_empty());
    }
}
