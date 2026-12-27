// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, Gate, IrLevel, NS, Param, RoundDirection, Target,
    UnitWarning, compile, kernel, system::QuantumSystem,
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

#[kernel(helper)]
fn record_bare(lines: &mut Vec<u32>) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut output = drive_line(&qudit)?;
    lines.push(line!() + 1);
    let wave = square(20, 0.1)?;
    drive(&mut output, wave)?;
    lines.push(line!() + 1);
    wait(&mut output, 100)?;
    lines.push(line!() + 1);
    let wave = drag(NS.checked_scale(16.0)?, 0.6, NS.checked_scale(2.0)?, 0.3)?;
    drive(&mut output, wave)?;
    lines.push(line!() + 1);
    let wave = gaussian(NS.checked_scale(40.0)?, 0.1, 10.0)?;
    drive(&mut output, wave)?;
    lines.push(line!() + 1);
    let wave = gaussian_square(NS.checked_scale(40.0)?, 0.1, NS.checked_scale(2.0)?, 20)?;
    drive(&mut output, wave)?;
    let tone = output.tone();
    lines.push(line!() + 1);
    shift_frequency(tone, 5)?;
    lines.push(line!() + 1);
    set_frequency(tone, 5000.1)
}

#[test]
fn opt_in_diagnostics_survive_compilation_without_changing_the_program() {
    let target = target(2.0);
    #[kernel]
    fn bare(checked: bool, lines: &mut Vec<u32>) -> BuildResult<()> {
        if checked {
            enable_unit_warnings();
        }
        inline(record_bare(lines))
    }
    let unchecked = bare(&target, false, &mut Vec::new()).unwrap();
    let mut lines = Vec::new();
    let checked = bare(&target, true, &mut lines).unwrap();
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

#[kernel(helper)]
fn helper(line: &mut DriveLine) -> BuildResult<u32> {
    let source = line!() + 1;
    wait(line, 40)?;
    Ok(source)
}

#[test]
fn warning_locations_follow_helpers_and_waveform_operands() {
    let target = target(2.0);
    #[kernel]
    fn helper_probe(helper_line: &mut u32) -> BuildResult<()> {
        enable_unit_warnings();
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        *helper_line = inline(helper(&mut line))?;
        Ok(())
    }
    let mut helper_line = 0;
    let kernel = helper_probe(&target, &mut helper_line).unwrap();
    compare("helper", kernel.unit_warnings(), &[helper_line]);

    #[kernel]
    fn shapes(lines: &mut Vec<u32>) -> BuildResult<()> {
        enable_unit_warnings();
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        lines.push(line!() + 1);
        let wave = cosine(16, 0.1)?;
        drive(&mut output, wave)?;
        lines.extend([line!() + 1; 2]);
        let wave = tanh_ramp(40, 0.1, 4)?;
        drive(&mut output, wave)?;
        lines.push(line!() + 1);
        let wave = custom(12, |_| 0.1)?;
        drive(&mut output, wave)
    }
    let mut lines = Vec::new();
    let kernel = shapes(&target, &mut lines).unwrap();
    compare("shapes", kernel.unit_warnings(), &lines);
}

#[test]
fn diagnostic_numbers_match_python_on_a_sub_ghz_clock() {
    let target = target(0.5);
    #[kernel]
    fn metric(lines: &mut Vec<u32>) -> BuildResult<()> {
        enable_unit_warnings();
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        lines.push(line!() + 1);
        wait(&mut output, 13)?;
        lines.push(line!() + 1);
        shift_frequency(output.tone(), -1e-5)?;
        lines.push(line!() + 1);
        wait(&mut output, 1_500_000)
    }
    let mut lines = Vec::new();
    let kernel = metric(&target, &mut lines).unwrap();
    compare("metric", kernel.unit_warnings(), &lines);
}

#[test]
fn target_system_preserves_bare_carriers_and_explicit_units_stay_quiet() {
    #[kernel]
    fn carrier(source: &mut u32) -> BuildResult<()> {
        enable_unit_warnings();
        let qudit = qudit(0)?;
        let output = drive_line(&qudit)?;
        *source = line!() + 1;
        shift_frequency(output.tone(), 5)
    }

    #[kernel]
    fn silent() -> BuildResult<()> {
        enable_unit_warnings();
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        let wave = square(NS.checked_scale(20.0)?, 0.1)?;
        drive(&mut output, wave)?;
        wait(&mut output, 0)?;
        let rounded = round_duration(
            (&mut output).into(),
            NS.checked_scale(10.3)?,
            RoundDirection::Nearest,
        )?;
        wait(&mut output, rounded)?;
        let time = Param::<i64>::new(0, "time");
        wait(&mut output, time.expr())?;
        let flip = drive_calibration(&output, Gate::X, [0, 1])?;
        drive_calibrated(&mut output, flip)?;
        shift_frequency(output.tone(), 5e6)?;
        shift_frequency(output.tone(), 0)?;
        set_frequency(output.tone(), 6e9)
    }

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
        let kernel = carrier(&target, &mut source).unwrap();
        compare("carrier", kernel.unit_warnings(), &[source]);
        let silent = silent(&target).unwrap();
        assert!(silent.unit_warnings().is_empty());
    }
}
