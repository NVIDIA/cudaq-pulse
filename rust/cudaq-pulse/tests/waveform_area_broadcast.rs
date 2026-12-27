// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    AreaEnvelope, AreaLength, BuildError, CompileOptions, LoopMode, Scheduled, compile,
    export::{ExportOptions, Waveform, sample_waveform},
    kernel,
    system::QuantumSystem,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Fixture {
    system: Value,
    cases: Vec<Case>,
    expanded: Vec<Case>,
    rejected: String,
    implicit: Vec<ImplicitCase>,
    implicit_rejected: Option<String>,
    subset_rejected: Option<String>,
    combined: RepeatedCase,
    selected: Vec<Case>,
}

#[derive(Clone, Deserialize)]
struct Case {
    selected: Option<i64>,
    members: Vec<i64>,
    frequency_hz: f64,
    duration: i64,
    center_amplitude: f64,
}

#[derive(Deserialize)]
struct RepeatedCase {
    count: usize,
    drive: Case,
}

#[derive(Deserialize)]
struct ImplicitCase {
    area: f64,
    requested_duration: Option<i64>,
    drive: Case,
}

#[kernel]
fn rotate_on_broadcast(selected: i64) {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let chosen = qudit(selected)?;
    let mut line = broadcast_drive_line(&[b, a])?;
    let waveform = area_pulse_for_qudit(
        &line,
        &chosen,
        AreaEnvelope::Gaussian,
        AreaLength::Fixed(40.into()),
        2.0,
    )?;
    drive(&mut line, waveform)?;
}

#[kernel]
fn rotate_in_expanded_loop() {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut line = broadcast_drive_line(&[a, b])?;
    let mut waveform = area_pulse_for_qudit(
        &line,
        &b,
        AreaEnvelope::Gaussian,
        AreaLength::Fixed(40.into()),
        2.0,
    )?;
    for _ in 0..3 {
        waveform = wf_neg(waveform)?;
        drive(&mut line, waveform)?;
    }
}

#[kernel]
fn rotate_all(area: f64, length: AreaLength, with_tone: bool) {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut line = broadcast_drive_line(&[a, b])?;
    let waveform = if with_tone {
        area_pulse_with_tone(
            &line,
            line.tone(),
            AreaEnvelope::Gaussian,
            length.clone(),
            area,
        )?
    } else {
        area_pulse(&line, AreaEnvelope::Gaussian, length.clone(), area)?
    };
    drive(&mut line, waveform)?;
}

#[kernel]
fn rotate_subset() {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let shared = broadcast_drive_line(&[a, b])?;
    let waveform = area_pulse(
        &shared,
        AreaEnvelope::Gaussian,
        AreaLength::Fixed(40.into()),
        2.0,
    )?;
    let mut direct = drive_line_named(&a, "direct")?;
    drive(&mut direct, waveform)?;
}

#[kernel]
fn rotate_combined() {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut line = broadcast_drive_line(&[a, b])?;
    let length = AreaLength::Fixed(40.into());
    let first = area_pulse_for_qudit(&line, &a, AreaEnvelope::Gaussian, length.clone(), 0.5)?;
    let second = area_pulse_for_qudit(&line, &b, AreaEnvelope::Gaussian, length, 1.0)?;
    let waveform = wf_add(first, second)?;
    repeat(0..10, LoopMode::Recorded, {
        drive(&mut line, waveform)?;
    })?;
}

#[kernel]
fn rotate_selected() {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut line = broadcast_drive_line(&[a, b])?;
    let length = AreaLength::Fixed(40.into());
    let first = area_pulse_for_qudit(&line, &a, AreaEnvelope::Gaussian, length.clone(), 0.5)?;
    let other = area_pulse_for_qudit(&line, &b, AreaEnvelope::Gaussian, length, 1.0)?;
    let mut probe = readout_line(&a)?;
    let condition = readout(&mut probe, square(16, 0.05)?)?;
    let waveform = select_waveform(condition, other, first)?;
    drive(&mut line, waveform)?;
}

fn check_drives(
    program: &Scheduled,
    export: &ExportOptions<'_>,
    cases: &[Case],
) -> Result<(), Box<dyn std::error::Error>> {
    let document: Value = serde_json::from_slice(&program.export_v1(export, None)?)?;
    let drives: Vec<_> = document["events"]
        .as_array()
        .expect("controller events")
        .iter()
        .filter(|event| event["kind"] == "drive")
        .collect();
    assert_eq!(drives.len(), cases.len());
    for (event, case) in drives.into_iter().zip(cases) {
        assert_eq!(event["qudits"], json!(case.members));
        assert_eq!(event["frequency_hz"].as_f64(), Some(case.frequency_hz));
        assert_eq!(event["duration_cycles"].as_i64(), Some(case.duration));
        let waveform: Waveform = serde_json::from_value(event["waveform"].clone())?;
        let samples = sample_waveform(&waveform, case.duration, 1, 1)?;
        let amplitude = samples.re[case.duration as usize / 2];
        assert!(
            (amplitude - case.center_amplitude).abs() < 1e-12,
            "{amplitude}"
        );
    }
    Ok(())
}

#[test]
fn broadcast_area_calibration_uses_the_selected_member() -> Result<(), Box<dyn std::error::Error>> {
    let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
        "../../../tests/parity/waveform_area_broadcast.json"
    ))?;
    for fixture in fixtures {
        let system = QuantumSystem::from_dict(&fixture.system)?;
        let target = system.target()?;
        let export = ExportOptions::new(system.name(), &target);
        for case in fixture.cases {
            let kernel = rotate_on_broadcast(&target, case.selected.expect("selected carrier"))?;
            let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
            check_drives(&program, &export, &[case])?;
        }
        let loop_kernel = rotate_in_expanded_loop(&target)?;
        let program = compile(&loop_kernel, &CompileOptions::default())?.lower(&[])?;
        check_drives(&program, &export, &fixture.expanded)?;
        assert_eq!(fixture.rejected, "wrong_argument");
        assert!(matches!(
            rotate_on_broadcast(&target, 2).err(),
            Some(BuildError::InvalidInput(message))
                if message.contains("does not reach the selected physical carrier")
        ));

        if let Some(error) = fixture.implicit_rejected {
            assert_eq!(error, "wrong_argument");
            assert!(fixture.implicit.is_empty());
            for with_tone in [false, true] {
                assert!(matches!(
                    rotate_all(&target, 2.0, AreaLength::Fixed(40.into()), with_tone).err(),
                    Some(BuildError::InvalidInput(message)) if message.contains("Rabi rates differ")
                ));
            }
            continue;
        }
        for case in fixture.implicit {
            let length = case
                .requested_duration
                .map_or(AreaLength::Automatic, |cycles| {
                    AreaLength::Fixed(cycles.into())
                });
            for with_tone in [false, true] {
                let kernel = rotate_all(&target, case.area, length.clone(), with_tone)?;
                let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
                check_drives(&program, &export, std::slice::from_ref(&case.drive))?;
            }
        }
        assert_eq!(fixture.subset_rejected.as_deref(), Some("wrong_argument"));
        assert!(matches!(
            rotate_subset(&target).err(),
            Some(BuildError::InvalidInput(message))
                if message.contains("reaching all its physical carriers")
        ));
    }
    Ok(())
}

#[test]
fn combined_broadcast_area_keeps_each_rate_through_loops_and_choices()
-> Result<(), Box<dyn std::error::Error>> {
    let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
        "../../../tests/parity/waveform_area_broadcast.json"
    ))?;
    for fixture in fixtures {
        let system = QuantumSystem::from_dict(&fixture.system)?;
        let target = system.target()?;
        let export = ExportOptions::new(system.name(), &target);
        let compiled = compile(&rotate_combined(&target)?, &CompileOptions::default())?;
        assert!(compiled.mlir()?.contains("scf.for"));
        let program = compiled.lower(&[])?;
        check_drives(
            &program,
            &export,
            &vec![fixture.combined.drive; fixture.combined.count],
        )?;
        let selected =
            compile(&rotate_selected(&target)?, &CompileOptions::default())?.lower(&[])?;
        check_drives(&selected, &export, &fixture.selected)?;
    }
    Ok(())
}
