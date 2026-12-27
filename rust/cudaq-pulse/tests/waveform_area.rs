// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::{collections::BTreeMap, f64::consts::PI};

use cudaq_pulse::{
    AreaEnvelope, AreaLength, AreaShape, Argument, BuildError, BuildResult, CompileOptions, Gate,
    GateCalibration, LineRole, NS, Param, Target, compile,
    export::{ExportOptions, Expression, Scalar, Waveform},
    kernel,
    system::QuantumSystem,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    areas: Vec<f64>,
    length_areas: Vec<f64>,
    cases: Vec<Case>,
    operations: Tutorial,
    automatic_limits: AutomaticLimits,
    linear_envelopes: LinearEnvelopes,
    explicit_gaussian_square_shapes: ExplicitSquares,
    explicit_area_shapes: Vec<ExplicitAreaShape>,
    explicit_sigma_solves: ExplicitSigmaSolves,
    gaussian_square_sigma_solves: GaussianSquareSigmaSolves,
    nonlinear_area_solves: NonlinearAreaSolves,
    custom_area_sweeps: Vec<CustomAreaSystem>,
}

#[derive(Deserialize)]
struct Case {
    system: serde_json::Value,
    amplitudes: Vec<f64>,
    solved: Vec<SolvedPulse>,
}

#[derive(Deserialize)]
struct SolvedPulse {
    duration: i64,
    amplitude: f64,
    sigma: f64,
}

#[derive(Deserialize)]
struct Tutorial {
    events: Vec<TutorialEvent>,
    calibrated_x_amplitude: f64,
}

#[derive(Deserialize)]
struct TutorialExport {
    events: Vec<TutorialEvent>,
}

#[derive(Deserialize)]
struct TutorialEvent {
    start_cycles: i64,
    duration_cycles: i64,
    frequency_hz: f64,
    phase_rad: f64,
    waveform: TutorialWaveform,
}

#[derive(Deserialize)]
struct TutorialWaveform {
    shape: String,
    params: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct AutomaticLimits {
    areas: Vec<f64>,
    cases: Vec<AutomaticCase>,
}

#[derive(Deserialize)]
struct AutomaticCase {
    system: serde_json::Value,
    solved: Vec<SolvedPulse>,
}

#[derive(Deserialize)]
struct LinearEnvelopes {
    system: serde_json::Value,
    areas: Vec<f64>,
    families: BTreeMap<String, BTreeMap<String, Vec<BTreeMap<String, f64>>>>,
}

#[derive(Deserialize)]
struct ExplicitSquares {
    system: serde_json::Value,
    cases: Vec<ExplicitSquare>,
}

#[derive(Deserialize)]
struct ExplicitSquare {
    duration: i64,
    sigma: f64,
    width: i64,
    area: f64,
    params: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct ExplicitAreaShape {
    shape: String,
    duration: i64,
    sigma: f64,
    beta: Option<f64>,
    area: f64,
    frequency_hz: f64,
    params: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct ExplicitSigmaSolves {
    system: serde_json::Value,
    cases: Vec<ExplicitSigmaCase>,
}

#[derive(Deserialize)]
struct ExplicitSigmaCase {
    shape: String,
    peak: Option<f64>,
    area: f64,
    frequency_hz: f64,
    params: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct GaussianSquareSigmaSolves {
    areas: Vec<f64>,
    cases: Vec<GaussianSquareSigmaCase>,
}

#[derive(Deserialize)]
struct GaussianSquareSigmaCase {
    system: serde_json::Value,
    sigma: f64,
    duration: Option<i64>,
    peak: Option<f64>,
    params: Vec<BTreeMap<String, f64>>,
}

#[derive(Deserialize)]
struct NonlinearAreaSolves {
    system: serde_json::Value,
    cases: Vec<NonlinearAreaCase>,
}

#[derive(Deserialize)]
struct NonlinearAreaCase {
    shape: String,
    area: f64,
    duration: Option<i64>,
    peak: Option<f64>,
    sigma: Option<f64>,
    params: BTreeMap<String, f64>,
    frequency_hz: f64,
    duration_cycles: i64,
}

#[kernel]
fn solved_envelope(envelope: AreaEnvelope, length: AreaLength, area: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pulse = area_pulse(&line, envelope, length, area)?;
    drive(&mut line, pulse)?;
}

#[kernel]
fn solved_drag_auto(area: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let transition = [1, 2];
    let tone = transition_tone(&qudit, LineRole::Drive, transition)?;
    let pulse = drag_area_auto(&line, transition, area)?;
    drive_with_tone(&mut line, pulse, tone)?;
}

#[kernel]
fn nonlinear_retarget() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let upper = transition_tone(&qudit, LineRole::Drive, [1, 2])?;
    let pulse = area_pulse(
        &line,
        AreaEnvelope::Gaussian,
        AreaLength::Fixed(48.into()),
        2.0,
    )?;
    drive_with_tone(&mut line, pulse, upper)?;
}

#[kernel]
fn nonlinear_custom() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let pulse = custom_samples_area(&line, &[0.5, 1.0, 0.5], None, 1.0)?;
    drive(&mut line, pulse)?;
}

#[test]
fn nonlinear_area_solves_and_refusals_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let fixture = fixture.nonlinear_area_solves;
    let mut system = QuantumSystem::from_dict(&fixture.system)?;
    let uncalibrated = system.clone();
    system.set_rabi_response(0, |amplitude, qudit, transition| {
        assert_eq!(qudit.index, 0);
        amplitude.tanh() * if transition == [1, 2] { 2.0 } else { 1.0 }
    })?;
    assert_ne!(system.qudit_handle(0)?, uncalibrated.qudit_handle(0)?);
    let mut calibrated_clone = system.clone();
    assert_eq!(system.qudit_handle(0)?, calibrated_clone.qudit_handle(0)?);
    calibrated_clone.set_rabi_response(0, |amplitude, _, _| 2.0 * amplitude.tanh())?;
    assert_ne!(system.qudit_handle(0)?, calibrated_clone.qudit_handle(0)?);
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    for case in fixture.cases {
        let length = match case.duration {
            Some(cycles) => AreaLength::Fixed(cycles.into()),
            None => case
                .peak
                .map_or(AreaLength::Automatic, AreaLength::PeakCeiling),
        };
        let kernel = match (case.shape.as_str(), case.sigma) {
            ("square", _) => solved_envelope(&target, AreaEnvelope::Square, length, case.area)?,
            ("cosine", _) => solved_envelope(&target, AreaEnvelope::Cosine, length, case.area)?,
            ("gaussian", None) => {
                solved_envelope(&target, AreaEnvelope::Gaussian, length, case.area)?
            }
            ("gaussian", Some(sigma)) => solved_shape(
                &target,
                AreaShape::Gaussian(sigma.into()),
                length,
                case.area,
            )?,
            ("tanh_ramp", Some(sigma)) => solved_shape(
                &target,
                AreaShape::TanhRamp(sigma.into()),
                length,
                case.area,
            )?,
            ("gaussian_square", Some(sigma)) => solved_shape(
                &target,
                AreaShape::GaussianSquare(sigma.into()),
                length,
                case.area,
            )?,
            ("drag", Some(sigma)) => solved_shape(
                &target,
                AreaShape::Drag {
                    transition: [1, 2],
                    sigma: sigma.into(),
                    beta: (-3.25).into(),
                },
                length,
                case.area,
            )?,
            ("drag", None) => solved_drag_auto(&target, case.area)?,
            (shape, _) => panic!("unexpected nonlinear area shape {shape}"),
        };
        let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        let result: TutorialExport = serde_json::from_slice(&program.export_v1(&export, None)?)?;
        let [event] = result.events.as_slice() else {
            panic!("one drive for each nonlinear area case");
        };
        assert_eq!(
            event.duration_cycles, case.duration_cycles,
            "{}",
            case.shape
        );
        assert!((event.frequency_hz - case.frequency_hz).abs() <= 1e-12 * case.frequency_hz);
        assert_eq!(event.waveform.shape, case.shape);
        assert_eq!(event.waveform.params.len(), case.params.len());
        for (name, expected) in case.params {
            let actual = event.waveform.params[&name];
            assert!(
                (actual - expected).abs() <= expected.abs().max(1.0) * 1e-12,
                "{} {name} at {} rad is {actual}, expected {expected}",
                case.shape,
                case.area,
            );
        }
    }
    assert!(matches!(
        linear_envelope(&target, AreaEnvelope::Gaussian, AreaLength::Fixed(48.into())),
        Err(BuildError::InvalidInput(message)) if message.contains("area known during recording")
    ));
    assert!(matches!(
        nonlinear_retarget(&target),
        Err(BuildError::InvalidInput(message)) if message.contains("cannot be retargeted")
    ));
    assert!(matches!(
        nonlinear_custom(&target),
        Err(BuildError::Calibration(_))
    ));
    assert!(matches!(
        solved_envelope(&target, AreaEnvelope::Square, AreaLength::Fixed(8.into()), 5.0),
        Err(BuildError::InvalidWaveform(message)) if message.contains("cannot reach")
    ));
    Ok(())
}

#[kernel]
fn solved_shape(shape: AreaShape, length: AreaLength, area: f64) {
    let qudit = qudit(0)?;
    let mut output = drive_line(&qudit)?;
    let tone = match &shape {
        AreaShape::Drag { transition, .. } => {
            transition_tone(&qudit, LineRole::Drive, *transition)?
        }
        _ => output.tone(),
    };
    let pulse = shaped_area_pulse(&output, shape, length, area)?;
    drive_with_tone(&mut output, pulse, tone)?;
}

#[test]
fn shaped_area_duration_solves_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let system = QuantumSystem::from_dict(&fixture.explicit_sigma_solves.system)?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    for case in fixture.explicit_sigma_solves.cases {
        let shape = match case.shape.as_str() {
            "gaussian" => AreaShape::Gaussian(16.5.into()),
            "tanh_ramp" => AreaShape::TanhRamp(16.5.into()),
            "drag" => AreaShape::Drag {
                transition: [1, 2],
                sigma: 16.5.into(),
                beta: (-3.25).into(),
            },
            shape => panic!("unexpected waveform {shape}"),
        };
        let length = case
            .peak
            .map_or(AreaLength::Automatic, AreaLength::PeakCeiling);
        let kernel = solved_shape(&target, shape, length, case.area)?;
        let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        let result: TutorialExport = serde_json::from_slice(&program.export_v1(&export, None)?)?;
        let [event] = result.events.as_slice() else {
            panic!("one drive for each area");
        };
        assert!((event.frequency_hz - case.frequency_hz).abs() <= 1e-12 * case.frequency_hz);
        assert_eq!(event.waveform.shape, case.shape);
        assert_eq!(event.waveform.params.len(), case.params.len());
        for (name, expected) in case.params {
            let actual = event.waveform.params[&name];
            assert!(
                (actual - expected).abs() <= expected.abs().max(1.0) * 1e-13,
                "{} {name} at {} rad and ceiling {:?} is {actual}, expected {expected}",
                case.shape,
                case.area,
                case.peak,
            );
        }
    }
    assert!(matches!(
        solved_shape(
            &target,
            AreaShape::Gaussian(16.5.into()),
            AreaLength::PeakCeiling(0.075),
            1000.0,
        ),
        Err(BuildError::LimitExceeded(_))
    ));
    assert!(matches!(
        solved_shape(
            &target,
            AreaShape::Gaussian(0.25.into()),
            AreaLength::Automatic,
            0.5,
        ),
        Err(BuildError::InvalidWaveform(_))
    ));
    Ok(())
}

#[derive(Deserialize)]
struct CustomAreaSystem {
    system: serde_json::Value,
    ratio: [i64; 2],
    data: Vec<f64>,
    cases: Vec<CustomAreaCase>,
}

#[derive(Deserialize)]
struct CustomAreaCase {
    kind: String,
    area: f64,
    waveform: serde_json::Value,
}

fn triangular(cycles: f64) -> f64 {
    1.0 - (cycles - 2.0).abs() / 2.0
}

#[kernel]
fn custom_function_area() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = custom_area(&line, 4, triangular, area.expr())?;
    drive(&mut line, pulse)?;
}

#[kernel]
fn custom_data_area(samples: &[f64], ratio: [i64; 2]) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = custom_samples_area(&line, samples, Some(ratio), area.expr())?;
    drive(&mut line, pulse)?;
}

#[test]
fn custom_function_and_samples_area_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    for case_system in fixture.custom_area_sweeps {
        let system = QuantumSystem::from_dict(&case_system.system)?;
        let target = system.target()?;
        let export = ExportOptions::new(system.name(), &target);
        let function = compile(&custom_function_area(&target)?, &CompileOptions::default())?;
        let samples = compile(
            &custom_data_area(&target, &case_system.data, case_system.ratio)?,
            &CompileOptions::default(),
        )?;
        for case in case_system.cases {
            let compiled = match case.kind.as_str() {
                "function" => &function,
                "samples" => &samples,
                other => panic!("unexpected custom waveform {other}"),
            };
            let program = compiled.lower(&[Argument::Float(case.area)])?;
            let result: serde_json::Value =
                serde_json::from_slice(&program.export_v1(&export, None)?)?;
            let [event] = result["events"].as_array().unwrap().as_slice() else {
                panic!("one drive for each area");
            };
            assert_eq!(event["duration_cycles"], 4);
            let actual = &event["waveform"];
            let expected = case.waveform;
            assert_eq!(actual["shape"], expected["shape"]);
            assert_eq!(actual["of"], expected["of"]);
            let factor = actual["params"]["factor"].as_f64().unwrap();
            let expected_factor = expected["params"]["factor"].as_f64().unwrap();
            assert!((factor - expected_factor).abs() <= expected_factor.abs().max(1.0) * 1e-13);
        }
        assert!(matches!(
            custom_data_area(&target, &[0.5, -0.5], [1, 1]),
            Err(BuildError::InvalidWaveform(_))
        ));
    }
    Ok(())
}

#[kernel]
fn shaped_gaussian(duration: i64, sigma: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = gaussian_area_with_sigma(&line, duration, sigma, area.expr())?;
    drive(&mut line, pulse)?;
}

#[kernel]
fn shaped_tanh_ramp(duration: i64, sigma: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = tanh_ramp_area_with_sigma(&line, duration, sigma, area.expr())?;
    drive(&mut line, pulse)?;
}

#[kernel]
fn shaped_drag(duration: i64, sigma: f64, beta: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let transition = [1, 2];
    let tone = transition_tone(&qudit, LineRole::Drive, transition)?;
    let pulse = drag_area_with_shape(&line, transition, duration, sigma, beta, area.expr())?;
    drive_with_tone(&mut line, pulse, tone)?;
}

#[test]
fn explicit_gaussian_tanh_and_drag_shapes_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    for case in fixture.explicit_area_shapes {
        let kernel = match case.shape.as_str() {
            "gaussian" => shaped_gaussian(&target, case.duration, case.sigma)?,
            "tanh_ramp" => shaped_tanh_ramp(&target, case.duration, case.sigma)?,
            "drag" => shaped_drag(&target, case.duration, case.sigma, case.beta.unwrap())?,
            shape => panic!("unexpected waveform {shape}"),
        };
        let compiled = compile(&kernel, &CompileOptions::default())?;
        assert_eq!(compiled.parameters()[0].name.as_ref(), "area");
        let program = compiled.lower(&[Argument::Float(case.area)])?;
        let result: TutorialExport = serde_json::from_slice(&program.export_v1(&export, None)?)?;
        let [event] = result.events.as_slice() else {
            panic!("one drive for each area");
        };
        assert_eq!(event.duration_cycles, case.duration);
        assert!((event.frequency_hz - case.frequency_hz).abs() <= 1e-12 * case.frequency_hz);
        assert_eq!(event.waveform.shape, case.shape);
        assert_eq!(event.waveform.params.len(), case.params.len());
        for (name, expected) in case.params {
            let actual = event.waveform.params[&name];
            assert!(
                (actual - expected).abs() <= expected.abs().max(1.0) * 1e-13,
                "{} {name} at {} rad is {actual}, expected {expected}",
                case.shape,
                case.area,
            );
        }
    }
    assert!(matches!(
        shaped_gaussian(&target, 80, 0.0),
        Err(BuildError::InvalidWaveform(_))
    ));
    Ok(())
}

#[kernel]
fn explicit_flat_top(duration: i64, sigma: f64, width: i64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let waveform = gaussian_square_area_with_shape(&line, duration, sigma, width, area.expr())?;
    drive(&mut line, waveform)?;
}

#[kernel]
fn inferred_flat_top(sigma: f64, length: AreaLength) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let waveform = shaped_area_pulse(
        &line,
        AreaShape::GaussianSquare(sigma.into()),
        length,
        area.expr(),
    )?;
    drive(&mut line, waveform)?;
}

#[test]
fn gaussian_square_explicit_sigma_solves_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let fixture = fixture.gaussian_square_sigma_solves;
    for case in fixture.cases {
        let system = QuantumSystem::from_dict(&case.system)?;
        let target = system.target()?;
        let length = match case.duration {
            Some(cycles) => AreaLength::Fixed(cycles.into()),
            None => case
                .peak
                .map_or(AreaLength::Automatic, AreaLength::PeakCeiling),
        };
        let shape = AreaShape::GaussianSquare(case.sigma.into());
        let swept = compile(
            &inferred_flat_top(&target, case.sigma, length.clone())?,
            &CompileOptions::default(),
        )?;
        assert_eq!(swept.parameters()[0].name.as_ref(), "area");
        assert_eq!(case.params.len(), fixture.areas.len());
        for (&area, expected) in fixture.areas.iter().zip(case.params) {
            let literal = compile(
                &solved_shape(&target, shape.clone(), length.clone(), area)?,
                &CompileOptions::default(),
            )?;
            for schedule in [swept.lower(&[Argument::Float(area)])?, literal.lower(&[])?] {
                let detail = schedule.detail()?;
                let [event] = detail.pulses.as_slice() else {
                    panic!("one Gaussian-square drive");
                };
                let waveform = detail.waveform(event.waveform.unwrap()).unwrap();
                assert_eq!(waveform.shape, "gaussian_square");
                assert_eq!(waveform.params.as_ref().unwrap().len(), expected.len());
                for (parameter, &value) in &expected {
                    let actual = scalar(waveform, parameter);
                    assert!(
                        (actual - value).abs() <= value.abs().max(1.0) * 1e-13,
                        "{parameter} at {area} rad with sigma {} is {actual}, expected {value}",
                        case.sigma,
                    );
                }
            }
        }
    }
    let target = QuantumSystem::from_spec("transmon_surface17")?.target()?;
    assert!(matches!(
        inferred_flat_top(&target, 2.0, AreaLength::Automatic),
        Err(BuildError::InvalidWaveform(_))
    ));
    assert!(matches!(
        inferred_flat_top(&target, 2e6, AreaLength::Automatic),
        Err(BuildError::InvalidDuration(_))
    ));
    Ok(())
}

#[test]
fn explicit_gaussian_square_shapes_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let ExplicitSquares { system, cases } = fixture.explicit_gaussian_square_shapes;
    let target = QuantumSystem::from_dict(&system)?.target()?;
    for case in cases {
        let kernel = explicit_flat_top(&target, case.duration, case.sigma, case.width)?;
        let compiled = compile(&kernel, &CompileOptions::default())?;
        let schedule = compiled.lower(&[Argument::Float(case.area)])?;
        let detail = schedule.detail()?;
        let [event] = detail.pulses.as_slice() else {
            panic!("one Gaussian-square drive");
        };
        let waveform = detail.waveform(event.waveform.unwrap()).unwrap();
        assert_eq!(waveform.shape, "gaussian_square");
        assert_eq!(waveform.params.as_ref().unwrap().len(), case.params.len());
        for (name, expected) in case.params {
            let actual = scalar(waveform, &name);
            assert!((actual - expected).abs() <= expected.abs().max(1.0) * 1e-13);
        }
    }
    Ok(())
}

#[kernel]
fn linear_envelope(envelope: AreaEnvelope, length: AreaLength) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = area_pulse(&line, envelope, length, area.expr())?;
    drive(&mut line, pulse)?;
}

#[test]
fn linear_area_envelope_sweeps_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let fixture = fixture.linear_envelopes;
    let target = QuantumSystem::from_dict(&fixture.system)?.target()?;
    for (shape, envelope) in [
        ("square", Some(AreaEnvelope::Square)),
        ("cosine", Some(AreaEnvelope::Cosine)),
        ("tanh_ramp", Some(AreaEnvelope::TanhRamp)),
        ("gaussian_square", None),
    ] {
        for (mode, length) in [
            ("fixed", AreaLength::Fixed(80_i64.into())),
            ("ceiling", AreaLength::PeakCeiling(0.025)),
            ("auto", AreaLength::Automatic),
        ] {
            let kernel = match envelope {
                Some(envelope) => linear_envelope(&target, envelope, length)?,
                None => flat_top_envelope(&target, length)?,
            };
            let compiled = compile(&kernel, &CompileOptions::default())?;
            assert_eq!(compiled.parameters()[0].name.as_ref(), "area");
            let expected = &fixture.families[shape][mode];
            assert_eq!(expected.len(), fixture.areas.len());
            for (&area, expected) in fixture.areas.iter().zip(expected) {
                let scheduled = compiled.lower(&[Argument::Float(area)])?;
                let detail = scheduled.detail()?;
                let [pulse] = detail.pulses.as_slice() else {
                    panic!("one drive for each area");
                };
                let waveform = detail.waveform(pulse.waveform.unwrap()).unwrap();
                assert_eq!(waveform.shape, shape);
                assert_eq!(waveform.params.as_ref().unwrap().len(), expected.len());
                for (parameter, &value) in expected {
                    let actual = scalar(waveform, parameter);
                    assert!(
                        (actual - value).abs() <= value.abs().max(1.0) * 1e-13,
                        "{shape}/{mode}, {area} rad: {parameter} is {actual}, expected {value}",
                    );
                }
            }
        }
    }
    Ok(())
}

#[kernel]
fn flat_top_envelope(length: AreaLength) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = gaussian_square_area(&line, length, area.expr())?;
    drive(&mut line, pulse)?;
}

#[kernel]
fn rabi() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    drive_gaussian_area(&mut line, NS.checked_scale(40.0)?, &area)
}

#[kernel]
fn rabi_length() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    drive_gaussian_area_with_ceiling(&mut line, 0.05, &area)?;
}

#[kernel]
fn rabi_known_area(area: f64, ceiling: f64) {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    drive_gaussian_area_with_ceiling(&mut line, ceiling, area)?;
}

#[kernel]
fn pi_pulses() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    drive_gaussian_area(&mut line, NS.checked_scale(40.0)?, PI)?;
    drive_gaussian_area_with_ceiling(&mut line, 0.2, PI)?;
    let pulse = gaussian_area_auto(&line, PI)?;
    drive(&mut line, pulse)?;
    let transition = [1, 2];
    let upper = transition_tone(&qudit, LineRole::Drive, transition)?;
    let pulse = drag_area_auto(&line, transition, PI)?;
    drive_with_tone(&mut line, pulse, upper)?;
}

#[kernel]
fn rabi_auto() {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let area = Param::<f64>::new(0, "area");
    let pulse = gaussian_area_auto(&line, &area)?;
    drive(&mut line, pulse)?;
}

fn scalar(waveform: &Waveform, parameter: &str) -> f64 {
    match waveform.params.as_ref().unwrap()[parameter].as_ref() {
        Some(Expression::Scalar(Scalar::Float(value))) => *value,
        Some(Expression::Scalar(Scalar::Int(value))) => *value as f64,
        _ => panic!("{parameter} should be numeric after lowering"),
    }
}

#[test]
fn operations_area_pulses_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let Some(GateCalibration::Drag(calibration)) = target.gate_calibration(0, Gate::X, [0, 1])
    else {
        panic!("the target should publish its X calibration");
    };
    assert_eq!(
        calibration.amplitude,
        fixture.operations.calibrated_x_amplitude
    );
    let program = compile(&pi_pulses(&target)?, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new(system.name(), &target);
    let actual: TutorialExport = serde_json::from_slice(&program.export_v1(&export, None)?)?;
    assert_eq!(actual.events.len(), fixture.operations.events.len());
    for (pulse, expected) in actual.events.iter().zip(fixture.operations.events) {
        assert_eq!(pulse.start_cycles, expected.start_cycles);
        assert_eq!(pulse.duration_cycles, expected.duration_cycles);
        assert_eq!(pulse.phase_rad, expected.phase_rad);
        let frequency = pulse.frequency_hz;
        assert!(
            (frequency - expected.frequency_hz).abs() <= 1e-12 * expected.frequency_hz,
            "{frequency} Hz differs from Python's {} Hz",
            expected.frequency_hz,
        );
        let waveform = &pulse.waveform;
        assert_eq!(waveform.shape, expected.waveform.shape);
        assert_eq!(waveform.params.len(), expected.waveform.params.len());
        for (parameter, expected) in expected.waveform.params {
            let actual = waveform.params[&parameter];
            assert!(
                (actual - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                "{} {parameter} {actual} differs from Python's {expected}",
                waveform.shape,
            );
        }
    }
    assert_eq!(
        actual.events[0].waveform.params["amplitude"],
        calibration.amplitude
    );
    Ok(())
}

#[test]
fn automatic_gaussian_obeys_python_bandwidth_and_controller_limits()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    let limits = fixture.automatic_limits;
    for case in limits.cases {
        let target = QuantumSystem::from_dict(&case.system)?.target()?;
        let compiled = compile(&rabi_auto(&target)?, &CompileOptions::default())?;
        assert_eq!(limits.areas.len(), case.solved.len());
        for (&area, expected) in limits.areas.iter().zip(case.solved) {
            let program = compiled.lower(&[Argument::Float(area)])?;
            let detail = program.detail()?;
            let [pulse] = detail.pulses.as_slice() else {
                panic!("one drive for each area");
            };
            assert_eq!(pulse.duration_cycles, Some(expected.duration));
            let waveform = detail.waveform(pulse.waveform.unwrap()).unwrap();
            assert_eq!(scalar(waveform, "sigma"), expected.sigma);
            let amplitude = scalar(waveform, "amplitude");
            assert!(amplitude.abs() <= 0.05);
            assert!((amplitude - expected.amplitude).abs() <= 1e-13);
        }
    }
    Ok(())
}

#[test]
fn fixed_gaussian_area_sweep_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    for case in fixture.cases {
        let system = QuantumSystem::from_dict(&case.system)?;
        let target = system.target()?;
        let compiled = compile(&rabi(&target)?, &CompileOptions::default())?;
        let [parameter] = compiled.parameters() else {
            panic!("only the area is a numeric parameter");
        };
        assert_eq!(parameter.name.as_ref(), "area");
        assert_eq!(case.amplitudes.len(), fixture.areas.len());
        for (&area, expected) in fixture.areas.iter().zip(case.amplitudes) {
            let program = compiled.lower(&[Argument::Float(area)])?;
            let detail = program.detail()?;
            let [pulse] = detail.pulses.as_slice() else {
                panic!("one drive for each area");
            };
            assert_eq!(pulse.qudit, Some(0));
            assert_eq!(pulse.frequency_hz, Some(target.qudit_frequencies_hz()[0]));
            assert_eq!(pulse.start_cycles, Some(0));
            assert_eq!(pulse.duration_cycles, Some(80));
            let waveform = detail.waveform(pulse.waveform.unwrap()).unwrap();
            assert_eq!(waveform.shape, "gaussian");
            assert_eq!(scalar(waveform, "duration"), 80.0);
            assert_eq!(scalar(waveform, "sigma"), 20.0);
            let amplitude = scalar(waveform, "amplitude");
            assert!(
                (amplitude - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "{} at {area} radians: {amplitude} differs from {expected}",
                system.name()
            );
        }
    }
    Ok(())
}

#[test]
fn solved_gaussian_length_sweep_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/waveform_area.json"))?;
    for case in fixture.cases {
        let system = QuantumSystem::from_dict(&case.system)?;
        let target = system.target()?;
        let options = CompileOptions::default();
        let compiled = compile(&rabi_length(&target)?, &options)?;
        assert_eq!(compiled.parameters()[0].name.as_ref(), "area");
        assert_eq!(fixture.length_areas.len(), case.solved.len());
        for (&area, expected) in fixture.length_areas.iter().zip(case.solved) {
            let runtime = compiled.lower(&[Argument::Float(area)])?;
            let fixed = compile(&rabi_known_area(&target, area, 0.05)?, &options)?.lower(&[])?;
            for program in [runtime, fixed] {
                let detail = program.detail()?;
                let [pulse] = detail.pulses.as_slice() else {
                    panic!("one drive for each area");
                };
                assert_eq!(pulse.duration_cycles, Some(expected.duration));
                let waveform = detail.waveform(pulse.waveform.unwrap()).unwrap();
                assert_eq!(scalar(waveform, "sigma"), expected.sigma);
                let amplitude = scalar(waveform, "amplitude");
                assert!(amplitude.abs() <= 0.05);
                assert!(
                    (amplitude - expected.amplitude).abs() <= 1e-13,
                    "{} at {area} radians: {amplitude} differs from {}",
                    system.name(),
                    expected.amplitude
                );
            }
        }
        assert!(matches!(
            rabi_known_area(&target, 1.0, 0.0),
            Err(BuildError::InvalidWaveform(_))
        ));
        assert!(matches!(
            rabi_known_area(&target, 1e10, 0.05),
            Err(BuildError::InvalidDuration(_))
        ));
    }
    Ok(())
}

#[test]
fn gaussian_area_needs_physical_rate_and_fixed_length() -> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn length_parameter() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let length = Param::<i64>::new(0, "length");
        drive_gaussian_area(&mut line, length.expr(), 1.0)
    }

    #[kernel]
    fn carrier_parameter() -> BuildResult<()> {
        let qudit = runtime_qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive_gaussian_area(&mut line, 80, 1.0)
    }

    let target = QuantumSystem::from_spec("transmon_surface17")?.target()?;
    let restored = Target::from_json(target.canonical_json())?;
    assert_eq!(target.canonical_json(), restored.canonical_json());
    assert!(matches!(rabi(&restored), Err(BuildError::Calibration(_))));
    assert!(matches!(
        length_parameter(&target),
        Err(BuildError::InvalidDuration(_))
    ));
    assert!(matches!(
        carrier_parameter(&target),
        Err(BuildError::Calibration(_))
    ));
    Ok(())
}
