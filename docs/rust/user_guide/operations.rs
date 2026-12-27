// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::PI;

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Gate, GateCalibration, LineRole, NS, Param, Target,
    Time, compile, export::ExportOptions, kernel, system::QuantumSystem,
};
use serde_json::json;

// [docs:probe]
#[kernel]
fn measure() {
    let qudit = qudit(0)?;
    let mut acquisition = readout_line(&qudit)?;
    let envelope = square(400, 0.05)?;
    let probe = probe(&mut acquisition, envelope)?;
    let weights = square_complex(320, 1.0, 0.0)?;
    let threshold = Param::<f64>::new(0, "threshold");
    let levels = [
        [0.0.into(), 0.0.into(), threshold.expr()],
        [1.0.into(), 0.0.into(), 0.0.into()],
    ];
    acquire_with_level_expressions(probe, weights, 64, &levels)?;
}
// [/docs:probe]

// [docs:detune]
#[kernel]
fn detune(length: i64) {
    let a = qudit(0)?;
    let d = qudit(1)?;
    let mut tuning = coupling_line(&[a])?;
    let mut pair = coupling_line(&[a, d])?;
    let mut control = drive_line(&a)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let forward = square(length, amplitude.expr())?;
    let back = square(length, -amplitude.expr())?;
    drive_coupling(&mut tuning, forward)?;
    drive_coupling(&mut tuning, back)?;
    sync(&mut tuning, &mut pair, &mut control)?;
    wait(&mut pair, NS.checked_scale(20.0)?)?;
}
// [/docs:detune]

// [docs:t_state]
#[kernel]
fn t_state() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let half_y = drive_calibration(&control, Gate::Y90, [0, 1])?;
    let phase = drive_calibration(&control, Gate::T, [0, 1])?;
    drive_calibrated(&mut control, half_y)?;
    drive_calibrated(&mut control, phase)?;
}
// [/docs:t_state]

// [docs:samples]
#[kernel]
fn raw(samples_1ghz: &[f64]) {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    // A 1 GHz sample clock with a 2 GHz program clock.
    let envelope = custom_samples_at_rate(samples_1ghz, Some([1, 2]))?;
    drive(&mut control, envelope)?;
}
// [/docs:samples]

// [docs:compose]
#[kernel]
fn combined(duration: Time) {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let wide = gaussian(duration.clone(), 0.5, NS.checked_scale(8.0)?)?;
    let narrow = gaussian(duration, 0.3, NS.checked_scale(5.0)?)?;
    let combined = wf_add(wide, narrow)?;
    let scaled = wf_scale(wide, 0.5)?;
    let inverted = wf_neg(wide)?;
    drive(&mut control, combined)?;
    drive(&mut control, scaled)?;
    drive(&mut control, inverted)?;
}
// [/docs:compose]

// [docs:derivative]
#[kernel]
fn x90() {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let amp = Param::<f64>::new(0, "amp");
    let beta = Param::<f64>::new(1, "beta");
    let envelope = cosine(40, 1.0)?;
    let i = wf_scale(envelope, amp.expr())?;
    let derivative = derivative(envelope)?;
    let q = wf_scale_complex(derivative, 0.0, beta.expr())?;
    let drag = wf_add(i, q)?;
    drive(&mut control, drag)?;
}
// [/docs:derivative]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chip = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let options = CompileOptions::default();
    docs_snippets::region("probe"); // docs:hide
    let probe = compile(&measure(&chip)?, &options)?.lower(&[Argument::Float(0.2)])?;
    let detail = probe.detail()?;
    let window = &detail.acquisitions[0];
    assert_eq!(window.window_start_cycles, Some(64));
    assert_eq!(window.window_cycles, Some(320));
    assert_eq!(window.levels[0], [0.0, 0.0, 0.2]);
    docs_snippets::region("detune"); // docs:hide
    let pair = Target::from_json(include_str!("../targets/operations_detune.json"))?;
    let _ = compile(&detune(&pair, 60)?, &options)?.lower(&[Argument::Float(0.31)])?;
    docs_snippets::region("t_state"); // docs:hide
    let _ = compile(&t_state(&chip)?, &options)?.lower(&[])?;
    docs_snippets::region("samples"); // docs:hide
    let samples = [0.0, 0.25, 0.75, 1.0, 1.0, 0.75, 0.25, 0.0];
    let program = compile(&raw(&chip, &samples)?, &options)?.lower(&[])?;
    assert_eq!(program.timing()?.scheduled_line_end_cycles(), 16);

    // [docs:rotation_area]
    docs_snippets::region("rotation_area"); // docs:hide
    #[kernel]
    fn pi_pulses() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        drive_gaussian_area(&mut d, NS.checked_scale(40.0)?, PI)?;
        drive_gaussian_area_with_ceiling(&mut d, 0.2, PI)?;
        let pulse = gaussian_area_auto(&d, PI)?;
        drive(&mut d, pulse)?;
        let transition = [1, 2];
        let upper = transition_tone(&q, LineRole::Drive, transition)?;
        let pulse = drag_area_auto(&d, transition, PI)?;
        drive_with_tone(&mut d, pulse, upper)?;
    }

    let qs = QuantumSystem::from_spec("transmon_surface17")?;
    let target = qs.target()?;
    let program = compile(&pi_pulses(&target)?, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new(qs.name(), &target);
    let report: serde_json::Value = serde_json::from_slice(&program.export_v1(&export, None)?)?;
    let events = report["events"].as_array().expect("controller events");
    for event in events {
        println!("{}", event["waveform"]["params"]);
    }
    let Some(GateCalibration::Drag(x)) = target.gate_calibration(0, Gate::X, [0, 1]) else {
        panic!("the device needs its X calibration");
    };
    assert_eq!(
        events[0]["waveform"]["params"]["amplitude"].as_f64(),
        Some(x.amplitude),
    );
    // [/docs:rotation_area]

    // [docs:calibrated_area]
    docs_snippets::region("calibrated_area"); // docs:hide
    let measured = 1.03; // rad/ns at amplitude 1
    let tuned = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "chip",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0,
            "frequency_hz": 5.0e9,
            "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0,
            "t2_star_us": 0.0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": measured},
            "calibrations": [{"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0, "area_rad": PI * 1.004}],
        }],
    }))?;
    let target = tuned.target()?;
    let Some(GateCalibration::Drag(pulse)) = target.gate_calibration(0, Gate::X, [0, 1]) else {
        panic!("the device needs its X calibration");
    };
    println!("{:.8}", pulse.amplitude);
    // [/docs:calibrated_area]

    // [docs:area_sweep]
    docs_snippets::region("area_sweep"); // docs:hide
    #[kernel]
    fn rabi() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut drive = drive_line(&qudit)?;
        let area = Param::<f64>::new(0, "area");
        drive_gaussian_area(&mut drive, NS.checked_scale(40.0)?, &area)
    }

    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let compiled = compile(&rabi(&target)?, &CompileOptions::default())?;
    for step in 0..=50 {
        let area = -PI + 2.0 * PI * f64::from(step) / 50.0;
        let program = compiled.lower(&[Argument::Float(area)])?;
        assert_eq!(program.duration_cycles()?, 80);
    }
    // [/docs:area_sweep]

    // [docs:area_length_sweep]
    docs_snippets::region("area_length_sweep"); // docs:hide
    #[kernel]
    fn rabi_length() {
        let qudit = qudit(0)?;
        let mut drive = drive_line(&qudit)?;
        let area = Param::<f64>::new(0, "area");
        drive_gaussian_area_with_ceiling(&mut drive, 0.05, &area)?;
    }

    let compiled = compile(&rabi_length(&target)?, &CompileOptions::default())?;
    let mut lengths = Vec::new();
    for step in 1..=4 {
        let area = PI * f64::from(step) / 4.0;
        lengths.push(
            compiled
                .lower(&[Argument::Float(area)])?
                .duration_cycles()?,
        );
    }
    assert_eq!(lengths, [53, 106, 158, 211]);
    // [/docs:area_length_sweep]

    docs_snippets::region("compose"); // docs:hide
    let _ = compile(&combined(&chip, NS.checked_scale(40.0)?)?, &options)?.lower(&[])?;
    docs_snippets::region("derivative"); // docs:hide
    let _ =
        compile(&x90(&chip)?, &options)?.lower(&[Argument::Float(0.2), Argument::Float(0.5)])?;
    Ok(())
}
