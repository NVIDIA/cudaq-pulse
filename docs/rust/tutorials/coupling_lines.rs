// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Detail, ErrorKind, Gate, Kernel, NS, Param,
    Scheduled, Target,
    builder::{CouplingPlacement, CouplingPump},
    compile,
    export::{ExportOptions, sample_waveform},
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct CouplingOutput {
    controller: i64,
    grid_cycles: u64,
    sample_rate: [i64; 2],
    limits: VoltageLimits,
}

#[derive(Deserialize)]
struct VoltageLimits {
    amplitude_per_volt: f64,
    max_volts: f64,
    max_volts_per_ns: f64,
}

impl CouplingOutput {
    fn placement(&self) -> CouplingPlacement {
        CouplingPlacement {
            controller: Some(self.controller),
            grid_cycles: self.grid_cycles,
            ..CouplingPlacement::default()
        }
    }
}

// [docs:transmon_line]
fn detuned_ramsey(
    target: &Target,
    placement: CouplingPlacement,
) -> Result<CompiledKernel, Box<dyn std::error::Error>> {
    let kernel = Kernel::new("detuned_ramsey", target, |builder| {
        let z2 = builder.qudit(14)?;
        let mut flux = builder.coupling_line_with_placement(&[z2], placement)?;
        let mut drive = builder.drive_line(&z2)?;
        let x90 = drive.calibration(builder, Gate::X90, [0, 1])?;
        builder.drive_calibrated(&mut drive, x90)?;
        builder.sync(&mut [(&mut flux).into(), (&mut drive).into()])?;
        let amplitude = Param::<f64>::new(0, "flux");
        let detune = builder.gaussian_square(
            NS.checked_scale(80.0)?,
            amplitude.expr(),
            NS.checked_scale(8.0)?,
            NS.checked_scale(40.0)?,
        )?;
        builder.drive_coupling(&mut flux, detune)?;
        builder.sync(&mut [(&mut flux).into(), (&mut drive).into()])?;
        builder.drive_calibrated(&mut drive, x90)
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?)
}
// [/docs:transmon_line]

// [docs:cat_line]
fn hold(
    target: &Target,
    placement: CouplingPlacement,
) -> Result<CompiledKernel, Box<dyn std::error::Error>> {
    let kernel = Kernel::new("hold", target, |builder| {
        let storage = builder.qudit(0)?;
        let buffer = builder.qudit(1)?;
        let mut pump = builder.coupling_line_with_placement(&[storage, buffer], placement)?;
        let mut buffer_drive = builder.drive_line(&buffer)?;
        let tone = builder.coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz: 1.0e9,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        builder.sync(&mut [(&mut pump).into(), (&mut buffer_drive).into()])?;
        let amplitude = Param::<f64>::new(0, "pump");
        let pulse = builder.gaussian_square(
            NS.checked_scale(200.0)?,
            amplitude.expr(),
            NS.checked_scale(8.0)?,
            NS.checked_scale(160.0)?,
        )?;
        builder.drive_coupling_with_tone(&mut pump, pulse, tone)?;
        let pulse = builder.square(NS.checked_scale(200.0)?, 0.1)?;
        builder.drive(&mut buffer_drive, pulse)
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?)
}
// [/docs:cat_line]

fn output(
    input: &str,
    carriers: &[i64],
) -> Result<(Target, CouplingOutput), Box<dyn std::error::Error>> {
    let target = Target::from_json(input)?;
    let facts: Value = serde_json::from_str(input)?;
    let line = facts["coupling_lines"]
        .as_array()
        .ok_or("target coupling lines")?
        .iter()
        .find(|line| line["qudits"] == serde_json::json!(carriers))
        .ok_or("declared coupling output")?;
    Ok((target, serde_json::from_value(line.clone())?))
}

fn show_lines(
    program: &Scheduled,
    coupling_carriers: &[i64],
) -> Result<(), Box<dyn std::error::Error>> {
    let Detail { lines, .. } = program.detail()?;
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].role, "coupling");
    assert_eq!(lines[1].role, "drive");
    println!("0 coupling {coupling_carriers:?}");
    println!("1 drive [{}]", lines[1].qudit.ok_or("drive carrier")?);
    Ok(())
}

fn voltage_envelope(
    program: &Scheduled,
    output: &CouplingOutput,
) -> Result<(i64, f64, f64), Box<dyn std::error::Error>> {
    let detail = program.detail()?;
    let pulse = detail
        .pulses
        .iter()
        .find(|pulse| {
            pulse
                .line
                .is_some_and(|line| detail.lines[line].role == "coupling")
        })
        .ok_or("scheduled coupling pulse")?;
    let waveform = detail
        .waveform(pulse.waveform.ok_or("coupling waveform index")?)
        .ok_or("coupling waveform")?;
    let [numerator, denominator] = output.sample_rate;
    let rate_ghz = detail.clock_ghz * numerator as f64 / denominator as f64;
    let samples = sample_waveform(
        waveform,
        pulse.duration_cycles.ok_or("coupling duration")?,
        numerator,
        denominator,
    )?;
    let mut peak = 0.0_f64;
    let mut slew = 0.0_f64;
    let mut previous = (0.0, 0.0);
    for (real, imaginary) in samples.re.into_iter().zip(samples.im).chain([(0.0, 0.0)]) {
        let volts = (
            real / output.limits.amplitude_per_volt,
            imaginary / output.limits.amplitude_per_volt,
        );
        peak = peak.max(volts.0.hypot(volts.1));
        slew = slew.max((volts.0 - previous.0).hypot(volts.1 - previous.1) * rate_ghz);
        previous = volts;
    }
    Ok((pulse.start_cycles.ok_or("coupling start")?, peak, slew))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("transmon_line");
    let transmons = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let ramsey = detuned_ramsey(&transmons, CouplingPlacement::default())?;
    let program = ramsey.lower(&[Argument::Float(0.05)])?;
    show_lines(&program, &[14])?;

    docs_snippets::region("cat_line");
    let cats = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    let pump = hold(&cats, CouplingPlacement::default())?;
    let program = pump.lower(&[Argument::Float(0.05)])?;
    show_lines(&program, &[0, 1])?;

    // [docs:output]
    docs_snippets::region("output"); // docs:hide
    let (transmons, flux) = output(
        include_str!("../targets/coupling_lines_transmons_wired.json"),
        &[14],
    )?;
    let (cats, pump) = output(
        include_str!("../targets/coupling_lines_cat-qubits_wired.json"),
        &[0, 1],
    )?;
    let ramsey = detuned_ramsey(&transmons, flux.placement())?;
    let hold = hold(&cats, pump.placement())?;
    let safe_flux = ramsey.lower(&[Argument::Float(0.05)])?;
    let safe_pump = hold.lower(&[Argument::Float(0.05)])?;
    for (program, output) in [(&safe_flux, &flux), (&safe_pump, &pump)] {
        let (_, peak, slew) = voltage_envelope(program, output)?;
        assert!(peak <= output.limits.max_volts && slew <= output.limits.max_volts_per_ns);
    }
    println!(
        "coupling {} {} {}",
        flux.controller, flux.limits.amplitude_per_volt, flux.limits.max_volts
    );
    // [/docs:output]

    // [docs:transmon_limits]
    docs_snippets::region("transmon_limits"); // docs:hide
    let over = ramsey.lower(&[Argument::Float(0.1)])?;
    let (start, peak, slew) = voltage_envelope(&over, &flux)?;
    assert_eq!(start, 80);
    assert!(peak > flux.limits.max_volts && slew > flux.limits.max_volts_per_ns);
    println!(
        "cycle {start}: {peak:.1} V exceeds {} V",
        flux.limits.max_volts
    );
    println!(
        "cycle {start}: {slew:.7} V/ns exceeds {} V/ns",
        flux.limits.max_volts_per_ns
    );
    // [/docs:transmon_limits]

    // [docs:cat_limits]
    docs_snippets::region("cat_limits"); // docs:hide
    let over = hold.lower(&[Argument::Float(0.1)])?;
    let (start, peak, slew) = voltage_envelope(&over, &pump)?;
    assert_eq!(start, 0);
    assert!(peak > pump.limits.max_volts && slew <= pump.limits.max_volts_per_ns);
    println!(
        "cycle {start}: {peak:.1} V exceeds {} V",
        pump.limits.max_volts
    );
    // [/docs:cat_limits]

    // [docs:export_refusal]
    docs_snippets::region("export_refusal"); // docs:hide
    for (name, target, program) in [
        ("transmon_surface17", &transmons, &safe_flux),
        ("cat_chain:2", &cats, &safe_pump),
    ] {
        let Err(error) = program.export_v2(&ExportOptions::new(name, target)) else {
            panic!("controller export accepted the coupling line for {name}");
        };
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(
            error
                .to_string()
                .contains("this program holds a coupling line")
        );
    }
    println!("this program holds a coupling line, which is not exported");
    // [/docs:export_refusal]
    Ok(())
}
