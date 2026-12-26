// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare a square and Gaussian envelope against an optical drive slew limit.

use std::f64::consts::TAU;

use cudaq_pulse::{
    CompileError, CompileOptions, Error, Kernel, Target, compile,
    export::{ControllerProgram, ExportOptions},
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::Value;

fn sampled_slew(target: &Target, gaussian: bool) -> ExampleResult<(i64, f64)> {
    let kernel = Kernel::new("optical_drive", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let wave = if gaussian {
            let sigma = 40.0;
            let amplitude = 0.1 * 200.0 / (sigma * TAU.sqrt());
            builder.gaussian(320, amplitude, sigma)?
        } else {
            builder.square(200, 0.1)?
        };
        builder.drive(&mut line, wave)
    })?;
    let checked = compile(&kernel, &CompileOptions::default());
    let compiled = if gaussian {
        checked?
    } else {
        let Err(CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        }) = checked
        else {
            return Err("the square should exceed the drive-line slew limit".into());
        };
        assert_eq!(violations.len(), 2);
        assert!(
            violations
                .iter()
                .all(|text| text.contains("DriveLine.max_slew_per_ns"))
        );
        // Inspect the rejected waveform's samples for the comparison below.
        compile(
            &kernel,
            &CompileOptions {
                check_program_limits: false,
                ..Default::default()
            },
        )?
    };
    let scheduled = compiled.lower(&[])?;
    let mut options = ExportOptions::new("one-atom", target);
    options.sample_rate_ghz = Some(1.0);
    let program = ControllerProgram::from_bytes(&scheduled.export_v2(&options)?)?;
    let sample_rate = program.sample_rate_ghz;
    let samples = program.samples.expect("export requested envelope samples");
    assert_eq!(samples.len(), 1);
    let samples = samples[0].as_ref().expect("known waveform");
    assert_eq!(samples.re.len(), samples.im.len());

    // Include the changes from and back to the idle envelope.
    let mut previous = (0.0, 0.0);
    let mut largest: f64 = 0.0;
    for (re, im) in samples
        .re
        .iter()
        .copied()
        .zip(samples.im.iter().copied())
        .chain([(0.0, 0.0)])
    {
        largest = largest.max((re - previous.0).hypot(im - previous.1) * sample_rate);
        previous = (re, im);
    }
    Ok((scheduled.duration_cycles()?, largest))
}

fn main() -> ExampleResult {
    let fixture: Value =
        serde_json::from_str(include_str!("../targets/neutral_atom_drive_line_slew.json"))?;
    let target = Target::from_json(fixture["target"].to_string())?;
    let limit = fixture["max_slew_per_ns"]
        .as_f64()
        .expect("line slew limit");
    let (square_duration, square) = sampled_slew(&target, false)?;
    assert_eq!(square_duration, 200);
    assert!((square - 0.1).abs() < 1e-12 && square > limit);
    println!("square slew {square:.3} per ns exceeds {limit:.3} per ns");
    let (gaussian_duration, gaussian) = sampled_slew(&target, true)?;
    assert_eq!(gaussian_duration, 320);
    // The Python /2 writer sampled the same envelope at 1 GHz.
    assert!((gaussian - 0.003_024_007_921_135_399_3).abs() < 1e-12 && gaussian < limit);
    println!("Gaussian slew {gaussian:.3} per ns is within {limit:.3} per ns");
    Ok(())
}
