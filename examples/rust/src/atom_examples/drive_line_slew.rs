// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Build equal-area envelopes for the optical drive slew example.

use std::f64::consts::TAU;

use crate::ExampleResult;
use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, Error, Kernel, Target, compile, kernel,
};

// [docs:slew]
const SIGMA_NS: f64 = 40.0;

fn gaussian_amplitude() -> f64 {
    0.1 * 200.0 / (SIGMA_NS * TAU.sqrt())
}

pub fn optical_drive(target: &Target, gaussian: bool) -> ExampleResult<Kernel<'_>> {
    #[kernel]
    fn optical_drive(shaped: bool) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let wave = if shaped {
            gaussian(320, gaussian_amplitude(), SIGMA_NS)?
        } else {
            square(200, 0.1)?
        };
        drive(&mut line, wave)
    }
    Ok(optical_drive(target, gaussian)?)
}

pub fn reject_square(square: &Kernel<'_>) -> ExampleResult<Vec<String>> {
    let Err(CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    }) = compile(square, &CompileOptions::default())
    else {
        return Err("the square should exceed the drive-line slew limit".into());
    };
    assert_eq!(violations.len(), 2);
    assert!(
        violations
            .iter()
            .all(|text| text.contains("DriveLine.max_slew_per_ns"))
    );
    Ok(violations)
}

pub fn print_comparison(target: &Target) -> ExampleResult {
    let square = optical_drive(target, false)?;
    let violations = reject_square(&square)?;
    println!("{}", violations[0]);

    let gaussian = optical_drive(target, true)?;
    let kept = compile(&gaussian, &CompileOptions::default())?.lower(&[])?;
    println!(
        "the Gaussian, amplitude {:.3}: compiled, {} ns",
        gaussian_amplitude(),
        kept.duration()?.as_nanoseconds()
    );
    Ok(())
}
// [/docs:slew]
