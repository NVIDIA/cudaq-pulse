// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Envelope constructors, waveform algebra and a sampled derivative correction.

use std::f64::consts::PI;

use cudaq_pulse::{KernelBuilder, NS, Param, Target};
use cudaq_pulse_examples::{ExampleResult, report_drives, transmon_target};

fn showcase(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;

    let gaussian = kernel.gaussian(duration.clone(), 0.3, sigma.clone())?;
    let square = kernel.square(NS.checked_scale(50.0)?, 0.5)?;
    let drag = kernel.drag(
        duration.clone(),
        0.25,
        sigma.clone(),
        NS.checked_scale(0.25)?,
    )?;
    let cosine = kernel.cosine(NS.checked_scale(30.0)?, 0.4)?;
    let ramp = kernel.tanh_ramp(NS.checked_scale(40.0)?, 0.35, NS.checked_scale(2.5)?)?;
    let flat_top = kernel.gaussian_square(
        NS.checked_scale(100.0)?,
        0.1,
        sigma,
        NS.checked_scale(80.0)?,
    )?;
    let sine = kernel.custom(duration, |cycle| 0.3 * (PI * cycle / 40.0).sin())?;
    let sampled = kernel.custom_samples(&[0.1, 0.3, 0.5, 0.3, 0.1])?;
    for waveform in [
        gaussian, square, drag, cosine, ramp, flat_top, sine, sampled,
    ] {
        kernel.drive(&mut line, waveform)?;
    }
    report_drives(
        target,
        &kernel,
        "waveform_showcase",
        &[],
        &[
            (0, 0, 40),
            (0, 40, 100),
            (0, 140, 40),
            (0, 180, 60),
            (0, 240, 80),
            (0, 320, 200),
            (0, 520, 40),
            (0, 560, 5),
        ],
    )
}

fn algebra(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let duration = NS.checked_scale(20.0)?;
    let gaussian = kernel.gaussian(duration.clone(), 0.3, NS.checked_scale(5.0)?)?;
    let square = kernel.square(duration, 0.1)?;
    let sum = kernel.wf_add(gaussian, square)?;
    let difference = kernel.wf_sub(gaussian, square)?;
    let product = kernel.wf_mul(gaussian, square)?;
    let boosted = kernel.wf_scale(gaussian, 2.0)?;
    let flipped = kernel.wf_neg(gaussian)?;
    for waveform in [sum, difference, product, boosted, flipped] {
        kernel.drive(&mut line, waveform)?;
    }
    report_drives(
        target,
        &kernel,
        "waveform_algebra",
        &[],
        &[
            (0, 0, 40),
            (0, 40, 40),
            (0, 80, 40),
            (0, 120, 40),
            (0, 160, 40),
        ],
    )
}

fn derivative(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let amplitude = 0.3;
    let beta = Param::<f64>::new(0, "beta");

    // Sample a derivative of the 40-cycle Gaussian with a 10-cycle sigma.
    let samples = (0..40)
        .map(|cycle| {
            let offset = f64::from(cycle) - 19.5;
            -amplitude * offset / 100.0 * (-offset.powi(2) / 200.0).exp()
        })
        .collect::<Vec<_>>();
    let base = kernel.gaussian(NS.checked_scale(20.0)?, amplitude, NS.checked_scale(5.0)?)?;
    let sampled = kernel.custom_samples(&samples)?;
    let correction = kernel.wf_scale(sampled, &beta)?;
    let combined = kernel.wf_add(base, correction)?;
    kernel.drive(&mut line, combined)?;
    report_drives(target, &kernel, "derivative_pulse", &[0.5], &[(0, 0, 40)])
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    showcase(&target)?;
    algebra(&target)?;
    derivative(&target)?;
    Ok(())
}
