// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Record invalid pulses and check the compiler's timing and controller diagnostics.

use cudaq_pulse::{
    BuildError, BuildResult, CompileError, CompileOptions, DriveLine, Error, LoopMode, NS, Target,
    compile, kernel,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

fn rejection<T, E: std::fmt::Display>(
    label: &str,
    result: Result<T, E>,
    expected: impl FnOnce(&E) -> bool,
) {
    let Err(error) = result else {
        panic!("{label} unexpectedly compiled");
    };
    assert!(expected(&error), "{label}: unexpected diagnostic {error}");
    println!("=== {label} ===\n{error}\n");
}

fn invalid_duration(error: &BuildError) -> bool {
    matches!(error, BuildError::InvalidDuration(_))
}

#[kernel(helper)]
fn one_line() -> BuildResult<DriveLine> {
    let qudit = qudit(0)?;
    drive_line(&qudit)
}

#[kernel]
fn zero_length() {
    let mut line = inline(one_line())?;
    let wave = gaussian(NS.checked_scale(0.0)?, 0.1, NS.checked_scale(5.0)?)?;
    drive(&mut line, wave)?;
}

#[kernel]
fn negative_width() {
    let mut line = inline(one_line())?;
    let wave = square(-8, 0.1)?;
    drive(&mut line, wave)?;
}

#[kernel]
fn negative_wait() {
    let mut line = inline(one_line())?;
    wait(&mut line, -4)?;
}

#[kernel]
fn not_finite() {
    let mut line = inline(one_line())?;
    let wave = square(16, f64::NAN)?;
    drive(&mut line, wave)?;
}

#[kernel]
fn short_period() {
    let mut line = inline(one_line())?;
    repeat(0..3, LoopMode::Recorded, {
        round_period(16)?;
        let wave = square(40, 0.1)?;
        drive(&mut line, wave)?;
    })?;
}

#[kernel]
fn too_long() {
    let mut line = inline(one_line())?;
    let wave = square(4_000, 0.1)?;
    drive(&mut line, wave)?;
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    rejection("zero_length", zero_length(&target), invalid_duration);
    rejection("negative_width", negative_width(&target), invalid_duration);
    rejection("negative_wait", negative_wait(&target), invalid_duration);
    rejection(
        "not_finite",
        not_finite(&target),
        |error| matches!(error, BuildError::InvalidInput(message) if message.contains("finite")),
    );

    let short_period = short_period(&target)?;
    rejection(
        "short_period",
        compile(&short_period, &CompileOptions::default()),
        |error| {
            matches!(error, CompileError::Native { error: Error::Native(error), .. }
            if error.message.as_deref().is_some_and(|text| text.contains("period of 16 cycles") && text.contains("needs 40")))
        },
    );

    let limited = Target::from_json(include_str!(
        "targets/transmon_surface17_program_limit.json"
    ))?;
    let too_long = too_long(&limited)?;
    rejection(
        "too_long, on a controller of 1000 ns programs",
        compile(&too_long, &CompileOptions::default()),
        |error| {
            matches!(error, CompileError::Native { error: Error::Native(error), .. }
            if error.message.as_deref().is_some_and(|text| text.contains("4000 cycles") && text.contains("1000 ns")))
        },
    );
    Ok(())
}
