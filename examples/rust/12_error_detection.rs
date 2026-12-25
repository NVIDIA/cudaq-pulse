// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Record invalid pulses and check the compiler's timing and controller diagnostics.

use cudaq_pulse::{
    BuildError, BuildResult, CompileError, CompileOptions, Error, Kernel, KernelBuilder, NS,
    Target, compile,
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

fn one_line(kernel: &mut KernelBuilder<'_>) -> BuildResult<cudaq_pulse::DriveLine> {
    let qudit = kernel.qudit(0)?;
    kernel.drive_line(&qudit)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    rejection(
        "zero_length",
        Kernel::new("zero_length", &target, |kernel| {
            let mut line = one_line(kernel)?;
            let wave = kernel.gaussian(NS.checked_scale(0.0)?, 0.1, NS.checked_scale(5.0)?)?;
            kernel.drive(&mut line, wave)
        }),
        invalid_duration,
    );
    rejection(
        "negative_width",
        Kernel::new("negative_width", &target, |kernel| {
            let mut line = one_line(kernel)?;
            let wave = kernel.square(-8, 0.1)?;
            kernel.drive(&mut line, wave)
        }),
        invalid_duration,
    );
    rejection(
        "negative_wait",
        Kernel::new("negative_wait", &target, |kernel| {
            let mut line = one_line(kernel)?;
            kernel.wait(&mut line, -4)
        }),
        invalid_duration,
    );
    rejection(
        "not_finite",
        Kernel::new("not_finite", &target, |kernel| {
            let mut line = one_line(kernel)?;
            let wave = kernel.square(16, f64::NAN)?;
            kernel.drive(&mut line, wave)
        }),
        |error| matches!(error, BuildError::InvalidInput(message) if message.contains("finite")),
    );

    let short_period = Kernel::new("short_period", &target, |kernel| {
        let mut line = one_line(kernel)?;
        kernel.repeat(0, 3, 1, |kernel| {
            kernel.round_period(16)?;
            let wave = kernel.square(40, 0.1)?;
            kernel.drive(&mut line, wave)
        })
    })?;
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
    let too_long = Kernel::new("too_long", &limited, |kernel| {
        let mut line = one_line(kernel)?;
        let wave = kernel.square(4_000, 0.1)?;
        kernel.drive(&mut line, wave)
    })?;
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
