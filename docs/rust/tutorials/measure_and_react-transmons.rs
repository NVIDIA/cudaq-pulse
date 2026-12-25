// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, CompileOptions, Gate, Kernel, Target, compile};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
fn measure_superposition(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("measure_superposition", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qudit)?;
        let mut readout_line = kernel.readout_line(&qudit)?;
        let half_flip = drive_line.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout_line.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout_calibrated(&mut readout_line, measurement)?;
        Ok(())
    })
}
// [/docs:measurement]

// [docs:reset]
fn active_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qudit)?;
        let mut readout_line = kernel.readout_line(&qudit)?;
        let flip = drive_line.calibration(kernel, Gate::X, [0, 1])?;
        let half_flip = drive_line.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout_line.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let outcome = kernel.readout_calibrated(&mut readout_line, measurement)?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive_calibrated(&mut drive_line, flip)?;
            }
            Ok(())
        })?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout_calibrated(&mut readout_line, measurement)?;
        Ok(())
    })
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    docs_snippets::region("measurement"); // docs:hide
    let measure = measure_superposition(&target)?;
    let _ = compile(&measure, &CompileOptions::default())?.lower(&[])?;

    docs_snippets::region("reset"); // docs:hide
    let reset = active_reset(&target)?;

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&reset, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[])?;
    print_schedule(&scheduled, false)?;
    // [/docs:schedule]

    // [docs:feedback]
    docs_snippets::region("feedback"); // docs:hide
    let controlled =
        Target::from_json(include_str!("../targets/transmon_surface17_feedback.json"))?;
    let reset = active_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    print_schedule(&delayed, false)?;
    // [/docs:feedback]
    Ok(())
}
