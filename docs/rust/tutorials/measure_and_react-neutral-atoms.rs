// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, CompileOptions, Kernel, NS, Target, US, compile};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
fn measure_superposition(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("measure_superposition", target, |kernel| {
        let atom = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&atom)?;
        let mut readout_line = kernel.readout_line(&atom)?;
        let half_flip = kernel.square(NS.checked_scale(125.0)?, 1.0)?;
        let image = kernel.square(US.checked_scale(10.0)?, 0.1)?;

        kernel.drive(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout(&mut readout_line, image)?;
        Ok(())
    })
}
// [/docs:measurement]

// [docs:reset]
fn active_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |kernel| {
        let atom = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&atom)?;
        let mut readout_line = kernel.readout_line(&atom)?;
        let half_flip = kernel.square(NS.checked_scale(125.0)?, 1.0)?;
        let flip = kernel.square(NS.checked_scale(250.0)?, 1.0)?;
        let image = kernel.square(US.checked_scale(10.0)?, 0.1)?;

        kernel.drive(&mut drive_line, half_flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let outcome = kernel.readout(&mut readout_line, image)?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.if_(outcome, |kernel, in_rydberg_level| {
            if in_rydberg_level {
                kernel.drive(&mut drive_line, flip)?;
            }
            Ok(())
        })?;

        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.readout(&mut readout_line, image)?;
        Ok(())
    })
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("../targets/one_atom.json"))?;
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
    let controlled = Target::from_json(include_str!("../targets/one_atom_feedback.json"))?;
    let reset = active_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    print_schedule(&delayed, false)?;
    // [/docs:feedback]
    Ok(())
}
