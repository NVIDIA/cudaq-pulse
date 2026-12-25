// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, Kernel, KernelBuilder, Measurement, NS, ReadoutLine,
    Target, Waveform, compile,
};

#[path = "support/measure_and_react.rs"]
mod support;
use support::print_schedule;

// [docs:measurement]
fn parity_readout(
    kernel: &mut KernelBuilder<'_>,
    storage_drive: &mut DriveLine,
    ancilla_drive: &mut DriveLine,
    ancilla_readout: &mut ReadoutLine,
    measurement: Waveform,
) -> BuildResult<Measurement> {
    let push = kernel.square(NS.checked_scale(40.0)?, 0.6)?;
    let quarter_turn = kernel.square(NS.checked_scale(20.0)?, 0.625)?;
    kernel.drive(storage_drive, push)?;
    kernel.sync(&mut [(&mut *storage_drive).into(), (&mut *ancilla_drive).into()])?;
    kernel.drive(ancilla_drive, quarter_turn)?;
    kernel.wait(&mut *ancilla_drive, NS.checked_scale(480.0)?)?;
    kernel.drive(ancilla_drive, quarter_turn)?;
    kernel.sync(&mut [(&mut *ancilla_drive).into(), (&mut *ancilla_readout).into()])?;
    kernel.readout(ancilla_readout, measurement)
}

fn measure_parity(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("measure_parity", target, |kernel| {
        let storage = kernel.qudit(0)?;
        let ancilla = kernel.qudit(4)?;
        let mut storage_drive = kernel.drive_line(&storage)?;
        let mut ancilla_drive = kernel.drive_line(&ancilla)?;
        let mut ancilla_readout = kernel.readout_line(&ancilla)?;
        let measurement = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
        parity_readout(
            kernel,
            &mut storage_drive,
            &mut ancilla_drive,
            &mut ancilla_readout,
            measurement,
        )?;
        Ok(())
    })
}
// [/docs:measurement]

// [docs:reset]
fn parity_and_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("parity_and_reset", target, |kernel| {
        let storage = kernel.qudit(0)?;
        let ancilla = kernel.qudit(4)?;
        let mut storage_drive = kernel.drive_line(&storage)?;
        let mut ancilla_drive = kernel.drive_line(&ancilla)?;
        let mut ancilla_readout = kernel.readout_line(&ancilla)?;
        let measurement = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
        let flip = kernel.square(NS.checked_scale(40.0)?, 0.625)?;
        let outcome = parity_readout(
            kernel,
            &mut storage_drive,
            &mut ancilla_drive,
            &mut ancilla_readout,
            measurement,
        )?;

        kernel.sync(&mut [(&mut ancilla_drive).into(), (&mut ancilla_readout).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive(&mut ancilla_drive, flip)?;
            }
            Ok(())
        })?;

        kernel.sync(&mut [(&mut ancilla_drive).into(), (&mut ancilla_readout).into()])?;
        kernel.readout(&mut ancilla_readout, measurement)?;
        Ok(())
    })
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    println!("storage C0: qudit 0");
    println!("ancilla A01: qudit 4");
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]
    docs_snippets::region("measurement"); // docs:hide
    let measure = measure_parity(&target)?;
    let _ = compile(&measure, &CompileOptions::default())?.lower(&[])?;

    docs_snippets::region("reset"); // docs:hide
    let reset = parity_and_reset(&target)?;

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&reset, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[])?;
    print_schedule(&scheduled, true)?;
    // [/docs:schedule]

    // [docs:feedback]
    docs_snippets::region("feedback"); // docs:hide
    let controlled = Target::from_json(include_str!("../targets/cat_chain_2_feedback.json"))?;
    let reset = parity_and_reset(&controlled)?;
    let compiled = compile(&reset, &CompileOptions::default())?;
    let delayed = compiled.lower(&[])?;
    let latency = controlled.schedule_settings().readout_latency_cycles;
    println!("feedback latency: {latency} cycles");
    print_schedule(&delayed, true)?;
    // [/docs:feedback]
    Ok(())
}
