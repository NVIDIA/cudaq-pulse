// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{Gate, KernelBuilder, Target, US};

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let data = [0, 1, 2];
    let mut flip_all = KernelBuilder::for_target(&target);
    for carrier in data {
        let qudit = flip_all.qudit(carrier)?;
        let mut line = flip_all.drive_line(&qudit)?;
        let flip = line.calibration(&flip_all, Gate::X, [0, 1])?;
        flip_all.drive_calibrated(&mut line, flip)?;
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile(&target, &flip_all, "alap", &[])?;
    print_drive_schedule(&program)?;
    // [/docs:schedule]

    // [docs:sync]
    docs_snippets::region("sync"); // docs:hide
    let mut uneven = KernelBuilder::for_target(&target);
    let first = uneven.qudit(0)?;
    let second = uneven.qudit(1)?;
    let mut first_drive = uneven.drive_line(&first)?;
    let mut second_drive = uneven.drive_line(&second)?;
    let mut first_readout = uneven.readout_line(&first)?;
    let mut second_readout = uneven.readout_line(&second)?;

    let first_flip = first_drive.calibration(&uneven, Gate::X, [0, 1])?;
    let second_flip = second_drive.calibration(&uneven, Gate::X, [0, 1])?;
    let first_measure = first_readout.calibration(&uneven, [0, 1])?;
    let second_measure = second_readout.calibration(&uneven, [0, 1])?;

    for _ in 0..3 {
        uneven.drive_calibrated(&mut first_drive, first_flip)?;
    }
    uneven.drive_calibrated(&mut second_drive, second_flip)?;

    // Both readouts start after the last pulse.
    uneven.sync(&mut [
        (&mut first_drive).into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut second_readout).into(),
    ])?;
    uneven.readout_calibrated(&mut first_readout, first_measure)?;
    uneven.readout_calibrated(&mut second_readout, second_measure)?;
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    for policy in ["alap", "asap"] {
        let program = compile(&target, &uneven, policy, &[])?;
        let starts = drive_starts(&program, 1)?;
        println!("{policy}: second qubit's pulse at cycle {starts:?}");
    }
    // [/docs:policies]

    // [docs:ramsey]
    docs_snippets::region("ramsey"); // docs:hide
    for excite in [false, true] {
        let mut kernel = KernelBuilder::for_target(&target);
        let qubit = kernel.qudit(0)?;
        let neighbour = kernel.qudit(10)?;
        let mut drive = kernel.drive_line(&qubit)?;
        let mut other_drive = kernel.drive_line(&neighbour)?;
        let mut readout = kernel.readout_line(&qubit)?;
        let half_flip = drive.calibration(&kernel, Gate::X90, [0, 1])?;
        let neighbour_flip = other_drive.calibration(&kernel, Gate::X, [0, 1])?;
        let measure = readout.calibration(&kernel, [0, 1])?;

        if excite {
            kernel.drive_calibrated(&mut other_drive, neighbour_flip)?;
        }
        kernel.sync(&mut [(&mut drive).into(), (&mut other_drive).into()])?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.wait(&mut drive, US.checked_scale(10.0)?)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout_calibrated(&mut readout, measure)?;
        let _ = compile(&target, &kernel, "alap", &[])?;
    }
    // [/docs:ramsey]
    Ok(())
}
