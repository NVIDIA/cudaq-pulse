// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{KernelBuilder, NS, Target, US};

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/three_atoms.json"))?;
    let data = [0, 1, 2];
    let mut flip_all = KernelBuilder::for_target(&target);
    for carrier in data {
        let qudit = flip_all.qudit(carrier)?;
        let mut line = flip_all.drive_line(&qudit)?;
        let flip = flip_all.square(NS.checked_scale(250.0)?, 1.0)?;
        flip_all.drive(&mut line, flip)?;
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile(&target, &flip_all, "alap", &[])?;
    print_drive_schedule(&program.events(10_000)?);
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

    let flip = uneven.square(NS.checked_scale(250.0)?, 1.0)?;
    let image = uneven.square(US.checked_scale(10.0)?, 0.1)?;

    for _ in 0..3 {
        uneven.drive(&mut first_drive, flip)?;
    }
    uneven.drive(&mut second_drive, flip)?;

    // Both images start after the last pulse.
    uneven.sync(&mut [
        (&mut first_drive).into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut second_readout).into(),
    ])?;
    uneven.readout(&mut first_readout, image)?;
    uneven.readout(&mut second_readout, image)?;
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    for policy in ["alap", "asap"] {
        let program = compile(&target, &uneven, policy, &[])?;
        let starts = drive_starts(&program, 1)?;
        println!("{policy}: second atom's pulse at cycle {starts:?}");
    }
    // [/docs:policies]
    Ok(())
}
