// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{KernelBuilder, NS, Param, Target};

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_3.json"))?;
    let storages = [0, 2, 4];
    println!("storage carrier IDs: {storages:?}");
    // [/docs:target]

    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let amplitude = Param::<f64>::new(0, "amplitude");
    let call_amplitude = 0.7957747154594768;
    let mut displace_all = KernelBuilder::for_target(&target);
    for carrier in storages {
        let qudit = displace_all.qudit(carrier)?;
        let mut line = displace_all.drive_line(&qudit)?;
        let push = displace_all.square(NS.checked_scale(20.0)?, &amplitude)?;
        displace_all.drive(&mut line, push)?;
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile(&target, &displace_all, "alap", &[call_amplitude])?;
    print_drive_schedule(&program.events(10_000)?);
    // [/docs:schedule]

    // [docs:sync]
    docs_snippets::region("sync"); // docs:hide
    let mut uneven = KernelBuilder::for_target(&target);
    let first = uneven.qudit(0)?;
    let second = uneven.qudit(2)?;
    let mut first_drive = uneven.drive_line(&first)?;
    let mut second_drive = uneven.drive_line(&second)?;
    let mut first_readout = uneven.readout_line(&first)?;
    let mut second_readout = uneven.readout_line(&second)?;

    let push = uneven.square(NS.checked_scale(20.0)?, &amplitude)?;
    let count = uneven.square(NS.checked_scale(200.0)?, 0.05)?;

    for _ in 0..3 {
        uneven.drive(&mut first_drive, push)?;
    }
    uneven.drive(&mut second_drive, push)?;

    // Both readouts start after the last pulse.
    uneven.sync(&mut [
        (&mut first_drive).into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut second_readout).into(),
    ])?;
    uneven.readout(&mut first_readout, count)?;
    uneven.readout(&mut second_readout, count)?;
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    for policy in ["alap", "asap"] {
        let program = compile(&target, &uneven, policy, &[call_amplitude])?;
        let starts = drive_starts(&program, 2)?;
        println!("{policy}: second mode's pulse at cycle {starts:?}");
    }
    // [/docs:policies]
    Ok(())
}
