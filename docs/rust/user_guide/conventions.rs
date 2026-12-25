// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildInputs, Error, EventKind, KernelBuilder, Module, NS, ScheduleOptions, Target,
};

fn schedule(kernel: &KernelBuilder<'_>) -> Result<Module, Box<dyn std::error::Error>> {
    let inputs = BuildInputs::new(kernel.clock_ghz(), kernel.qudit_count(), &[5.0e9]);
    let module = Module::from_packed(kernel.words()?, &inputs)?;
    module.schedule(&ScheduleOptions::default())?;
    Ok(module)
}

fn drive_windows(module: &Module) -> Result<Vec<(i64, i64)>, Error> {
    let events = module.events(10_000)?;
    Ok(events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) if kind == "drive" => Some((start, *duration)),
            _ => None,
        })
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:units]
    docs_snippets::region("units"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;

    let cycles = kernel.square(20, 0.1)?;
    kernel.drive(&mut line, cycles)?;
    let nanoseconds = kernel.square(NS.checked_scale(20.0)?, 0.1)?;
    kernel.drive(&mut line, nanoseconds)?;

    let module = schedule(&kernel)?;
    println!("{:.1}", kernel.clock_ghz());
    for (_, duration) in drive_windows(&module)? {
        println!("{duration}");
    }
    // [/docs:units]

    // [docs:target_clocks]
    docs_snippets::region("target_clocks"); // docs:hide
    let transmon = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let cat = Target::from_json(include_str!("../targets/cat_chain_1.json"))?;
    println!("{:.1}", transmon.clock_ghz());
    println!("{:.1}", cat.clock_ghz());
    // [/docs:target_clocks]

    // [docs:cycle_offsets]
    docs_snippets::region("cycle_offsets"); // docs:hide
    let mut kernel = KernelBuilder::new(2.0)?;
    let qudit = kernel.qudit(0)?;
    let mut line = kernel.drive_line(&qudit)?;
    let waveform = kernel.square(NS.checked_scale(10.0)?, 0.1)?;
    kernel.drive(&mut line, waveform)?;
    kernel.wait(&mut line, NS.checked_scale(5.0)?)?;
    kernel.drive(&mut line, waveform)?;

    let module = schedule(&kernel)?;
    for (start, duration) in drive_windows(&module)? {
        println!("{start} {duration} {}", start + duration);
    }
    // [/docs:cycle_offsets]
    Ok(())
}
