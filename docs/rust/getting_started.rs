// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:hello_world]
use cudaq_pulse::{
    BuildInputs, EventKind, KernelBuilder, Module, PackedParameter, Param, ScheduleOptions, Target,
    units::NS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("hello_world"); // docs:hide
    let target = Target::from_json(include_str!("targets/transmon_surface17.json"))?;

    let mut kernel = KernelBuilder::for_target(&target);
    let qubit = kernel.qudit(0)?;
    let mut drive_line = kernel.drive_line(&qubit)?;
    let mut readout_line = kernel.readout_line(&qubit)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let pulse = kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
    kernel.drive(&mut drive_line, pulse)?;
    // Start the readout after the drive pulse ends.
    kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
    let envelope = kernel.square(NS.checked_scale(300.0)?, 0.05)?;
    kernel.readout(&mut readout_line, envelope)?;

    let parameters: Vec<_> = kernel
        .parameters()
        .map(|parameter| PackedParameter {
            name: &parameter.name,
            ty: parameter.dtype.name(),
        })
        .collect();
    let mut inputs = BuildInputs::for_target(&target, kernel.qudit_count());
    inputs.name = Some("rabi");
    inputs.parameters = &parameters;
    let module = Module::from_packed(kernel.words()?, &inputs)?;
    let scheduled = module.bind_values(&[0.16])?;
    scheduled.schedule(&ScheduleOptions::for_target(&target))?;

    let events = scheduled.events(10_000)?;
    let mut end_cycles = 0;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            end_cycles = end_cycles.max(start + length);
        }
    }
    println!("length: {} ns", end_cycles as f64 / target.clock_ghz());
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                line,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:8} line {line}  cycles {start} to {}", start + length);
        }
    }
    Ok(())
}
// [/docs:hello_world]
