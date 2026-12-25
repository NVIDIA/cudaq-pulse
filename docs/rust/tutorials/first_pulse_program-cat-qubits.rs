// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildInputs, EventKind, IrLevel, KernelBuilder, Module, PackedParameter, Param,
    ScheduleOptions, Target, units::NS,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_1.json"))?;
    println!("storage mode C0: qudit 0");
    println!(
        "drive frequency: {:.1} GHz",
        target.qudit_frequencies_hz()[0] / 1e9
    );
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]

    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let mut kernel = KernelBuilder::for_target(&target);
    let storage = kernel.qudit(0)?;
    let mut drive_line = kernel.drive_line(&storage)?;
    let mut readout_line = kernel.readout_line(&storage)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let pulse = kernel.square(NS.checked_scale(40.0)?, &amplitude)?;
    kernel.drive(&mut drive_line, pulse)?;
    // Start the readout after the drive pulse ends.
    kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
    let envelope = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
    kernel.readout(&mut readout_line, envelope)?;
    // [/docs:kernel]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let parameters: Vec<_> = kernel
        .parameters()
        .map(|parameter| PackedParameter {
            name: &parameter.name,
            ty: parameter.dtype.name(),
        })
        .collect();
    let mut inputs = BuildInputs::for_target(&target, kernel.qudit_count());
    inputs.name = Some("displace");
    inputs.parameters = &parameters;
    let module = Module::from_packed(kernel.words()?, &inputs)?;
    let scheduled = module.bind_values(&[0.7957747154594768])?;
    scheduled.schedule(&ScheduleOptions::for_target(&target))?;

    println!("clock: {:.1} GHz", target.clock_ghz());
    println!("{:8} {:>6} {:>6}", "kind", "start", "length");
    let events = scheduled.events(10_000)?;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:8} {start:>6} {length:>6}");
        }
    }
    // [/docs:schedule]

    // [docs:mlir]
    docs_snippets::region("mlir"); // docs:hide
    print!("{}", scheduled.print(IrLevel::Pulse)?);
    // [/docs:mlir]
    Ok(())
}
