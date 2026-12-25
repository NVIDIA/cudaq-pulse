// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildInputs, EventKind, KernelBuilder, Module, PackedParameter, ScheduleOptions, Target,
};

pub fn compile(
    target: &Target,
    kernel: &KernelBuilder<'_>,
    policy: &str,
    values: &[f64],
) -> Result<Module, Box<dyn std::error::Error>> {
    let parameters: Vec<_> = kernel
        .parameters()
        .map(|parameter| PackedParameter {
            name: &parameter.name,
            ty: parameter.dtype.name(),
        })
        .collect();
    let mut inputs = BuildInputs::for_target(target, kernel.qudit_count());
    inputs.parameters = &parameters;
    let module = Module::from_packed(kernel.words()?, &inputs)?;
    let module = if values.is_empty() {
        module
    } else {
        module.bind_values(values)?
    };
    module.schedule(&ScheduleOptions {
        policy,
        ..ScheduleOptions::for_target(target)
    })?;
    Ok(module)
}

pub fn print_drive_schedule(module: &Module) -> Result<(), cudaq_pulse::Error> {
    println!("{:6} {:>5} {:>6}", "kind", "qudit", "start");
    let events = module.events(10_000)?;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:6} {qudit:>5} {start:>6}");
        }
    }
    Ok(())
}

pub fn drive_starts(module: &Module, carrier: i64) -> Result<Vec<i64>, cudaq_pulse::Error> {
    let events = module.events(10_000)?;
    Ok(events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    ..
                },
                Some(start),
            ) if kind == "drive" && *qudit == carrier => Some(start),
            _ => None,
        })
        .collect())
}
