// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers for running the standalone Rust examples.

pub mod atom_examples;
pub mod backend_examples;
pub mod control_systems_compared;
pub mod custom_pass;
pub mod electronics;
pub mod idle_patch;
pub mod repetition_decoding;
pub mod shot_rng;
pub mod storage_parity;
pub mod surface17;
pub mod toy_isa;
pub mod van_der_waals_blockade;

use cudaq_pulse::{
    BuildInputs, EventKind, EventTable, IrLevel, Kernel, Module, PackedParameter, ScheduleOptions,
    Target,
};

// Supply the C library path to this package's executable examples.
use cudaq_pulse_sys as _;

pub type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub fn transmon_target() -> ExampleResult<Target> {
    Ok(Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?)
}

pub fn schedule_kernel(
    target: &Target,
    kernel: &Kernel<'_>,
    name: &str,
    bindings: &[f64],
) -> ExampleResult<Module> {
    let parameters: Vec<_> = kernel
        .parameters()
        .iter()
        .map(|parameter| PackedParameter {
            name: &parameter.name,
            ty: parameter.dtype.name(),
        })
        .collect();
    let mut inputs = BuildInputs::for_target(target, kernel.qudit_count());
    inputs.name = Some(name);
    inputs.parameters = &parameters;
    let module = Module::from_packed(kernel.packed_words(), &inputs)?;
    let module = if bindings.is_empty() {
        module
    } else {
        module.bind_values(bindings)?
    };

    // Use the same scheduling policy as pulse.compile in the Python examples.
    let options = ScheduleOptions {
        policy: "alap",
        ..ScheduleOptions::for_target(target)
    };
    module.schedule(&options)?;
    Ok(module)
}

/// Return qudit, start and duration in program cycles for each drive.
pub fn drives(module: &Module) -> ExampleResult<Vec<(i64, i64, i64)>> {
    Ok(drive_windows(&module.events(10_000)?))
}

/// Return qudit, start and duration in program cycles from scheduled events.
pub fn drive_windows(events: &EventTable) -> Vec<(i64, i64, i64)> {
    events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) if kind == "drive" => Some((*qudit, start, *duration)),
            _ => None,
        })
        .collect()
}

pub fn report_kernel_drives(
    target: &Target,
    kernel: &Kernel<'_>,
    name: &str,
    bindings: &[f64],
    windows: &[(i64, i64, i64)],
) -> ExampleResult {
    let scheduled = schedule_kernel(target, kernel, name, bindings)?;
    assert_eq!(drives(&scheduled)?, windows);
    println!("=== {name} ===");
    print!("{}", scheduled.print(IrLevel::Pulse)?);
    Ok(())
}
