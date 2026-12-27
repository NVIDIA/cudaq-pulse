// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{CompileOptions, Schedule, compile, export::ExportOptions};
use cudaq_pulse_examples::{ExampleResult, toy_isa};

fn main() -> ExampleResult {
    let target = toy_isa::target()?;
    let compile_options = CompileOptions {
        schedule: Schedule::Rcp,
        ..Default::default()
    };
    let scheduled = compile(&toy_isa::ramsey_then_reset(&target)?, &compile_options)?.lower(&[])?;
    let bytes = scheduled.export_v1(&ExportOptions::new("toy-qpu", &target), None)?;
    let backend = toy_isa::ToyBackend;
    let artifact = backend.emit(&bytes)?;
    println!("{artifact}");
    println!("{}", backend.validate()?.summary());

    let idle = backend.run(&artifact)?;
    assert_eq!(idle.iter().filter(|step| step.plays()).count(), 3);
    let parts = [artifact];
    let taken = toy_isa::run(&parts, &BTreeMap::from([("m4", true)]))?;
    let starts = taken
        .iter()
        .filter(|step| step.plays())
        .map(|step| step.start_cycles)
        .collect::<Vec<_>>();
    assert_eq!(starts, [0, 140, 180, 460]);
    Ok(())
}
