// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Call an exported flux CZ calibration and bind its pulse and frame parameters.

use cudaq_pulse::{Argument, CompileOptions, CompiledKernel, Kernel, Schedule, Target, compile};
use cudaq_pulse_examples::ExampleResult;

mod flux_cz;
use flux_cz::{AUTHORED_LINES, AUX, DATA, SHIPPED_LINES, call_cz, rows};

fn build(
    target: &Target,
    coupling_lines: &[&[usize]],
    plateau: i64,
) -> ExampleResult<CompiledKernel> {
    let kernel = Kernel::new("cz_then_x90", target, |builder| {
        let auxiliary = builder.qudit(AUX as i64)?;
        let data = builder.qudit(DATA as i64)?;
        call_cz(builder, auxiliary, data, coupling_lines, plateau, 32)?;
        let mut data_drive = builder.drive_line(&data)?;
        let quarter_turn = builder.gaussian(40, 0.15, 10)?;
        builder.drive(&mut data_drive, quarter_turn)
    })?;
    Ok(compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..CompileOptions::default()
        },
    )?)
}

fn main() -> ExampleResult {
    let authored = Target::from_json(include_str!("../targets/flux_cz_authored.json"))?;
    let shipped = Target::from_json(include_str!("../targets/flux_cz_shipped.json"))?;
    let compiled = build(&authored, AUTHORED_LINES, 51)?;
    let values = [-0.3015, -0.2985, 0.2003, 0.0, 0.0].map(Argument::Float);
    let program = compiled.lower(&values)?;
    let original = rows(&program)?;
    for (kind, qudit, start, duration) in &original {
        println!("{kind} {qudit} {start} {duration}");
    }
    let names: Vec<_> = compiled
        .parameters()
        .iter()
        .map(|param| &param.name)
        .collect();
    println!("values: {names:?}");

    let reference = build(&shipped, SHIPPED_LINES, 51)?.lower(&values)?;
    assert_eq!(original, rows(&reference)?);
    println!("same schedule as the shipped CZ");

    let rebound = [-0.3015, -0.3, 0.2003, 0.0, 0.1].map(Argument::Float);
    let new_values = compiled.lower(&rebound)?;
    assert_eq!(rows(&new_values)?, original);
    println!("rebound transition to -0.3 and data phase to 0.1");

    let longer = build(&authored, AUTHORED_LINES, 53)?.lower(&values)?;
    let old_end = original
        .iter()
        .map(|&(_, _, start, duration)| start + duration)
        .max();
    let new_end = rows(&longer)?
        .iter()
        .map(|&(_, _, start, duration)| start + duration)
        .max();
    assert_eq!((old_end, new_end), (Some(225), Some(229)));
    println!("gate and quarter turn: 112.5 ns, then 114.5 ns");
    Ok(())
}
