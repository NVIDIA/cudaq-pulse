// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Call an exported flux CZ calibration and bind its pulse and frame parameters.

use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Definition, DefinitionLines, EventKind, Kernel,
    NumericType, Param, Schedule, Scheduled, Target, compile,
};
use cudaq_pulse_examples::ExampleResult;

fn build(
    target: &Target,
    coupling_lines: &[&[usize]],
    plateau: i64,
) -> ExampleResult<CompiledKernel> {
    let definition = Definition {
        name: "cz",
        value_types: &[
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
        ],
        qudit_lines: &[
            DefinitionLines {
                drive: true,
                readout: false,
            },
            DefinitionLines {
                drive: true,
                readout: false,
            },
        ],
        coupling_lines,
        measurements: 0,
        readouts: 0,
    };
    let kernel = Kernel::new("cz_then_x90", target, |builder| {
        let auxiliary = builder.qudit(10)?;
        let data = builder.qudit(3)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let transition = Param::<f64>::new(1, "transition");
        let park = Param::<f64>::new(2, "park");
        let phase_aux = Param::<f64>::new(3, "X2__D4.cz.phase_aux");
        let phase_data = Param::<f64>::new(4, "X2__D4.cz.phase_data");
        builder.call(
            &definition,
            &[auxiliary, data],
            &[
                amplitude.expr(),
                transition.expr(),
                park.expr(),
                phase_aux.expr(),
                phase_data.expr(),
                plateau.into(),
                2.into(),
                32.into(),
                8.into(),
            ],
        )?;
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

type EventRow = (String, i64, i64, i64);

fn rows(program: &Scheduled) -> ExampleResult<Vec<EventRow>> {
    let events = program.events(10_000)?;
    Ok(events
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
            ) => Some((kind.clone(), *qudit, start, *duration)),
            _ => None,
        })
        .collect())
}

fn main() -> ExampleResult {
    let authored = Target::from_json(include_str!("../targets/flux_cz_authored.json"))?;
    let shipped = Target::from_json(include_str!("../targets/flux_cz_shipped.json"))?;
    let authored_lines: &[&[usize]] = &[&[1], &[0]];
    let shipped_lines: &[&[usize]] = &[&[0], &[1]];
    let compiled = build(&authored, authored_lines, 51)?;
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

    let reference = build(&shipped, shipped_lines, 51)?.lower(&values)?;
    assert_eq!(original, rows(&reference)?);
    println!("same schedule as the shipped CZ");

    let rebound = [-0.3015, -0.3, 0.2003, 0.0, 0.1].map(Argument::Float);
    let new_values = compiled.lower(&rebound)?;
    assert_eq!(rows(&new_values)?, original);
    println!("rebound transition to -0.3 and data phase to 0.1");

    let longer = build(&authored, authored_lines, 53)?.lower(&values)?;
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
