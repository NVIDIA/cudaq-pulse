// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, Definition, DefinitionLines, EventKind, KernelBuilder, NumericType, Param, Qudit,
    Scheduled,
};
use cudaq_pulse_examples::ExampleResult;

pub(super) const DATA: usize = 3;
pub(super) const AUX: usize = 10;
pub(super) const AUTHORED_LINES: &[&[usize]] = &[&[1], &[0]];
pub(super) const SHIPPED_LINES: &[&[usize]] = &[&[0], &[1]];

pub(super) fn call_cz(
    builder: &mut KernelBuilder<'_>,
    auxiliary: Qudit,
    data: Qudit,
    coupling_lines: &[&[usize]],
    plateau: i64,
    ramp: i64,
) -> BuildResult<()> {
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
            ramp.into(),
            8.into(),
        ],
    )?;
    Ok(())
}

type EventRow = (String, i64, i64, i64);

pub(super) fn rows(program: &Scheduled) -> ExampleResult<Vec<EventRow>> {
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
