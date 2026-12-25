// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{Definition, DefinitionLines, Error, EventKind, NumericType, Scheduled};

const DRIVE: DefinitionLines = DefinitionLines {
    drive: true,
    readout: false,
};

pub fn drive_definition(name: &str, qudits: usize) -> Definition<'_> {
    let lines: &'static [DefinitionLines] = match qudits {
        1 => &[DRIVE],
        2 => &[DRIVE, DRIVE],
        _ => unreachable!("the tutorial definitions use one or two qudits"),
    };
    Definition {
        name,
        value_types: &[NumericType::F64],
        qudit_lines: lines,
        coupling_lines: &[],
        measurements: 0,
        readouts: 0,
    }
}

pub fn print_drives(program: &Scheduled) -> Result<(), Error> {
    let events = program.events(10_000)?;
    let mut drives = Vec::new();
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
            && kind == "drive"
        {
            drives.push((start, *qudit, *length));
        }
    }
    drives.sort_unstable();
    for (start, qudit, length) in drives {
        println!("drive {qudit} {start} {length}");
    }
    Ok(())
}
