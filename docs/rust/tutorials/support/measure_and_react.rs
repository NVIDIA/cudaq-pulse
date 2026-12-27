// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{Error, EventKind, Scheduled};

pub fn print_schedule(program: &Scheduled, show_qudit: bool) -> Result<(), Error> {
    if show_qudit {
        println!("{:8} {:>5} {:>6} {:>6}", "kind", "qudit", "start", "length");
    } else {
        println!("{:8} {:>6} {:>6}", "kind", "start", "length");
    }

    let events = program.events(10_000)?;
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
        {
            if show_qudit {
                println!("{kind:8} {qudit:>5} {start:>6} {length:>6}");
            } else {
                println!("{kind:8} {start:>6} {length:>6}");
            }
        }
    }
    Ok(())
}
