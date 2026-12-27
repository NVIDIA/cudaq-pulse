// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time one surface-code cycle using calibrated transmon pulses and CZ slots.

use cudaq_pulse::EventKind;
use cudaq_pulse_examples::{
    ExampleResult,
    control_systems_compared::Fixture,
    surface17::{physical_system, print_cz_steps, surface_code_cycle},
    transmon_target,
};

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let system = physical_system()?;
    let fixture = Fixture::load()?;

    print_cz_steps(&system, &fixture);

    let module = surface_code_cycle(&target, &fixture)?;
    let events = module.events(10_000)?;
    let mut makespan = 0;
    let mut calibrated_drives = 0;
    let mut cz_waits = 0;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            makespan = makespan.max(start + duration);
            if kind == "drive" {
                assert_eq!(*duration, 80);
                calibrated_drives += 1;
            }
            if kind == "wait" {
                assert_eq!(*duration, 196);
                cz_waits += 1;
            }
        }
    }
    assert_eq!(calibrated_drives, 52);
    assert_eq!(cz_waits, 48);
    assert_eq!(makespan, 2_048);
    println!(
        "\nCompiled and verified: total = {} ns, with 8 CZ steps of 98 ns and 6 single-qubit slots of 40 ns",
        makespan as f64 / target.clock_ghz(),
    );
    Ok(())
}
