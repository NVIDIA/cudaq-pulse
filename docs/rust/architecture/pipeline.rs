// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::system::QuantumSystem;
use cudaq_pulse::{CompileOptions, ControllerLimits, EventKind, Kernel, NS, compile};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

fn main() -> ExampleResult {
    // [docs:measure_and_flip]
    docs_snippets::region("measure_and_flip"); // docs:hide
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "one-qubit",
        "clock_ghz": 1.0,
        "qudits": [{"index": 0, "frequency_hz": 5e9, "t1_us": 50.0,
                    "t2_star_us": 30.0, "anharmonicity_hz": -2e8}],
        "control_system": {"controllers": [{"clock_ghz": 1.0,
            "cycles_per_timestep": 4, "feedback_latency_cycles": 200}]},
    }))?;
    let target = system.target()?;
    let kernel = Kernel::new("measure_and_flip", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        let outcome = builder.readout(&mut readout, probe)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let pulse = builder.gaussian(NS.checked_scale(40.0)?, 0.5, NS.checked_scale(10.0)?)?;
        builder.if_(outcome, |builder, excited| {
            if excited {
                builder.drive(&mut drive, pulse)?;
            }
            Ok(())
        })
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let report = scheduled.check_limits(&ControllerLimits {
        feedback_latency_cycles: 200,
        ..Default::default()
    })?;
    println!("{:?}", report.violations);
    for event in scheduled.events(10_000)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                line,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            if matches!(kind.as_str(), "drive" | "readout") {
                println!("{kind} {line} {start} {}", start + duration);
            }
        }
    }
    // [/docs:measure_and_flip]
    assert_eq!(scheduled.duration_cycles()?, 440);
    Ok(())
}
