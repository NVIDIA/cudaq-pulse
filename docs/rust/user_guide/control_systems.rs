// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, ControllerLimits, EventKind, Kernel, NS, Param, Target,
    Time, compile, system::QuantumSystem,
};
use serde_json::json;

// [docs:reset]
fn active_reset(
    target: &Target,
    flip_duration: Time,
    flip_sigma: Time,
    readout_duration: Time,
) -> BuildResult<Kernel<'_>> {
    let flip_amplitude = Param::<f64>::new(0, "flip_amplitude");
    Kernel::new("active_reset", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qudit)?;
        let mut readout_line = kernel.readout_line(&qudit)?;
        let flip = kernel.gaussian(flip_duration, &flip_amplitude, flip_sigma)?;
        let probe = kernel.square(readout_duration, 0.05)?;
        kernel.drive(&mut drive_line, flip)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let outcome = kernel.readout(&mut readout_line, probe)?;
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive(&mut drive_line, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:reset]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:controller]
    docs_snippets::region("controller"); // docs:hide
    let controller = json!({
        "clock_ghz": 1.0,
        "cycles_per_timestep": 4,
        "sample_rate_ghz": 1.0,
        "min_pulse_cycles": 16,
        "waveform_memory_samples": 16384,
        "max_frequencies_per_line": 4,
        "max_amplitude": 1.0,
        "feedback_latency_cycles": 200,
    });
    // [/docs:controller]

    // [docs:system]
    docs_snippets::region("system"); // docs:hide
    let control_system = json!({"controllers": [controller]});
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "one-qubit",
        "model": {"kind": "transmon"},
        "clock_ghz": 1.0,
        "qudits": [{
            "index": 0,
            "frequency_hz": 5.0e9,
            "t1_us": 50.0,
            "t2_star_us": 30.0,
            "anharmonicity_hz": -2.0e8,
        }],
        "control_system": control_system,
    }))?;
    let controllers = system.control_system().unwrap()["controllers"]
        .as_array()
        .unwrap();
    println!("{} controller", controllers.len());
    println!("clock: {:.1} GHz", system.clock_ghz());
    let target = system.target()?;
    // [/docs:system]
    assert_eq!(controllers.len(), 1);
    assert_eq!(target.clock_ghz(), 1.0);

    docs_snippets::region("reset"); // docs:hide
    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let reset = active_reset(
        &target,
        NS.checked_scale(40.0)?,
        NS.checked_scale(10.0)?,
        NS.checked_scale(200.0)?,
    )?;
    let scheduled = compile(&reset, &CompileOptions::default())?.lower(&[Argument::Float(0.5)])?;
    println!("length: {:.0} ns", scheduled.duration()?.as_nanoseconds());
    println!("{:8} {:>4} {:>6} {:>6}", "kind", "line", "start", "end");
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
            println!("{kind:8} {line:>4} {start:>6} {:>6}", start + duration);
        }
    }
    // [/docs:schedule]
    assert_eq!(scheduled.duration_cycles()?, 480);

    // [docs:memory]
    docs_snippets::region("memory"); // docs:hide
    let limits = ControllerLimits {
        samples_per_cycle: [2, 1], // Two samples per cycle at the 1 GHz program clock.
        waveform_samples: Some(65_536),
        shared_waveform_memory: true,
        ..Default::default()
    };
    let report = scheduled.check_limits(&limits)?;
    assert!(report.violations.is_empty());
    // [/docs:memory]
    assert!(report.unresolved.is_empty());
    let smaller = ControllerLimits {
        waveform_samples: Some(450),
        ..limits
    };
    let report = scheduled.check_limits(&smaller)?;
    assert!(
        report
            .violations
            .iter()
            .any(|issue| issue.contains("shared waveform memory"))
    );
    let per_line = ControllerLimits {
        shared_waveform_memory: false,
        ..smaller
    };
    assert!(scheduled.check_limits(&per_line)?.violations.is_empty());
    Ok(())
}
