// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction,
    ClassicalType, CompileOptions, ControllerLimits, EventKind, Kernel, NS, Param, Schedule,
    Target, Time, compile, export::ExportOptions, system::QuantumSystem,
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

    // [docs:slew_limits]
    docs_snippets::region("slew_limits"); // docs:hide
    let controller = json!({
        "max_slew_per_ns": 0.05,
        "drive_lines": [{"qudit": 0, "max_slew_per_ns": 0.2}, 1],
        "readout_lines": [0, 1],
    });
    // [/docs:slew_limits]
    let mut two_qudits = system.as_dict();
    let mut second = two_qudits["qudits"][0].clone();
    second["index"] = json!(1);
    two_qudits["qudits"].as_array_mut().unwrap().push(second);
    two_qudits["control_system"] = json!({"controllers": [controller]});
    let slew_target = QuantumSystem::from_dict(&two_qudits)?.target()?;
    let target_json: serde_json::Value = serde_json::from_str(&slew_target.canonical_json())?;
    let limits = &target_json["control_system"]["controllers"][0]["limits"];
    assert_eq!(limits["max_slew_per_ns"], controller["max_slew_per_ns"]);
    assert_eq!(limits["drive_lines"], controller["drive_lines"]);
    assert_eq!(limits["readout_lines"], controller["readout_lines"]);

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

    // [docs:per_controller_link]
    docs_snippets::region("per_controller_link"); // docs:hide
    let target = Target::from_json(include_str!("../targets/per_controller_decoder.json"))?;
    // [/docs:per_controller_link]
    let decoder = Kernel::new("two_decoders", &target, |builder| {
        let mut function = ClassicalFunction::new("decode", 200.0);
        function.args = vec![ClassicalType::Bits(1)];
        function.results = vec![ClassicalType::F64];
        for carrier in [0, 1] {
            let qudit = builder.qudit(carrier)?;
            let mut readout = builder.readout_line(&qudit)?;
            let mut drive = builder.drive_line(&qudit)?;
            let probe = builder.square(40, 0.1)?;
            let outcome = builder.readout(&mut readout, probe)?;
            let mut call = builder
                .submit_classical(&function, &[ClassicalArgument::Measurements(&[outcome])])?;
            let reply = builder.wait_classical(&mut call, None)?;
            let [ClassicalAnswer::Number(amplitude)] = reply.answers.as_slice() else {
                return Err(BuildError::InvalidInput("decoder returns one amplitude"));
            };
            let pulse = builder.square(8, amplitude.clone())?;
            builder.drive(&mut drive, pulse)?;
        }
        Ok(())
    })?;
    let compile_options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let scheduled = compile(&decoder, &compile_options)?.lower(&[])?;
    let export = ExportOptions::new("per-controller-decoder", &target);
    let mut submit_cycles = [0; 2];
    for (controller, cycles) in submit_cycles.iter_mut().enumerate() {
        let bytes = scheduled.export_v1(&export, Some(controller))?;
        let program: serde_json::Value = serde_json::from_slice(&bytes)?;
        let calls = program["calls"]
            .as_array()
            .ok_or("export needs a calls table")?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["controller"], controller);
        *cycles = calls[0]["submit_cycles"]
            .as_i64()
            .ok_or("call needs a submission cycle")?;
    }
    assert_eq!(submit_cycles, [40, 40]);
    Ok(())
}
