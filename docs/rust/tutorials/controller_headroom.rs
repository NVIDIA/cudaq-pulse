// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, ControllerLimits, Error, Gate, LoopMode, NS,
    Schedule, Scheduled, Target, US, compile,
    export::{ControllerEvent, ControllerProgram, EventKind, ExportOptions, ShapeKey, shape_key},
    kernel,
    system::QuantumSystem,
};
use serde_json::{Value, json};

type ExampleResult<T> = Result<T, Box<dyn std::error::Error>>;

// [docs:kernel]
#[kernel]
fn rounds_of(rounds: i64, mode: LoopMode) -> BuildResult<()> {
    let ancilla = qudit(14)?; // Z2
    let mut ancilla_drive = drive_line(&ancilla)?;
    let mut ancilla_readout = readout_line(&ancilla)?;
    let half_flip = drive_calibration(&ancilla_drive, Gate::X90, [0, 1])?;
    let flip = drive_calibration(&ancilla_drive, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&ancilla_readout, [0, 1])?;
    let mut data_drives = Vec::new();
    for carrier in [4, 7, 3, 6] {
        let qudit = qudit(carrier)?;
        data_drives.push(drive_line(&qudit)?);
    }
    let cz_slot = NS.checked_scale(98.0)?;
    repeat(0..rounds, mode, {
        drive_calibrated(&mut ancilla_drive, half_flip)?;
        for data in &mut data_drives {
            sync(&mut ancilla_drive, &mut *data)?;
            wait(&mut ancilla_drive, cz_slot.clone())?;
            wait(&mut *data, cz_slot.clone())?;
            sync(&mut ancilla_drive, &mut *data)?;
        }
        drive_calibrated(&mut ancilla_drive, half_flip)?;
        for data in &mut data_drives {
            let echo = drive_calibration(data, Gate::X, [0, 1])?;
            drive_calibrated(data, echo)?;
        }
        sync(&mut ancilla_drive, &mut ancilla_readout)?;
        let outcome = readout_calibrated(&mut ancilla_readout, measurement)?;
        sync(&mut ancilla_drive, &mut ancilla_readout)?;
        if outcome {
            drive_calibrated(&mut ancilla_drive, flip)?;
        }
    })
}

fn scheduled_rounds(
    chip: &Target,
    rounds: i64,
    mode: LoopMode,
    policy: Schedule,
) -> ExampleResult<Scheduled> {
    let kernel = rounds_of(chip, rounds, mode)?;
    let options = CompileOptions {
        schedule: policy,
        ..Default::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?)
}
// [/docs:kernel]

fn attach_controller(
    base: &Target,
    controller: Value,
    lanes: Option<i64>,
) -> ExampleResult<Target> {
    // Translate the inline control system to the target's compile settings.
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "headroom_controller",
        "model": {"kind": "transmon"},
        "clock_ghz": base.clock_ghz(),
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {
            "controllers": [controller],
            "max_concurrent_drives": lanes,
        },
    }))?;
    let metadata: Value = serde_json::from_str(&system.target()?.canonical_json())?;
    let mut document: Value = serde_json::from_str(&base.canonical_json())?;
    document["control_system"] = metadata["control_system"].clone();
    Ok(Target::from_json(document.to_string())?)
}

fn controller(schedule: &Scheduled, chip: &Target) -> ExampleResult<ControllerProgram> {
    let bytes = schedule.export_v2(&ExportOptions::new("transmon_surface17", chip))?;
    Ok(ControllerProgram::from_bytes(&bytes)?)
}

fn held_instructions(events: &[ControllerEvent]) -> usize {
    events
        .iter()
        .map(|event| match event.kind {
            EventKind::Loop => held_instructions(&event.body),
            _ => 1,
        })
        .sum()
}

fn played(event: &&ControllerEvent) -> bool {
    matches!(event.kind, EventKind::Drive | EventKind::Readout)
}

fn waveform_memory(program: &ControllerProgram) -> i64 {
    let mut stored = BTreeMap::<usize, Vec<(ShapeKey, i64)>>::new();
    for event in program.events.iter().filter(played) {
        let line = event.line.unwrap();
        let waveform = program.waveforms.get(event.waveform.unwrap());
        let shape = shape_key(waveform).unwrap();
        let duration = event.duration_cycles.unwrap();
        // The example uses one sample per cycle and stores each shape once.
        let shapes = stored.entry(line).or_default();
        let pulse = (shape, duration);
        if !shapes.contains(&pulse) {
            shapes.push(pulse);
        }
    }
    stored
        .values()
        .map(|shapes| shapes.iter().map(|(_, samples)| samples).sum())
        .max()
        .unwrap_or(0)
}

fn tones_per_line(program: &ControllerProgram) -> usize {
    let mut tones = BTreeMap::<usize, BTreeSet<u64>>::new();
    for event in program.events.iter().filter(played) {
        let line = tones.entry(event.line.unwrap()).or_default();
        line.extend(
            event
                .tones
                .iter()
                .filter_map(|tone| tone.frequency_hz.map(f64::to_bits)),
        );
    }
    tones.values().map(BTreeSet::len).max().unwrap_or(0)
}

fn drives_at_once(program: &ControllerProgram) -> (i64, i64) {
    let mut edges = Vec::new();
    for event in &program.events {
        if event.kind == EventKind::Drive {
            let start = event.start_cycles.unwrap();
            edges.extend([(start, 1), (start + event.duration_cycles.unwrap(), -1)]);
        }
    }
    edges.sort_unstable();
    let mut active = 0;
    let mut peak = (0, 0);
    for (cycle, delta) in edges {
        active += delta;
        if active > peak.0 {
            peak = (active, cycle);
        }
    }
    peak
}

fn main() -> ExampleResult<()> {
    // [docs:setup]
    docs_snippets::region("setup"); // docs:hide
    let longest = US.checked_scale(100.0)?;
    let base = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let feedback = 200;
    let pulse_limit = 64;
    let instruction_limit = 400;
    let sample_limit = 1024;
    let tone_limit = 2;
    let lanes = 4;
    let chip = attach_controller(
        &base,
        json!({
            "feedback_latency_cycles": feedback,
            "max_program_duration": longest.as_nanoseconds(),
            "max_pulses": pulse_limit,
            "max_instructions": instruction_limit,
            "waveform_memory_samples": sample_limit,
            "max_frequencies_per_line": tone_limit,
        }),
        Some(lanes),
    )?;
    let limits = ControllerLimits {
        max_events: Some(pulse_limit),
        waveform_samples: Some(sample_limit),
        max_frequencies_per_line: Some(tone_limit),
        feedback_latency_cycles: feedback,
        ..Default::default()
    };
    // [/docs:setup]

    docs_snippets::region("kernel"); // docs:hide
    // [docs:usage]
    docs_snippets::region("usage"); // docs:hide
    let round = scheduled_rounds(&chip, 1, LoopMode::Expanded, Schedule::AlapRcp)?;
    let report = round.check_limits(&limits)?;
    assert!(report.violations.is_empty() && report.unresolved.is_empty());
    let export = controller(&round, &chip)?;
    let used = [
        (
            "max_pulses",
            export.events.iter().filter(played).count() as i64,
            pulse_limit,
        ),
        (
            "max_instructions",
            held_instructions(&export.events) as i64,
            instruction_limit,
        ),
        (
            "waveform_memory_samples",
            waveform_memory(&export),
            sample_limit,
        ),
        (
            "max_frequencies_per_line",
            tones_per_line(&export) as i64,
            tone_limit,
        ),
        ("max_concurrent_drives", drives_at_once(&export).0, lanes),
        (
            "max_program_duration (ns)",
            round.duration()?.as_nanoseconds() as i64,
            longest.as_nanoseconds() as i64,
        ),
    ];
    for (limit, value, bound) in used {
        assert!(value <= bound, "{limit} uses {value} of {bound}");
        let percent = 100.0 * value as f64 / bound as f64;
        println!("{limit:26} {value:>8} of {bound:>8}  ({percent:5.1}%)");
    }
    // [/docs:usage]

    // [docs:past_limit]
    docs_snippets::region("past_limit"); // docs:hide
    let tight = attach_controller(
        &base,
        json!({"feedback_latency_cycles": feedback, "max_pulses": 6}),
        Some(2),
    )?;
    let refused = scheduled_rounds(&tight, 1, LoopMode::Expanded, Schedule::Rcp).unwrap_err();
    let Some(CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    }) = refused.downcast_ref::<CompileError>()
    else {
        return Err(refused);
    };
    for violation in violations {
        println!("{violation}");
    }
    // [/docs:past_limit]
    assert_eq!(violations.len(), 1);

    // [docs:many_rounds]
    docs_snippets::region("many_rounds"); // docs:hide
    for rounds in [10, 100] {
        let kept = scheduled_rounds(&chip, rounds, LoopMode::Recorded, Schedule::AlapRcp)?;
        let export = controller(&kept, &chip)?;
        println!(
            "{rounds} rounds kept in a loop: {} instructions held",
            held_instructions(&export.events)
        );
    }

    // Inspect the unconstrained placement to see which resource bounds it exceeds.
    let plain = attach_controller(&base, json!({"feedback_latency_cycles": feedback}), None)?;
    let written = scheduled_rounds(&plain, 20, LoopMode::Expanded, Schedule::Alap)?;
    let report = written.check_limits(&limits)?;
    for violation in &report.violations {
        println!("{violation}");
    }
    let export = controller(&written, &chip)?;
    let instructions = held_instructions(&export.events) as i64;
    assert!(instructions > instruction_limit);
    println!("{instructions} instructions of {instruction_limit}");
    let (drives, cycle) = drives_at_once(&export);
    assert!(drives > lanes);
    println!("{drives} drives play at once from cycle {cycle}");
    // [/docs:many_rounds]

    // [docs:duration]
    docs_snippets::region("duration"); // docs:hide
    let kept = scheduled_rounds(&chip, 10, LoopMode::Recorded, Schedule::AlapRcp)?;
    let timing = kept.timing()?;
    let period = timing.loops[0].repeated_period_cycles.unwrap();
    let most = longest.to_cycles(chip.clock_ghz())? / period;
    println!("a round is {period} cycles; at most {most} rounds");
    let fitting = scheduled_rounds(&chip, most, LoopMode::Recorded, Schedule::AlapRcp)?;
    println!("{} cycles", fitting.duration_cycles()?);
    let error =
        scheduled_rounds(&chip, most + 1, LoopMode::Recorded, Schedule::AlapRcp).unwrap_err();
    let Some(CompileError::Native {
        error: Error::Native(native),
        ..
    }) = error.downcast_ref::<CompileError>()
    else {
        return Err(error);
    };
    let message = native.message.as_deref().unwrap();
    let start = message.find("kernel 'rounds_of' lasts").unwrap();
    println!("{}", message[start..].split(" (").next().unwrap());
    // [/docs:duration]

    // [docs:export]
    docs_snippets::region("export"); // docs:hide
    for rounds in [1, 10, 100, 1000] {
        let mode = if rounds == 1 {
            LoopMode::Expanded
        } else {
            LoopMode::Recorded
        };
        let kept = scheduled_rounds(&plain, rounds, mode, Schedule::Alap)?;
        let bytes = kept.export_v2(&ExportOptions::new("transmon_surface17", &plain))?;
        println!("{rounds:>4} rounds: /2 {:>4} bytes", bytes.len());
    }
    // [/docs:export]
    Ok(())
}
