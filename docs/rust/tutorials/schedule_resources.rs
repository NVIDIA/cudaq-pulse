// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, f64::consts::FRAC_PI_2};

use cudaq_pulse::{
    BuildResult, CompileOptions, Gate, Kernel, KernelBuilder, NS, Schedule, Scheduled, Target,
    compile,
    export::{
        ControllerEvent, ControllerProgram, EventKind, ExportOptions, LineRole, ShapeKey, shape_key,
    },
};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
type Round = fn(&mut KernelBuilder<'_>, i64) -> BuildResult<()>;
const TRANSMON_DATA: [(i64, &str); 4] = [(4, "D5"), (7, "D8"), (3, "D4"), (6, "D7")];

fn repeat_round<'a>(
    kernel: &mut KernelBuilder<'a>,
    rounds: i64,
    body: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<()>,
) -> BuildResult<()> {
    if rounds == 1 {
        body(kernel)
    } else {
        kernel.repeat(0, rounds, 1, body)
    }
}

// [docs:transmon_kernel]
fn transmon_round(kernel: &mut KernelBuilder<'_>, rounds: i64) -> BuildResult<()> {
    let ancilla = kernel.qudit(14)?; // Z2
    let mut check = kernel.drive_line(&ancilla)?;
    let mut probe = kernel.readout_line(&ancilla)?;
    let half = check.calibration(kernel, Gate::X90, [0, 1])?;
    let mut data = TRANSMON_DATA
        .map(|(id, _)| {
            let qudit = kernel.qudit(id)?;
            kernel.drive_line(&qudit)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    repeat_round(kernel, rounds, |kernel| {
        kernel.drive_calibrated(&mut check, half)?;
        for line in &mut data {
            kernel.sync(&mut [(&mut check).into(), (&mut *line).into()])?;
            kernel.wait(&mut check, NS.checked_scale(98.0)?)?;
            kernel.wait(&mut *line, NS.checked_scale(98.0)?)?;
            kernel.sync(&mut [(&mut check).into(), (&mut *line).into()])?;
        }
        kernel.drive_calibrated(&mut check, half)?;
        for line in &mut data {
            let flip = line.calibration(kernel, Gate::X, [0, 1])?;
            kernel.drive_calibrated(line, flip)?;
        }
        kernel.sync(&mut [(&mut check).into(), (&mut probe).into()])?;
        let measurement = probe.calibration(kernel, [0, 1])?;
        let outcome = kernel.readout_calibrated(&mut probe, measurement)?;
        kernel.sync(&mut [(&mut check).into(), (&mut probe).into()])?;
        let flip = check.calibration(kernel, Gate::X, [0, 1])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive_calibrated(&mut check, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:transmon_kernel]

// [docs:cat_kernel]
fn cat_round(kernel: &mut KernelBuilder<'_>, rounds: i64) -> BuildResult<()> {
    let storage = kernel.qudit(0)?; // C0
    let ancilla = kernel.qudit(4)?; // A01
    let mut s = kernel.drive_line(&storage)?;
    let mut d = kernel.drive_line(&ancilla)?;
    let mut r = kernel.readout_line(&ancilla)?;
    let rate = FRAC_PI_2 / 20.0 / 0.12566370614359174;
    let quarter = kernel.square(NS.checked_scale(20.0)?, rate)?;
    let push = kernel.square(NS.checked_scale(40.0)?, 0.05)?;
    repeat_round(kernel, rounds, |kernel| {
        kernel.drive(&mut s, push)?;
        kernel.drive(&mut d, quarter)?;
        kernel.sync(&mut [(&mut s).into(), (&mut d).into()])?;
        kernel.wait(&mut d, NS.checked_scale(480.0)?)?;
        kernel.drive(&mut d, quarter)?;
        kernel.sync(&mut [(&mut s).into(), (&mut d).into(), (&mut r).into()])?;
        let probe = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
        let odd = kernel.readout(&mut r, probe)?;
        kernel.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        kernel.if_(odd, |kernel, excited| {
            if excited {
                let flip = kernel.square(NS.checked_scale(40.0)?, rate)?;
                kernel.drive(&mut d, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:cat_kernel]

// [docs:atom_kernel]
fn atom_round(kernel: &mut KernelBuilder<'_>, rounds: i64) -> BuildResult<()> {
    let a = kernel.qudit(0)?;
    let b = kernel.qudit(1)?;
    let mut da = kernel.drive_line(&a)?;
    let mut db = kernel.drive_line(&b)?;
    let mut ra = kernel.readout_line(&a)?;
    let mut rb = kernel.readout_line(&b)?;
    repeat_round(kernel, rounds, |kernel| {
        let flip_a = kernel.square(NS.checked_scale(250.0)?, 1.0)?;
        let flip_b = kernel.square(NS.checked_scale(250.0)?, 1.0)?;
        kernel.drive(&mut da, flip_a)?;
        kernel.drive(&mut db, flip_b)?;
        kernel.sync(&mut [
            (&mut da).into(),
            (&mut db).into(),
            (&mut ra).into(),
            (&mut rb).into(),
        ])?;
        let probe_a = kernel.square(NS.checked_scale(10_000.0)?, 0.1)?;
        let probe_b = kernel.square(NS.checked_scale(10_000.0)?, 0.1)?;
        kernel.readout(&mut ra, probe_a)?;
        kernel.readout(&mut rb, probe_b)?;
        kernel.sync(&mut [
            (&mut da).into(),
            (&mut db).into(),
            (&mut ra).into(),
            (&mut rb).into(),
        ])
    })
}
// [/docs:atom_kernel]

fn scheduled(chip: &Target, round: Round, rounds: i64, policy: Schedule) -> AnyResult<Scheduled> {
    let kernel = Kernel::new("check", chip, |kernel| round(kernel, rounds))?;
    let options = CompileOptions {
        schedule: policy,
        ..CompileOptions::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?)
}

fn controller(program: &Scheduled, chip: &Target, label: &str) -> AnyResult<ControllerProgram> {
    let bytes = program.export_v2(&ExportOptions::new(label, chip))?;
    Ok(ControllerProgram::from_bytes(&bytes)?)
}

fn played(event: &&ControllerEvent) -> bool {
    matches!(event.kind, EventKind::Drive | EventKind::Readout)
}

fn print_length(program: &Scheduled, exported: &ControllerProgram) -> AnyResult<()> {
    let ns = program.duration()?.as_nanoseconds();
    let cycles = program.duration_cycles()?;
    let events = program.events(10_000)?;
    let pulses = exported.events.iter().filter(played).count();
    println!("{ns} ns, {} operations", events.root_events().len());
    println!("{cycles} cycles at {:.1} GHz", exported.clock_ghz);
    println!("{pulses} pulses on {} lines", exported.lines.len());
    Ok(())
}

fn print_lines(
    exported: &ControllerProgram,
    names: &[(i64, &str)],
    cycles: i64,
    width: usize,
    digits: usize,
) {
    let mut lines: Vec<_> = exported.lines.iter().collect();
    lines.sort_by_key(|line| (line.qudits[0], line.role == LineRole::Readout));
    for line in lines {
        let name = names
            .iter()
            .find(|(id, _)| *id == line.qudits[0])
            .unwrap()
            .1;
        let role = if line.role == LineRole::Drive {
            "drive"
        } else {
            "readout"
        };
        let mut pulse_count = 0;
        let mut busy = 0;
        let mut tones = BTreeSet::new();
        let mut shapes = Vec::<(ShapeKey, i64)>::new();
        let mut samples = 0;
        for event in exported
            .events
            .iter()
            .filter(played)
            .filter(|event| event.line == Some(line.line))
        {
            let length = event.duration_cycles.unwrap();
            pulse_count += 1;
            busy += length;
            tones.extend(
                event
                    .tones
                    .iter()
                    .filter_map(|tone| tone.frequency_hz.map(f64::to_bits)),
            );
            let key = event
                .waveform
                .and_then(|index| shape_key(exported.waveforms.get(index)));
            if let Some(key) = key {
                let shape = (key, length);
                if shapes.contains(&shape) {
                    continue;
                }
                shapes.push(shape);
            }
            // Each target in this tutorial uses one sample per program cycle.
            samples += length;
        }
        let who = format!("{name} {role}");
        let idle = cycles - busy;
        let idle_digits = digits.max(4);
        println!(
            "{who:width$} {pulse_count} pulses, busy {busy:digits$}, idle {idle:idle_digits$}, {} tone, {samples} samples",
            tones.len()
        );
    }
}

fn peak_drives(exported: &ControllerProgram) -> i32 {
    let mut edges = Vec::new();
    for event in &exported.events {
        if event.kind == EventKind::Drive {
            let start = event.start_cycles.unwrap();
            edges.push((start, 1));
            edges.push((start + event.duration_cycles.unwrap(), -1));
        }
    }
    edges.sort_unstable();
    let mut active = 0;
    edges
        .into_iter()
        .map(|(_, delta)| {
            active += delta;
            active
        })
        .max()
        .unwrap_or(0)
}

fn print_rounds(chip: &Target, round: Round, per_round: usize) -> AnyResult<()> {
    for rounds in [1, 10, 10_000] {
        let program = scheduled(chip, round, rounds, Schedule::Alap)?;
        let timing = program.timing()?;
        let kept = timing.loops.first().and_then(|row| row.trips).unwrap_or(0);
        // The scheduler can write the first round before the retained loop.
        assert!(matches!(rounds - kept, 0 | 1));
        let periods: Vec<_> = timing
            .loops
            .iter()
            .filter_map(|row| row.repeated_period_cycles)
            .collect();
        let us = program.duration()?.as_nanoseconds() / 1000.0;
        let held = program.metrics().op_count;
        println!(
            "{rounds:>5} rounds: {us:.2} us, {} pulses, {held} operations held, loop periods {periods:?}",
            per_round * usize::try_from(rounds)?
        );
    }
    Ok(())
}

fn main() -> AnyResult<()> {
    let names = [(3, "D4"), (4, "D5"), (6, "D7"), (7, "D8"), (14, "Z2")];
    let transmons = Target::from_json(include_str!(
        "../targets/schedule_resources_transmons_default.json"
    ))?;
    docs_snippets::region("transmon_kernel"); // docs:hide
    println!("{:?}", TRANSMON_DATA.map(|(_, name)| name));
    // [docs:transmon_length]
    docs_snippets::region("transmon_length"); // docs:hide
    let program = scheduled(&transmons, transmon_round, 1, Schedule::Alap)?;
    let exported = controller(&program, &transmons, "transmon_surface17")?;
    print_length(&program, &exported)?;
    // [/docs:transmon_length]
    // [docs:transmon_lines]
    docs_snippets::region("transmon_lines"); // docs:hide
    let duration = program.duration_cycles()?;
    print_lines(&exported, &names, duration, 11, 3);
    // [/docs:transmon_lines]
    // [docs:transmon_limit]
    docs_snippets::region("transmon_limit"); // docs:hide
    let limited = Target::from_json(include_str!(
        "../targets/schedule_resources_transmons_limited.json"
    ))?;
    let rcp = scheduled(&limited, transmon_round, 1, Schedule::Rcp)?;
    let restricted = controller(&rcp, &limited, "transmon_surface17")?;
    println!(
        "{} drives at once, {duration} cycles",
        peak_drives(&exported)
    );
    println!(
        "{} drives at once, {} cycles",
        peak_drives(&restricted),
        rcp.duration_cycles()?
    );
    // [/docs:transmon_limit]
    // [docs:transmon_rounds]
    docs_snippets::region("transmon_rounds"); // docs:hide
    print_rounds(
        &transmons,
        transmon_round,
        exported.events.iter().filter(played).count(),
    )?;
    // [/docs:transmon_rounds]

    let names = [(0, "C0"), (4, "A01")];
    let cats = Target::from_json(include_str!(
        "../targets/schedule_resources_cat-qubits_default.json"
    ))?;
    docs_snippets::region("cat_kernel"); // docs:hide
    // [docs:cat_length]
    docs_snippets::region("cat_length"); // docs:hide
    let program = scheduled(&cats, cat_round, 1, Schedule::Alap)?;
    let exported = controller(&program, &cats, "cat_chain:2")?;
    print_length(&program, &exported)?;
    // [/docs:cat_length]
    // [docs:cat_lines]
    docs_snippets::region("cat_lines"); // docs:hide
    let duration = program.duration_cycles()?;
    print_lines(&exported, &names, duration, 15, 3);
    // [/docs:cat_lines]
    // [docs:cat_limit]
    docs_snippets::region("cat_limit"); // docs:hide
    let limited = Target::from_json(include_str!(
        "../targets/schedule_resources_cat-qubits_limited.json"
    ))?;
    let rcp = scheduled(&limited, cat_round, 1, Schedule::Rcp)?;
    let restricted = controller(&rcp, &limited, "cat_chain:2")?;
    println!(
        "{} drives at once, {duration} cycles",
        peak_drives(&exported)
    );
    println!(
        "{} drives at once, {} cycles",
        peak_drives(&restricted),
        rcp.duration_cycles()?
    );
    print_lines(&restricted, &names, rcp.duration_cycles()?, 15, 3);
    // [/docs:cat_limit]
    // [docs:cat_rounds]
    docs_snippets::region("cat_rounds"); // docs:hide
    print_rounds(
        &cats,
        cat_round,
        exported.events.iter().filter(played).count(),
    )?;
    // [/docs:cat_rounds]

    let names = [(0, "A1"), (1, "A2")];
    let atoms = Target::from_json(include_str!(
        "../targets/schedule_resources_neutral-atoms_default.json"
    ))?;
    docs_snippets::region("atom_kernel"); // docs:hide
    // [docs:atom_length]
    docs_snippets::region("atom_length"); // docs:hide
    let program = scheduled(&atoms, atom_round, 1, Schedule::Alap)?;
    let exported = controller(&program, &atoms, "atom-pair")?;
    print_length(&program, &exported)?;
    // [/docs:atom_length]
    // [docs:atom_lines]
    docs_snippets::region("atom_lines"); // docs:hide
    let duration = program.duration_cycles()?;
    print_lines(&exported, &names, duration, 11, 5);
    // [/docs:atom_lines]
    // [docs:atom_limit]
    docs_snippets::region("atom_limit"); // docs:hide
    let limited = Target::from_json(include_str!(
        "../targets/schedule_resources_neutral-atoms_limited.json"
    ))?;
    let rcp = scheduled(&limited, atom_round, 1, Schedule::Rcp)?;
    let restricted = controller(&rcp, &limited, "atom-pair")?;
    println!(
        "{} drives at once, {duration} cycles",
        peak_drives(&exported)
    );
    println!(
        "{} drives at once, {} cycles",
        peak_drives(&restricted),
        rcp.duration_cycles()?
    );
    // [/docs:atom_limit]
    // [docs:atom_rounds]
    docs_snippets::region("atom_rounds"); // docs:hide
    print_rounds(
        &atoms,
        atom_round,
        exported.events.iter().filter(played).count(),
    )?;
    // [/docs:atom_rounds]
    Ok(())
}
