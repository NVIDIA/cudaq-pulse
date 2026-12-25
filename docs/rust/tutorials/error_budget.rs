// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, f64::consts::FRAC_PI_2};

use cudaq_pulse::{
    BuildResult, CompileOptions, Gate, Kernel, KernelBuilder, NS, Scheduled, Target, compile,
    export::{ControllerEvent, ControllerProgram, EventKind, ExportOptions},
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
};
use serde::Deserialize;
use serde_json::Value;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Reference {
    transmons: Device,
    #[serde(rename = "cat-qubits")]
    cats: Device,
}

#[derive(Deserialize)]
struct Device {
    qudits: Vec<Calibration>,
    data: Vec<i64>,
    cz_ns: f64,
    scale: f64,
    idle_simulation: f64,
    rounds: Vec<Round>,
    repeated: Vec<Exposure>,
}

#[derive(Deserialize)]
struct Calibration {
    carrier: i64,
    label: String,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    confusion: Option<Vec<Vec<f64>>>,
}

#[derive(Deserialize)]
struct Round {
    feedback_ns: i64,
    control_system: Value,
    duration: f64,
    rows: Vec<ReferenceRow>,
}

#[derive(Deserialize)]
struct ReferenceRow {
    drive: i64,
    readout: i64,
    idle: i64,
    exact: bool,
    budget: [f64; 4],
}

#[derive(Clone, Copy)]
struct Busy {
    drive: i64,
    readout: i64,
    idle: i64,
    exact: bool,
}

#[derive(Deserialize)]
struct Exposure {
    loop_index: Option<usize>,
    rounds: i64,
    cycles: i64,
    idle: i64,
    decay: f64,
}

fn check_exposure(
    scheduled: &Scheduled,
    target: &Target,
    qudit: &Calibration,
    expected: &[Exposure],
    print_period: bool,
) -> Result {
    let bytes = scheduled.export_v2(&ExportOptions::new("error_budget_many", target))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    // The selected carrier has unconditional, disjoint pulses within these
    // two tutorial schedules. Conditional resets occur on the ancilla.
    let busy = |events: &[ControllerEvent]| -> Result<i64> {
        let mut spans = Vec::new();
        for event in events {
            if matches!(event.kind, EventKind::Drive | EventKind::Readout)
                && let Some(line) = event.line
                && program.lines[line].qudits.contains(&qudit.carrier)
            {
                assert!(event.conditions.is_empty());
                let start = event.start_cycles.ok_or("pulse needs a start")?;
                let duration = event.duration_cycles.ok_or("pulse needs a duration")?;
                spans.push((start, start + duration));
            }
        }
        spans.sort_unstable();
        assert!(spans.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        Ok(spans.into_iter().map(|(start, end)| end - start).sum())
    };
    let mut outside = scheduled.duration_cycles()?;
    let mut groups = Vec::new();
    for event in &program.events {
        if event.kind == EventKind::Loop {
            let rounds = event.trips.ok_or("loop needs a trip count")?;
            let cycles = event.period_cycles.ok_or("loop needs a fixed period")?;
            outside -= rounds * cycles;
            groups.push((Some(groups.len()), rounds, cycles, busy(&event.body)?));
        }
    }
    if outside > 0 {
        groups.insert(0, (None, 1, outside, busy(&program.events)?));
    }
    assert_eq!(groups.len(), expected.len());
    for ((loop_index, rounds, cycles, pulse), expected) in groups.into_iter().zip(expected) {
        let idle = cycles - pulse;
        let decay = -(-(idle as f64) / target.clock_ghz() / qudit.t1_ns).exp_m1();
        let at_least_once = 1.0 - (1.0 - decay).powi(i32::try_from(rounds)?);
        assert_eq!(
            (loop_index, rounds, cycles, idle),
            (
                expected.loop_index,
                expected.rounds,
                expected.cycles,
                expected.idle
            )
        );
        assert!((decay - expected.decay).abs() < 1e-12);
        let label = loop_index.map_or_else(|| "None".into(), |index| index.to_string());
        let period = if print_period {
            format!(" of {} ns", cycles as f64 / target.clock_ghz())
        } else {
            String::new()
        };
        println!(
            "{}, loop {label}: {rounds} rounds{period}, {decay:.2e} a round, {at_least_once:.2} at least once",
            qudit.label
        );
    }
    Ok(())
}

fn controller(base: &Target, round: &Round) -> Result<Target> {
    let mut target: Value = serde_json::from_str(&base.canonical_json())?;
    target["control_system"] = round.control_system.clone();
    Ok(Target::from_json(serde_json::to_vec(&target)?)?)
}

/// Both tutorial rounds have nonoverlapping pulses per qudit and one
/// conditional terminal reset. The idle bound uses the branch with no reset.
fn single_round(
    scheduled: &Scheduled,
    target: &Target,
    qudits: &[Calibration],
) -> Result<Vec<Busy>> {
    let exported = scheduled.export_v2(&ExportOptions::new("error_budget", target))?;
    let program = ControllerProgram::from_bytes(&exported)?;
    let cycles = scheduled.duration_cycles()?;
    let branches: BTreeSet<_> = program
        .events
        .iter()
        .flat_map(|event| &event.conditions)
        .map(|condition| condition.branch)
        .collect();
    assert_eq!(branches.len(), 1);
    assert!(
        program
            .events
            .iter()
            .all(|event| event.kind != EventKind::Loop)
    );
    qudits
        .iter()
        .map(|q| {
            let mut used = Vec::new();
            let mut exact = true;
            for event in &program.events {
                if !matches!(event.kind, EventKind::Drive | EventKind::Readout) {
                    continue;
                }
                let carriers = &program.lines[event.line.ok_or("pulse without a line")?].qudits;
                if !carriers.contains(&q.carrier) {
                    continue;
                }
                if !event.conditions.is_empty() {
                    assert!(
                        event.kind == EventKind::Drive
                            && event.conditions.len() == 1
                            && event.conditions[0].arm
                    );
                    exact = false;
                    continue;
                }
                let start = event.start_cycles.ok_or("pulse is missing its start")?;
                let length = event.duration_cycles.ok_or("pulse is missing its length")?;
                used.push((start, start + length, event.kind == EventKind::Readout));
            }
            used.sort_unstable();
            assert!(used.windows(2).all(|pair| pair[0].1 <= pair[1].0));
            let (mut drive, mut readout) = (0, 0);
            for (start, end, reading) in used {
                if reading {
                    readout += end - start;
                } else {
                    drive += end - start;
                }
            }
            Ok(Busy {
                drive,
                readout,
                idle: cycles - drive - readout,
                exact,
            })
        })
        .collect()
}

fn budget(row: Busy, q: &Calibration, clock_ghz: f64) -> [f64; 4] {
    let idle_ns = row.idle as f64 / clock_ghz;
    let t_phi_rate = (1.0 / q.t2_ns - 0.5 / q.t1_ns).max(0.0);
    let pulse_ns = (row.drive + row.readout) as f64 / clock_ghz;
    let assignment = match &q.confusion {
        Some(matrix) if row.readout > 0 => 1.0 - matrix[0][0].min(matrix[1][1]),
        _ => 0.0,
    };
    [
        -(-idle_ns / q.t1_ns).exp_m1(),
        -0.5 * (-idle_ns * t_phi_rate).exp_m1(),
        -(-pulse_ns / q.t1_ns).exp_m1(),
        assignment,
    ]
}

fn verify(
    target: &Target,
    device: &Device,
    round: &Round,
    program: &Scheduled,
    busy: &[Busy],
) -> Result {
    assert_eq!(program.duration()?.as_nanoseconds(), round.duration);
    assert_eq!(busy.len(), round.rows.len());
    for ((row, expected), q) in busy.iter().zip(&round.rows).zip(&device.qudits) {
        assert_eq!(row.drive, expected.drive, "drive cycles of {}", q.label);
        assert_eq!(
            row.readout, expected.readout,
            "readout cycles of {}",
            q.label
        );
        assert_eq!(row.idle, expected.idle, "idle cycles of {}", q.label);
        assert_eq!(row.exact, expected.exact, "branch occupancy of {}", q.label);
        for (actual, expected) in budget(*row, q, target.clock_ghz())
            .into_iter()
            .zip(expected.budget)
        {
            assert!(
                (actual - expected).abs() < 1e-12,
                "{}: {actual} vs {expected}",
                q.label
            );
        }
    }
    Ok(())
}

fn print_round(program: &Scheduled, device: &Device, rows: &[Busy]) -> Result {
    println!("round: {} cycles", program.duration_cycles()?);
    println!("qudit  drive  readout  idle  exact");
    for (q, row) in device.qudits.iter().zip(rows) {
        let exact = if row.exact { "yes" } else { "no" };
        println!(
            "{:5}  {:5}  {:7}  {:4}    {exact}",
            q.label, row.drive, row.readout, row.idle
        );
    }
    Ok(())
}

fn print_budget(device: &Device, rows: &[Busy], clock_ghz: f64) {
    println!("qudit     decay   dephase    pulses   readout       sum");
    for (q, &row) in device.qudits.iter().zip(rows) {
        let parts = budget(row, q, clock_ghz);
        let [decay, dephase, pulses, readout] = parts;
        let total: f64 = parts.into_iter().sum();
        println!(
            "{:5} {decay:9.2e} {dephase:9.2e} {pulses:9.2e} {readout:9.2e} {total:9.2e}",
            q.label
        );
    }
}

fn hold(target: &Target, qudit: i64, cycles: i64) -> Result<Scheduled> {
    let kernel = Kernel::new("idle", target, |builder| {
        let q = builder.qudit(qudit)?;
        let mut drive = builder.drive_line(&q)?;
        builder.wait(&mut drive, cycles)
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn transmons(device: &Device) -> Result {
    // [docs:transmon_round]
    docs_snippets::region("transmon_round"); // docs:hide
    fn record_transmon_round(
        builder: &mut KernelBuilder<'_>,
        data: &[i64],
        cz_ns: f64,
    ) -> BuildResult<()> {
        let z2 = builder.qudit(14)?;
        let mut drive = builder.drive_line(&z2)?;
        let mut readout = builder.readout_line(&z2)?;
        let mut data_drives = data
            .iter()
            .map(|&q| {
                builder
                    .qudit(q)
                    .and_then(|qudit| builder.drive_line(&qudit))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let half = drive.calibration(builder, Gate::X90, [0, 1])?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        let measure = readout.calibration(builder, [0, 1])?;
        let slot = NS.checked_scale(cz_ns)?;
        builder.drive_calibrated(&mut drive, half)?;
        for line in &mut data_drives {
            builder.sync(&mut [(&mut drive).into(), (&mut *line).into()])?;
            builder.wait(&mut drive, slot.clone())?;
            builder.wait(&mut *line, slot.clone())?;
            builder.sync(&mut [(&mut drive).into(), (&mut *line).into()])?;
        }
        builder.drive_calibrated(&mut drive, half)?;
        for line in &mut data_drives {
            let x = line.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(line, x)?;
        }
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let measured = builder.readout_calibrated(&mut readout, measure)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.if_(measured, |builder, excited| {
            if excited {
                builder.drive_calibrated(&mut drive, flip)?;
            }
            Ok(())
        })
    }

    fn transmon_round(target: &Target, data: &[i64], cz_ns: f64) -> Result<Scheduled> {
        let kernel = Kernel::new("z2_check", target, |builder| {
            record_transmon_round(builder, data, cz_ns)
        })?;
        Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
    }

    let base = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let target = controller(&base, &device.rounds[0])?;
    let program = transmon_round(&target, &device.data, device.cz_ns)?;
    let rows = single_round(&program, &target, &device.qudits)?;
    print_round(&program, device, &rows)?;
    // [/docs:transmon_round]
    verify(&target, device, &device.rounds[0], &program, &rows)?;

    // [docs:transmon_budget]
    docs_snippets::region("transmon_budget"); // docs:hide
    print_budget(device, &rows, target.clock_ghz());
    // [/docs:transmon_budget]

    // [docs:transmon_feedback]
    docs_snippets::region("transmon_feedback"); // docs:hide
    for scenario in &device.rounds {
        let target = controller(&base, scenario)?;
        let round = transmon_round(&target, &device.data, device.cz_ns)?;
        let busy = single_round(&round, &target, &device.qudits)?;
        verify(&target, device, scenario, &round, &busy)?; // docs:hide
        let mean = busy
            .into_iter()
            .zip(&device.qudits)
            .filter(|(_, q)| device.data.contains(&q.carrier))
            .map(|(row, q)| budget(row, q, target.clock_ghz())[0])
            .sum::<f64>()
            / device.data.len() as f64;
        let duration = round.duration()?.as_nanoseconds();
        println!(
            "{} ns of feedback: {duration} ns, mean data decay {mean:.2e}",
            scenario.feedback_ns
        );
    }
    // [/docs:transmon_feedback]

    // [docs:transmon_many]
    docs_snippets::region("transmon_many"); // docs:hide
    let many = Kernel::new("z2_rounds", &target, |builder| {
        let ancilla = builder.qudit(14)?;
        builder.drive_line(&ancilla)?;
        builder.readout_line(&ancilla)?;
        for &carrier in &device.data {
            let qudit = builder.qudit(carrier)?;
            builder.drive_line(&qudit)?;
        }
        builder.repeat(0, 100, 1, |builder| {
            record_transmon_round(builder, &device.data, device.cz_ns)
        })
    })?;
    let many = compile(&many, &CompileOptions::default())?.lower(&[])?;
    let d5 = device
        .qudits
        .iter()
        .find(|qudit| qudit.label == "D5")
        .ok_or("D5 in Z2's check")?;
    check_exposure(&many, &target, d5, &device.repeated, false)?;
    // [/docs:transmon_many]

    // [docs:transmon_idle]
    docs_snippets::region("transmon_idle"); // docs:hide
    let (q, row) = device
        .qudits
        .iter()
        .zip(rows)
        .find(|(q, _)| q.label == "D5")
        .expect("D5 in Z2's check");
    let idle_ns = row.idle as f64 / target.clock_ghz();
    let held = hold(&target, q.carrier, row.idle)?;
    let decay = budget(row, q, target.clock_ghz())[0];
    let expected = (1.0 - q.thermal) * decay;
    let levels = [2; 5];
    let mut t1 = [0.0; 5];
    let mut thermal = [0.0; 5];
    t1[q.carrier as usize] = q.t1_ns;
    thermal[q.carrier as usize] = q.thermal;
    let state = held.propagate_cpu(&CpuProgramOptions {
        modes: &[q.carrier],
        level_counts: &levels,
        t1_ns: &t1,
        thermal_populations: &thermal,
        initial_density: &[
            Complex64::default(),
            Complex64::default(),
            Complex64::default(),
            Complex64::new(1.0, 0.0),
        ],
        ..Default::default()
    })?;
    let relaxed = state.probability(0).expect("two-level D5 density");
    println!("idle {idle_ns} ns: decay {decay:.4e}, (1 - p) x decay {expected:.4e}");
    println!("simulated P(0): {relaxed:.4e}");
    // [/docs:transmon_idle]
    assert!((relaxed - expected).abs() < 1e-12);
    assert!((relaxed - device.idle_simulation).abs() < 1e-12);
    Ok(())
}

fn cats(device: &Device) -> Result {
    // [docs:cat_round]
    docs_snippets::region("cat_round"); // docs:hide
    fn record_cat_round(builder: &mut KernelBuilder<'_>, scale: f64) -> BuildResult<()> {
        let c0 = builder.qudit(0)?;
        let a01 = builder.qudit(4)?;
        let mut storage = builder.drive_line(&c0)?;
        let mut drive = builder.drive_line(&a01)?;
        let mut readout = builder.readout_line(&a01)?;
        let rate = FRAC_PI_2 / 20.0 / scale;
        let quarter = builder.square(NS.checked_scale(20.0)?, rate)?;
        let push = builder.square(NS.checked_scale(40.0)?, 0.05)?;
        builder.drive(&mut storage, push)?;
        builder.drive(&mut drive, quarter)?;
        builder.sync(&mut [(&mut storage).into(), (&mut drive).into()])?;
        builder.wait(&mut drive, NS.checked_scale(480.0)?)?;
        builder.drive(&mut drive, quarter)?;
        builder.sync(&mut [
            (&mut storage).into(),
            (&mut drive).into(),
            (&mut readout).into(),
        ])?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        let measured = builder.readout(&mut readout, probe)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let flip = builder.square(NS.checked_scale(40.0)?, rate)?;
        builder.if_(measured, |builder, odd| {
            if odd {
                builder.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    }

    fn cat_round(target: &Target, scale: f64) -> Result<Scheduled> {
        let kernel = Kernel::new("parity_check", target, |builder| {
            record_cat_round(builder, scale)
        })?;
        Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
    }

    let base = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    let target = controller(&base, &device.rounds[0])?;
    let program = cat_round(&target, device.scale)?;
    let rows = single_round(&program, &target, &device.qudits)?;
    for q in &device.qudits {
        println!(
            "{}: T1 {} us, T2* {} us",
            q.label,
            q.t1_ns / 1000.0,
            q.t2_ns / 1000.0
        );
    }
    print_round(&program, device, &rows)?;
    // [/docs:cat_round]
    verify(&target, device, &device.rounds[0], &program, &rows)?;
    let storage = &device.qudits[0];

    // [docs:cat_budget]
    docs_snippets::region("cat_budget"); // docs:hide
    print_budget(device, &rows, target.clock_ghz());
    let ratio = budget(rows[1], &device.qudits[1], target.clock_ghz())
        .into_iter()
        .sum::<f64>()
        / budget(rows[0], storage, target.clock_ghz())
            .into_iter()
            .sum::<f64>();
    println!("A01 / C0: {ratio:.1}");
    // [/docs:cat_budget]

    // [docs:cat_feedback]
    docs_snippets::region("cat_feedback"); // docs:hide
    for scenario in &device.rounds[1..] {
        let target = controller(&base, scenario)?;
        let round = cat_round(&target, device.scale)?;
        let busy = single_round(&round, &target, &device.qudits)?;
        verify(&target, device, scenario, &round, &busy)?; // docs:hide
        let decay = budget(busy[0], storage, target.clock_ghz())[0];
        let duration = round.duration()?.as_nanoseconds();
        println!(
            "{} ns of feedback: {duration} ns, storage decay {decay:.2e}",
            scenario.feedback_ns
        );
    }
    // [/docs:cat_feedback]

    // [docs:cat_many]
    docs_snippets::region("cat_many"); // docs:hide
    let many = Kernel::new("parity_rounds", &target, |builder| {
        let storage = builder.qudit(0)?;
        let ancilla = builder.qudit(4)?;
        builder.drive_line(&storage)?;
        builder.drive_line(&ancilla)?;
        builder.readout_line(&ancilla)?;
        builder.repeat(0, 100, 1, |builder| record_cat_round(builder, device.scale))
    })?;
    let many = compile(&many, &CompileOptions::default())?.lower(&[])?;
    check_exposure(&many, &target, storage, &device.repeated, true)?;
    // [/docs:cat_many]

    // [docs:cat_idle]
    docs_snippets::region("cat_idle"); // docs:hide
    let idle_ns = rows[0].idle as f64 / target.clock_ghz();
    let held = hold(&target, storage.carrier, rows[0].idle)?;
    let beta = 2.0;
    let mut amplitudes = [1.0; 20];
    for level in 1..amplitudes.len() {
        amplitudes[level] = amplitudes[level - 1] * beta / (level as f64).sqrt();
    }
    let norm = amplitudes
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let initial = amplitudes.map(|value| Complex64::new(value / norm, 0.0));
    let result = simulate(
        &held,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[storage.carrier],
                level_counts: &[20],
                t1_ns: &[storage.t1_ns],
                t2_ns: &[storage.t2_ns],
                ..Default::default()
            },
            initial_state_vector: Some(&initial),
            ..Default::default()
        },
    )?;
    let mean = (0..20)
        .map(|level| level as f64 * result.density.probability(level).unwrap())
        .sum::<f64>();
    let lost = beta * beta - mean;
    let expected = beta * beta * budget(rows[0], storage, target.clock_ghz())[0];
    println!("idle {idle_ns} ns: n x exposure {expected:.4e}, simulated {lost:.4e}");
    // [/docs:cat_idle]
    assert!((lost - expected).abs() < 1e-6);
    assert!((lost - device.idle_simulation).abs() < 1e-9);
    Ok(())
}

fn main() -> Result {
    let reference: Reference = serde_json::from_str(include_str!("../targets/error_budget.json"))?;
    transmons(&reference.transmons)?;
    cats(&reference.cats)
}
