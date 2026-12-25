// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, f64::consts::TAU, time::Instant};

use cudaq_pulse::{
    CompileOptions, Gate, Kernel, NS, Scheduled, Target, US, compile,
    simulation::{
        CollapseEntry, CollapseOperator, CpuProgramOptions, SimOptions, SimulationResult, simulate,
    },
    system::ResidualZZ,
};
use serde::Deserialize;
use serde_json::Value;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const GPU_BYTES: u128 = 80_000_000_000;
const DEFAULT_STEP_NS: f64 = 0.05;
const C6_HZ_UM6: f64 = 862.69e9;
const ATOM_SPACING_UM: f64 = 3.0;

#[derive(Deserialize)]
struct Reference {
    transmons: Transmons,
    #[serde(rename = "cat-qubits")]
    cats: Cats,
    #[serde(rename = "neutral-atoms")]
    atoms: Atoms,
}

#[derive(Deserialize)]
struct Size {
    modes: Vec<i64>,
    names: Vec<String>,
    dims: Vec<i64>,
    duration: f64,
    steps: usize,
    step_ns: f64,
    branches: [usize; 3],
    timings: Vec<Simulation>,
}

#[derive(Deserialize)]
struct Simulation {
    dims: Vec<i64>,
    ground: f64,
}

#[derive(Deserialize)]
struct Transmons {
    size: Size,
    data: Vec<i64>,
    cz_ns: f64,
    physics: Vec<Vec<Transmon>>,
}

#[derive(Deserialize)]
struct Transmon {
    frequency_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    drive_scale: f64,
}

#[derive(Deserialize)]
struct Cats {
    size: Size,
    drive_scale: [f64; 2],
    thermal: [f64; 2],
    t1_ns: [f64; 2],
    t2_ns: [f64; 2],
    anharmonicity_hz: [f64; 2],
    pump: Pump,
}

#[derive(Deserialize)]
struct Pump {
    buffer_amplitude: f64,
    buffer_drive_scale: f64,
    buffer_t1_ns: f64,
    modes: [i64; 2],
    dims: [i64; 2],
    duration: f64,
    g2_hz: f64,
    eliminated: EliminatedBuffer,
}

#[derive(Deserialize)]
struct EliminatedBuffer {
    dims: Vec<usize>,
    ground: f64,
    coherence: [f64; 2],
}

#[derive(Deserialize)]
struct Atoms {
    size: Size,
    targets: Vec<Value>,
    benchmark_steps: [usize; 5],
    drive_scale: f64,
    t1_ns: f64,
    t2_ns: f64,
}

fn trace(program: &Scheduled, reference: &Size) -> Result {
    let detail = program.detail()?;
    let carriers: BTreeSet<_> = detail.lines.iter().filter_map(|line| line.qudit).collect();
    let expected: BTreeSet<_> = reference.modes.iter().copied().collect();
    assert_eq!(carriers, expected);
    assert_eq!(program.duration()?.as_nanoseconds(), reference.duration);
    Ok(())
}

fn dimension(dims: &[i64]) -> u128 {
    dims.iter().map(|&n| u128::try_from(n).unwrap()).product()
}

fn density_bytes(d: u128) -> u128 {
    16 * d * d
}

fn step_count(duration_ns: f64, step_ns: f64) -> usize {
    (duration_ns / step_ns).ceil() as usize
}

fn max_qudits(levels: u128) -> u32 {
    (1..30)
        .take_while(|&n| density_bytes(levels.pow(n)) <= GPU_BYTES)
        .last()
        .unwrap()
}

fn measure_time() -> bool {
    std::env::args().any(|value| value == "--measure")
}

fn report_timing(
    name: &str,
    scheduled: &Scheduled,
    options: &SimOptions<'_>,
    reference: &Simulation,
) -> Result {
    let started = Instant::now();
    let result = simulate(scheduled, options)?;
    let elapsed = started.elapsed();
    let d = dimension(&reference.dims) as usize;
    assert_eq!(result.density.dimension(), d);
    let ground = result.density.probability(0).unwrap();
    assert!(
        (ground - reference.ground).abs() < 1e-5,
        "{name}: P(ground) = {ground:.12}, Python {:.12}",
        reference.ground
    );
    if measure_time() {
        println!("{name}: {:.3} s", elapsed.as_secs_f64());
    } else {
        println!("{name}: evolved");
    }
    Ok(())
}

fn report_branches(n: usize, result: &SimulationResult, expected: usize) {
    assert_eq!(result.measurements.len(), n);
    assert_eq!(result.branches.len(), expected);
    let total = result
        .branches
        .iter()
        .map(|branch| branch.probability)
        .sum::<f64>();
    assert!((total - 1.0).abs() < 1e-8);
    println!("{n} readouts: {} branches", result.branches.len());
}

fn square_reads(
    target: &Target,
    carrier: i64,
    reads: usize,
    drive_ns: f64,
    amplitude: f64,
    readout_ns: f64,
    readout_amplitude: f64,
) -> Result<Scheduled> {
    let kernel = Kernel::new("repeated_reads", target, |builder| {
        let q = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&q)?;
        let mut readout = builder.readout_line(&q)?;
        let half = builder.square(NS.checked_scale(drive_ns)?, amplitude)?;
        let probe = builder.square(NS.checked_scale(readout_ns)?, readout_amplitude)?;
        for _ in 0..reads {
            builder.drive(&mut drive, half)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            builder.readout(&mut readout, probe)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        }
        Ok(())
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn transmon_drive(target: &Target, modes: &[i64], read: bool) -> Result<Scheduled> {
    let kernel = Kernel::new("drive_transmons", target, |builder| {
        for &q in modes {
            let q = builder.qudit(q)?;
            let mut drive = builder.drive_line(&q)?;
            let gate = if read { Gate::X90 } else { Gate::X };
            let pulse = drive.calibration(builder, gate, [0, 1])?;
            builder.drive_calibrated(&mut drive, pulse)?;
            if read {
                let mut readout = builder.readout_line(&q)?;
                let probe = readout.calibration(builder, [0, 1])?;
                builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
                builder.readout_calibrated(&mut readout, probe)?;
            }
        }
        Ok(())
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn transmon_options<'a>(
    modes: &'a [i64],
    levels: &'a [i64],
    physics: &'a [Transmon],
    columns: &'a [Vec<f64>; 6],
) -> CpuProgramOptions<'a> {
    assert_eq!(modes.len(), physics.len());
    CpuProgramOptions {
        modes,
        level_counts: levels,
        qudit_frequency_hz: &columns[0],
        anharmonicity_hz: &columns[1],
        t1_ns: &columns[2],
        t2_ns: &columns[3],
        thermal_populations: &columns[4],
        drive_scale_rad_per_ns: &columns[5],
        ..Default::default()
    }
}

fn columns(rows: &[Transmon]) -> [Vec<f64>; 6] {
    [
        rows.iter().map(|q| q.frequency_hz).collect(),
        rows.iter().map(|q| q.anharmonicity_hz).collect(),
        rows.iter().map(|q| q.t1_ns).collect(),
        rows.iter().map(|q| q.t2_ns).collect(),
        rows.iter().map(|q| q.thermal).collect(),
        rows.iter().map(|q| q.drive_scale).collect(),
    ]
}

fn transmons(reference: &Transmons) -> Result {
    // [docs:transmon_register]
    docs_snippets::region("transmon_register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let kernel = Kernel::new("z2_check", &target, |builder| {
        let z2 = builder.qudit(14)?;
        let mut drive = builder.drive_line(&z2)?;
        let mut readout = builder.readout_line(&z2)?;
        let mut data = reference
            .data
            .iter()
            .map(|&i| builder.qudit(i).and_then(|q| builder.drive_line(&q)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let half = drive.calibration(builder, Gate::X90, [0, 1])?;
        let probe = readout.calibration(builder, [0, 1])?;
        let slot = NS.checked_scale(reference.cz_ns)?;
        builder.drive_calibrated(&mut drive, half)?;
        for line in &mut data {
            builder.sync(&mut [(&mut drive).into(), (&mut *line).into()])?;
            builder.wait(&mut drive, slot.clone())?;
            builder.wait(&mut *line, slot.clone())?;
            builder.sync(&mut [(&mut drive).into(), (&mut *line).into()])?;
        }
        builder.drive_calibrated(&mut drive, half)?;
        for line in &mut data {
            let flip = line.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(line, flip)?;
        }
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.readout_calibrated(&mut readout, probe)?;
        Ok(())
    })?;
    let check = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    trace(&check, &reference.size)?;
    let d = dimension(&reference.size.dims);
    println!("{:?} {:?}", reference.size.names, reference.size.dims);
    println!("{d} dimensions, {} MB", density_bytes(d) as f64 / 1e6);
    // [/docs:transmon_register]

    // [docs:full_chip]
    docs_snippets::region("full_chip"); // docs:hide
    println!("{:.0} PB", density_bytes(3_u128.pow(17)) as f64 / 1e15);
    // [/docs:full_chip]

    // [docs:transmon_steps]
    docs_snippets::region("transmon_steps"); // docs:hide
    let ns = check.duration()?.as_nanoseconds();
    let steps = step_count(ns, DEFAULT_STEP_NS);
    assert_eq!(steps, reference.size.steps);
    println!("{ns:.1} ns: {steps} steps at {DEFAULT_STEP_NS} ns");
    // [/docs:transmon_steps]

    // [docs:transmon_branches]
    docs_snippets::region("transmon_branches"); // docs:hide
    for n in 1..=3 {
        let carriers: Vec<_> = (0..n as i64).collect();
        let read_all = transmon_drive(&target, &carriers, true)?;
        let physics = &reference.physics[n - 1];
        let state = columns(physics);
        let levels = vec![2; n];
        let result = simulate(
            &read_all,
            &SimOptions {
                program: transmon_options(&carriers, &levels, physics, &state),
                dt_ns: Some(DEFAULT_STEP_NS),
                ..Default::default()
            },
        )?;
        report_branches(n, &result, reference.size.branches[n - 1]);
    }
    // [/docs:transmon_branches]

    // [docs:transmon_timing]
    docs_snippets::region("transmon_timing"); // docs:hide
    for (levels, first) in [(2, 0), (3, 4)] {
        for n in 1..=4 {
            let carriers: Vec<_> = (0..n as i64).collect();
            let flips = transmon_drive(&target, &carriers, false)?;
            let dims = vec![levels; n];
            let physics = &reference.physics[n - 1];
            let state = columns(physics);
            assert_eq!(flips.duration()?.as_nanoseconds(), 40.0);
            report_timing(
                &format!("{n} qudits of {levels} levels, D = {}", dimension(&dims)),
                &flips,
                &SimOptions {
                    program: transmon_options(&carriers, &dims, physics, &state),
                    dt_ns: Some(DEFAULT_STEP_NS),
                    ..Default::default()
                },
                &reference.size.timings[first + n - 1],
            )?;
        }
    }
    // [/docs:transmon_timing]

    // [docs:transmon_gpu]
    docs_snippets::region("transmon_gpu"); // docs:hide
    for levels in [2, 3] {
        println!(
            "{levels} levels: up to {} qudits in 80 GB, the state alone",
            max_qudits(levels)
        );
    }
    // [/docs:transmon_gpu]

    // [docs:transmon_vector]
    docs_snippets::region("transmon_vector"); // docs:hide
    let chip_vector = 16 * 3_u128.pow(17);
    println!("{:.2} GB", chip_vector as f64 / 1e9);
    // [/docs:transmon_vector]
    Ok(())
}

fn cats(reference: &Cats) -> Result {
    // [docs:cat_register]
    docs_snippets::region("cat_register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    let quarter_rate = std::f64::consts::FRAC_PI_2 / 20.0 / reference.drive_scale[1];
    let check = Kernel::new("parity_check", &target, |builder| {
        let c0 = builder.qudit(0)?;
        let a01 = builder.qudit(4)?;
        let mut storage = builder.drive_line(&c0)?;
        let mut drive = builder.drive_line(&a01)?;
        let mut readout = builder.readout_line(&a01)?;
        let push = builder.square(NS.checked_scale(40.0)?, 0.05)?;
        let quarter = builder.square(NS.checked_scale(20.0)?, quarter_rate)?;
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
        builder.readout(&mut readout, probe)?;
        Ok(())
    })?;
    let check = compile(&check, &CompileOptions::default())?.lower(&[])?;
    trace(&check, &reference.size)?;
    let d = dimension(&reference.size.dims);
    println!("{:?} {:?}", reference.size.names, reference.size.dims);
    println!("{d} dimensions, {} MB", density_bytes(d) as f64 / 1e6);
    // [/docs:cat_register]

    // [docs:cat_buffer]
    docs_snippets::region("cat_buffer"); // docs:hide
    use cudaq_pulse::builder::CouplingPump;

    let [storage, buffer] = reference.pump.modes;
    let hold = Kernel::new("hold", &target, |builder| {
        let c0 = builder.qudit(storage)?;
        let b0 = builder.qudit(buffer)?;
        let mut c0_drive = builder.drive_line(&c0)?;
        let mut b0_drive = builder.drive_line(&b0)?;
        let mut pump = builder.coupling_line(&[c0, b0])?;
        let tone = builder.coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz: 2.0 * target.qudit_frequencies_hz()[storage as usize]
                    - target.qudit_frequencies_hz()[buffer as usize],
                followers: [(storage, 2), (buffer, -1)],
            },
        )?;
        builder.sync(&mut [
            (&mut c0_drive).into(),
            (&mut b0_drive).into(),
            (&mut pump).into(),
        ])?;
        let duration = NS.checked_scale(reference.pump.duration)?;
        let wave = builder.square(duration.clone(), 1.0)?;
        builder.drive_coupling_with_tone(&mut pump, wave, tone)?;
        let wave = builder.square(duration, reference.pump.buffer_amplitude)?;
        builder.drive(&mut b0_drive, wave)
    })?;
    let held = compile(&hold, &CompileOptions::default())?.lower(&[])?;
    let detail = held.detail()?;
    assert_eq!(held.duration()?.as_nanoseconds(), reference.pump.duration);
    assert!(detail.lines.iter().any(|line| line.role == "coupling"));
    assert!(
        detail
            .pulses
            .iter()
            .any(|pulse| pulse.qudit == Some(buffer))
    );
    println!("buffer modeled: [\"C0\", \"B0\"] {:?}", reference.pump.dims);
    // [/docs:cat_buffer]

    // [docs:cat_buffer_eliminated]
    docs_snippets::region("cat_buffer_eliminated"); // docs:hide
    let pump = &reference.pump;
    let storage_levels = pump.dims[0];
    let g2 = TAU * pump.g2_hz * 1e-9;
    let drive = pump.buffer_amplitude * pump.buffer_drive_scale / 2.0;
    let scale = 2.0 * pump.buffer_t1_ns.sqrt();
    // The resonant, constant hold gives one jump proportional to g2*a^2 + drive*I.
    let mut jump: Vec<_> = (0..storage_levels)
        .map(|n| CollapseEntry {
            row: n,
            column: n,
            amplitude: scale * drive,
        })
        .collect();
    jump.extend((2..storage_levels).map(|n| CollapseEntry {
        row: n - 2,
        column: n,
        amplitude: scale * g2 * ((n * (n - 1)) as f64).sqrt(),
    }));

    let hold_storage = Kernel::new("hold_storage", &target, |builder| {
        let c0 = builder.qudit(storage)?;
        let mut line = builder.drive_line(&c0)?;
        builder.wait(&mut line, NS.checked_scale(pump.duration)?)
    })?;
    let reduced = compile(&hold_storage, &CompileOptions::default())?.lower(&[])?;
    let eliminated = simulate(
        &reduced,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[storage],
                level_counts: &[storage_levels],
                anharmonicity_hz: &[reference.anharmonicity_hz[0]],
                t1_ns: &[reference.t1_ns[0]],
                t2_ns: &[reference.t2_ns[0]],
                thermal_populations: &[reference.thermal[0]],
                collapse_operators: &[CollapseOperator {
                    carrier: storage,
                    entries: &jump,
                }],
                ..Default::default()
            },
            dt_ns: Some(DEFAULT_STEP_NS),
            ..Default::default()
        },
    )?;
    println!("buffer eliminated: {:?}", eliminated.dims);
    // [/docs:cat_buffer_eliminated]
    assert_eq!(eliminated.dims, pump.eliminated.dims);
    let ground = eliminated.level_population(storage, 0).unwrap();
    let coherence = eliminated.density.density()[2];
    let [want_real, want_imag] = pump.eliminated.coherence;
    assert!((ground - pump.eliminated.ground).abs() < 1e-6);
    assert!((coherence.real - want_real).hypot(coherence.imaginary - want_imag) < 1e-6);

    // [docs:cat_steps]
    docs_snippets::region("cat_steps"); // docs:hide
    let ns = check.duration()?.as_nanoseconds();
    let steps = step_count(ns, DEFAULT_STEP_NS);
    assert_eq!(steps, reference.size.steps);
    println!("{ns:.1} ns: {steps} steps at {DEFAULT_STEP_NS} ns");
    // [/docs:cat_steps]

    // [docs:cat_branches]
    docs_snippets::region("cat_branches"); // docs:hide
    for n in 1..=3 {
        let reads = square_reads(&target, 4, n, 20.0, quarter_rate, 200.0, 0.05)?;
        let result = simulate(
            &reads,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[4],
                    level_counts: &[2; 5],
                    t1_ns: &[0.0, 0.0, 0.0, 0.0, reference.t1_ns[1]],
                    t2_ns: &[0.0, 0.0, 0.0, 0.0, reference.t2_ns[1]],
                    thermal_populations: &[0.0, 0.0, 0.0, 0.0, reference.thermal[1]],
                    drive_scale_rad_per_ns: &[0.0, 0.0, 0.0, 0.0, reference.drive_scale[1]],
                    ..Default::default()
                },
                dt_ns: Some(DEFAULT_STEP_NS),
                ..Default::default()
            },
        )?;
        report_branches(n, &result, reference.size.branches[n - 1]);
    }
    // [/docs:cat_branches]

    // [docs:cat_timing]
    docs_snippets::region("cat_timing"); // docs:hide
    let displace = Kernel::new("displace", &target, |builder| {
        let c0 = builder.qudit(0)?;
        let mut drive = builder.drive_line(&c0)?;
        let push = builder.square(NS.checked_scale(40.0)?, 0.4)?;
        builder.drive(&mut drive, push)?;
        builder.wait(&mut drive, NS.checked_scale(250.0)?)
    })?;
    let displaced = compile(&displace, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(displaced.duration()?.as_nanoseconds(), 290.0);
    for (levels, expected) in [10, 20, 40, 80].into_iter().zip(&reference.size.timings) {
        report_timing(
            &format!("{levels} levels"),
            &displaced,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[levels],
                    anharmonicity_hz: &[reference.anharmonicity_hz[0]],
                    t1_ns: &[reference.t1_ns[0]],
                    t2_ns: &[reference.t2_ns[0]],
                    thermal_populations: &[reference.thermal[0]],
                    drive_scale_rad_per_ns: &[reference.drive_scale[0]],
                    ..Default::default()
                },
                dt_ns: Some(DEFAULT_STEP_NS),
                ..Default::default()
            },
            expected,
        )?;
    }
    // [/docs:cat_timing]

    // [docs:cat_gpu]
    docs_snippets::region("cat_gpu"); // docs:hide
    let most = (2..100_000)
        .take_while(|&n| density_bytes(2 * n) <= GPU_BYTES)
        .last()
        .unwrap();
    println!("a storage mode of up to {most} levels with its ancilla in 80 GB");
    // [/docs:cat_gpu]

    // [docs:cat_vector]
    docs_snippets::region("cat_vector"); // docs:hide
    println!("{} bytes", 16 * d);
    // [/docs:cat_vector]
    Ok(())
}

fn pair_shifts(count: usize) -> Vec<ResidualZZ> {
    (0..count)
        .flat_map(|a| {
            (a + 1..count).map(move |b| ResidualZZ {
                qudits: [a as i64, b as i64],
                levels: Some([1, 1]),
                rate_hz: C6_HZ_UM6 / (ATOM_SPACING_UM * (b - a) as f64).powi(6),
            })
        })
        .collect()
}

fn atom_step(shifts: &[ResidualZZ], clock_ghz: f64) -> f64 {
    let total_hz = shifts.iter().map(|term| term.rate_hz).sum::<f64>();
    let step = if total_hz == 0.0 {
        DEFAULT_STEP_NS
    } else {
        DEFAULT_STEP_NS.min(1e9 / (20.0 * total_hz))
    };
    let cycle = 1.0 / clock_ghz;
    cycle / (cycle / step - 1e-9).ceil()
}

fn atoms(reference: &Atoms) -> Result {
    // [docs:atom_register]
    docs_snippets::region("atom_register"); // docs:hide
    let target = Target::from_json(reference.targets[1].to_string())?;
    let check = Kernel::new("atom_pair", &target, |builder| {
        let a = builder.qudit(0)?;
        let b = builder.qudit(1)?;
        let mut da = builder.drive_line(&a)?;
        let mut db = builder.drive_line(&b)?;
        let mut ra = builder.readout_line(&a)?;
        let mut rb = builder.readout_line(&b)?;
        let flip = builder.square(NS.checked_scale(250.0)?, 1.0)?;
        builder.drive(&mut da, flip)?;
        builder.drive(&mut db, flip)?;
        builder.sync(&mut [
            (&mut da).into(),
            (&mut db).into(),
            (&mut ra).into(),
            (&mut rb).into(),
        ])?;
        let image = builder.square(US.checked_scale(10.0)?, 0.1)?;
        builder.readout(&mut ra, image)?;
        builder.readout(&mut rb, image)?;
        Ok(())
    })?;
    let check = compile(&check, &CompileOptions::default())?.lower(&[])?;
    trace(&check, &reference.size)?;
    let d = dimension(&reference.size.dims);
    println!("{:?} {:?}", reference.size.names, reference.size.dims);
    println!("{d} dimensions, {} bytes", density_bytes(d));
    // [/docs:atom_register]

    // [docs:atom_steps]
    docs_snippets::region("atom_steps"); // docs:hide
    let shifts = pair_shifts(reference.size.modes.len());
    let step = atom_step(&shifts, target.clock_ghz());
    let duration = check.duration()?.as_nanoseconds();
    let steps = step_count(duration, step);
    assert_eq!(steps, reference.size.steps);
    assert!((step - reference.size.step_ns).abs() < 1e-12);
    println!("{duration} ns at {step:.4} ns a step: {steps} steps");
    // [/docs:atom_steps]

    // [docs:atom_branches]
    docs_snippets::region("atom_branches"); // docs:hide
    let one = Target::from_json(reference.targets[0].to_string())?;
    for n in 1..=3 {
        let reads = square_reads(&one, 0, n, 125.0, 1.0, 10_000.0, 0.1)?;
        let result = simulate(
            &reads,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    t1_ns: &[reference.t1_ns],
                    t2_ns: &[reference.t2_ns],
                    drive_scale_rad_per_ns: &[reference.drive_scale],
                    ..Default::default()
                },
                dt_ns: Some(DEFAULT_STEP_NS),
                ..Default::default()
            },
        )?;
        report_branches(n, &result, reference.size.branches[n - 1]);
    }
    // [/docs:atom_branches]

    // [docs:atom_timing]
    docs_snippets::region("atom_timing"); // docs:hide
    for (i, row) in reference.targets.iter().enumerate() {
        let count = i + 1;
        let target = Target::from_json(row.to_string())?;
        let carriers: Vec<_> = (0..count as i64).collect();
        let drives = Kernel::new("drive_row", &target, |builder| {
            let flip = builder.square(NS.checked_scale(250.0)?, 1.0)?;
            for &carrier in &carriers {
                let q = builder.qudit(carrier)?;
                let mut drive = builder.drive_line(&q)?;
                builder.drive(&mut drive, flip)?;
            }
            Ok(())
        })?;
        let driven = compile(&drives, &CompileOptions::default())?.lower(&[])?;
        let shifts = pair_shifts(count);
        let step = atom_step(&shifts, target.clock_ghz());
        let steps = step_count(driven.duration()?.as_nanoseconds(), step);
        assert_eq!(
            steps,
            reference.benchmark_steps[i],
            "duration {} step {step} clock {}",
            driven.duration()?.as_nanoseconds(),
            target.clock_ghz()
        );
        report_timing(
            &format!("{count} atoms, D = {}, {steps} steps", 1 << count),
            &driven,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &carriers,
                    level_counts: &vec![2; count],
                    t1_ns: &vec![reference.t1_ns; count],
                    t2_ns: &vec![reference.t2_ns; count],
                    drive_scale_rad_per_ns: &vec![reference.drive_scale; count],
                    residual_zz: &shifts,
                    ..Default::default()
                },
                dt_ns: Some(step),
                ..Default::default()
            },
            &reference.size.timings[i],
        )?;
    }
    // [/docs:atom_timing]

    // [docs:atom_gpu_refusal]
    docs_snippets::region("atom_gpu_refusal"); // docs:hide
    let error = check.check_gpu_support().unwrap_err();
    println!("{error}");
    // [/docs:atom_gpu_refusal]

    // [docs:atom_vector]
    docs_snippets::region("atom_vector"); // docs:hide
    println!("{:.2} MB", (16 * 2_u128.pow(20)) as f64 / 1e6);
    // [/docs:atom_vector]
    Ok(())
}

fn main() -> Result {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/simulation_size.json"))?;
    transmons(&reference.transmons)?;
    cats(&reference.cats)?;
    atoms(&reference.atoms)
}
