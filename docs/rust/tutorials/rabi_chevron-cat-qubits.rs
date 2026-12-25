// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{PI, TAU};

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, NS, Param, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, simulate, simulate_sweep},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_2.json"))?;
    let qudit = 4;
    let scale = TAU * 0.02;
    println!("A01 levels: 2");
    println!("π pulse at amplitude 1: {:.1} ns", PI / scale);
    let kernel = Kernel::new("chevron", &target, |kernel| {
        let carrier = kernel.qudit(qudit)?;
        let mut drive = kernel.drive_line(&carrier)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let detuning = Param::<f64>::new(1, "detuning_hz");
        kernel.shift_frequency(drive.tone(), &detuning)?;
        let wave = kernel.square(NS.checked_scale(25.0)?, &amplitude)?;
        kernel.drive(&mut drive, wave)
    })?;
    // [/docs:kernel]

    // [docs:grid]
    docs_snippets::region("grid"); // docs:hide
    let amplitudes: Vec<_> = (0..=16).map(|index| 0.125 * f64::from(index)).collect();
    let detunings_hz: Vec<_> = (-4..=4).map(|index| 10e6 * f64::from(index)).collect();
    let shape = [amplitudes.len(), detunings_hz.len()];
    let arguments = || {
        amplitudes.iter().flat_map(|&amplitude| {
            detunings_hz
                .iter()
                .map(move |&hz| [Argument::Float(amplitude), Argument::Float(hz)])
        })
    };
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[qudit],
            level_counts: &[2, 2, 2, 2, 2],
            t1_ns: &[0.0, 0.0, 0.0, 0.0, 50_000.0],
            t2_ns: &[0.0, 0.0, 0.0, 0.0, 30_000.0],
            drive_scale_rad_per_ns: &[1.0, 1.0, 1.0, 1.0, scale],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.025),
        ..SimOptions::default()
    };
    let grid = simulate_sweep(&compiled, &shape, arguments(), &options)?;
    println!(
        "members: {}, shape: {:?}",
        grid.members().len(),
        grid.shape()
    );
    // [/docs:grid]

    // [docs:populations]
    docs_snippets::region("populations"); // docs:hide
    let excited = grid.level_population(qudit, 1).unwrap();
    let width = shape[1];
    let rows: Vec<_> = excited.chunks_exact(width).collect();
    println!("{:?}", grid.shape());
    for row in rows.iter().step_by(4) {
        let displayed: Vec<_> = row.iter().map(|p| format!("{p:.2}")).collect();
        println!("{}", displayed.join(" "));
    }
    // [/docs:populations]

    // [docs:peak]
    docs_snippets::region("peak"); // docs:hide
    let on_resonance = width / 2;
    let (best, best_row) = rows
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left[on_resonance].total_cmp(&right[on_resonance]))
        .unwrap();
    let peak = best_row[on_resonance];
    println!("π amplitude {:.2}: P(1) {peak:.3}", amplitudes[best]);
    for (hz, p) in detunings_hz.iter().zip(*best_row) {
        println!("  {:+3.0} MHz: P(1) {p:.3}", hz / 1e6);
    }
    assert!(peak > 0.9);
    assert!(best_row[0] < 0.5 && best_row[width - 1] < 0.5);
    // [/docs:peak]

    // [docs:symmetry]
    docs_snippets::region("symmetry"); // docs:hide

    for row in rows {
        assert!(
            row.iter()
                .zip(row.iter().rev())
                .all(|(a, b)| (a - b).abs() <= 1e-9)
        );
    }
    // [/docs:symmetry]

    // [docs:member]
    docs_snippets::region("member"); // docs:hide
    let member = grid.get(&[best, 2]).unwrap();
    let scheduled = compiled.lower(&[
        Argument::Float(amplitudes[best]),
        Argument::Float(detunings_hz[2]),
    ])?;
    let alone = simulate(&scheduled, &options)?;
    let difference = (member.level_population(qudit, 1).unwrap()
        - alone.level_population(qudit, 1).unwrap())
    .abs();
    println!("qudits: {:?}, levels: {:?}", member.qudits, member.dims);
    println!("the member is the simulation alone: {}", difference < 1e-12);
    assert!(difference < 1e-12);
    // [/docs:member]

    Ok(())
}
