// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, NS, Param, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, simulate, simulate_sweep},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let qudit = 0;

    let kernel = Kernel::new("chevron", &target, |kernel| {
        let carrier = kernel.qudit(qudit)?;
        let mut drive = kernel.drive_line(&carrier)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let detuning = Param::<f64>::new(1, "detuning_hz");
        kernel.shift_frequency(drive.tone(), &detuning)?;
        let wave = kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive, wave)
    })?;
    // [/docs:kernel]

    // [docs:grid]
    docs_snippets::region("grid"); // docs:hide
    let amplitudes: Vec<_> = (0..=16).map(|index| 0.02 * f64::from(index)).collect();
    let detunings_hz: Vec<_> = (-4..=4).map(|index| 5e6 * f64::from(index)).collect();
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
            level_counts: &[3],
            // D1 keeps the anharmonicity shift from its omitted neighbours.
            anharmonicity_hz: &[-183_995_398.735_497_47],
            t1_ns: &[29_100.0],
            t2_ns: &[35_000.0],
            thermal_populations: &[0.021],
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
    let two_level = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[2],
            ..options.program
        },
        ..options
    };
    let two = simulate_sweep(&compiled, &shape, arguments(), &two_level)?
        .level_population(qudit, 1)
        .unwrap();
    let row = &two[best * width..(best + 1) * width];
    let displayed: Vec<_> = row.iter().map(|p| format!("{p:.3}")).collect();
    println!("[{}]", displayed.join(" "));
    for row in two.chunks_exact(width) {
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

    // [docs:row]
    docs_snippets::region("row"); // docs:hide
    let one_row = detunings_hz
        .iter()
        .map(|&hz| [Argument::Float(amplitudes[best]), Argument::Float(hz)]);
    let row = simulate_sweep(&compiled, &[width], one_row, &options)?;
    println!("{:?} {:?}", grid.shape(), row.shape());
    assert_eq!(row.level_population(qudit, 1).unwrap(), *best_row);
    // [/docs:row]

    // [docs:shape_error]
    docs_snippets::region("shape_error"); // docs:hide
    let paired = amplitudes
        .iter()
        .zip(&detunings_hz)
        .map(|(&a, &hz)| [Argument::Float(a), Argument::Float(hz)]);
    let error = simulate_sweep(&compiled, &shape, paired, &options).unwrap_err();
    println!("{error}");
    // [/docs:shape_error]

    Ok(())
}
