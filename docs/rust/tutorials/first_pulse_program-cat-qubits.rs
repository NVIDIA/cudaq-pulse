// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use cudaq_pulse::{
    Argument, CompileOptions, EventKind, IrLevel, Kernel, NS, Param, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, simulate, simulate_sweep},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_1.json"))?;
    println!("storage mode C0: qudit 0");
    println!(
        "drive frequency: {:.1} GHz",
        target.qudit_frequencies_hz()[0] / 1e9
    );
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]

    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let kernel = Kernel::new("displace", &target, |kernel| {
        let storage = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&storage)?;
        let mut readout_line = kernel.readout_line(&storage)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.square(NS.checked_scale(40.0)?, &amplitude)?;
        kernel.drive(&mut drive_line, pulse)?;
        // Start the readout after the drive pulse ends.
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let envelope = kernel.square(NS.checked_scale(200.0)?, 0.05)?;
        kernel.readout(&mut readout_line, envelope)?;
        Ok(())
    })?;
    // [/docs:kernel]

    // [docs:amplitude]
    docs_snippets::region("amplitude"); // docs:hide
    let scale = TAU * 0.02;
    let amplitude = 2.0 * 2.0 / (scale * 40.0);
    println!("scale {scale:.4} rad/ns, amplitude {amplitude:.4}");
    // [/docs:amplitude]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[Argument::Float(amplitude)])?;

    println!("clock: {:.1} GHz", target.clock_ghz());
    println!("{:8} {:>6} {:>6}", "kind", "start", "length");
    let events = scheduled.events(10_000)?;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:8} {start:>6} {length:>6}");
        }
    }
    // [/docs:schedule]

    // [docs:simulate]
    docs_snippets::region("simulate"); // docs:hide
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[20],
            anharmonicity_hz: &[-10_000.0],
            t1_ns: &[100_000.0],
            t2_ns: &[150_000.0],
            drive_scale_rad_per_ns: &[scale],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.1),
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &options)?;
    let levels = result.level_populations(0).unwrap();
    let mean_photons = |levels: &[f64]| -> f64 {
        levels
            .iter()
            .enumerate()
            .map(|(photons, population)| photons as f64 * population)
            .sum()
    };
    println!("levels simulated: {:?}", result.dims);
    for (photons, population) in levels.iter().take(8).enumerate() {
        println!("{photons} photons: {population:.3}");
    }
    println!("mean photon number: {:.3}", mean_photons(&levels));
    // [/docs:simulate]

    // [docs:displace_only]
    docs_snippets::region("displace_only"); // docs:hide
    let displace_only = Kernel::new("displace_only", &target, |kernel| {
        let storage = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&storage)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.square(NS.checked_scale(40.0)?, &amplitude)?;
        kernel.drive(&mut drive_line, pulse)
    })?;
    let drive_only = compile(&displace_only, &CompileOptions::default())?
        .lower(&[Argument::Float(amplitude)])?;
    let state = simulate(&drive_only, &options)?.density;
    let dimension = state.dimension();
    let mut beta_real = 0.0;
    let mut beta_imag = 0.0;
    for n in 1..dimension {
        let entry = state.density()[n * dimension + n - 1];
        beta_real += (n as f64).sqrt() * entry.real;
        beta_imag += (n as f64).sqrt() * entry.imaginary;
    }
    let purity: f64 = state
        .density()
        .iter()
        .map(|entry| entry.real.powi(2) + entry.imaginary.powi(2))
        .sum();
    println!("<a> = {:.3} {beta_imag:+.3}i", beta_real.abs());
    println!("purity: {purity:.6}");
    // [/docs:displace_only]

    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    let amplitudes: Vec<_> = (0..=15).map(|i| f64::from(i) / 10.0 * amplitude).collect();
    let arguments = amplitudes.iter().map(|&value| [Argument::Float(value)]);
    let sweep = simulate_sweep(&compiled, &[amplitudes.len()], arguments, &options)?;
    for (amplitude, member) in amplitudes.iter().zip(sweep.members()).step_by(5) {
        let mean = mean_photons(&member.level_populations(0).unwrap());
        println!("amplitude {amplitude:.3}: mean photon number {mean:.3}");
    }
    // [/docs:sweep]

    // [docs:shots]
    docs_snippets::region("shots"); // docs:hide
    let shots = SimOptions {
        shots_count: Some(1000),
        seed: Some(7),
        ..options
    };
    let sampled = simulate(&scheduled, &shots)?;
    let outcomes = sampled.records.as_ref().unwrap();
    let first_ten: Vec<_> = outcomes.iter().take(10).map(|row| row[0]).collect();
    let mean = outcomes.iter().map(|row| row[0] as f64).sum::<f64>() / outcomes.len() as f64;
    println!(
        "shape: ({}, {})",
        outcomes.len(),
        sampled.measurements.len()
    );
    println!("first ten shots: {first_ten:?}");
    println!("mean photon number of the shots: {mean:.3}");
    // [/docs:shots]

    // [docs:timeline]
    docs_snippets::region("timeline"); // docs:hide
    use cudaq_pulse::viz::Timeline;

    let timeline = Timeline::from_schedule(&scheduled, 10_000)?;
    let path = "displace_schedule.svg";
    let path = std::env::temp_dir().join(format!("cudaq-pulse-{}-{path}", std::process::id())); // docs:hide
    timeline.save_schedule(&path, "Storage displacement schedule")?;
    // [/docs:timeline]
    let svg = std::fs::read_to_string(&path)?;
    std::fs::remove_file(path)?;
    assert!(svg.starts_with("<svg"));
    assert_eq!(timeline.rows().len(), 2);
    assert_eq!(timeline.marks().len(), 2);

    // [docs:mlir]
    docs_snippets::region("mlir"); // docs:hide
    print!("{}", scheduled.mlir(IrLevel::Pulse)?);
    // [/docs:mlir]
    Ok(())
}
