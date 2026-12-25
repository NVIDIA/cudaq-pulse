// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use cudaq_pulse::{
    Argument, CompileOptions, EventKind, IrLevel, Kernel, NS, Param, Target, US, compile,
    simulation::{CpuProgramOptions, ReadoutAssignment, SimOptions, simulate, simulate_sweep},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/one_atom.json"))?;
    println!("atom: qudit 0");
    println!("drive offset: {:.0} Hz", target.qudit_frequencies_hz()[0]);
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]

    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let kernel = Kernel::new("rabi", &target, |kernel| {
        let atom = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&atom)?;
        let mut readout_line = kernel.readout_line(&atom)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.square(NS.checked_scale(250.0)?, &amplitude)?;
        kernel.drive(&mut drive_line, pulse)?;
        // Start the readout after the drive pulse ends.
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let envelope = kernel.square(US.checked_scale(10.0)?, 0.1)?;
        kernel.readout(&mut readout_line, envelope)?;
        Ok(())
    })?;
    // [/docs:kernel]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[Argument::Float(1.0)])?;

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
    let model = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        t1_ns: &[150_000.0],
        t2_ns: &[4_000.0],
        drive_scale_rad_per_ns: &[TAU * 2e-3],
        ..CpuProgramOptions::default()
    };
    let options = SimOptions {
        program: model,
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &options)?;
    for level in 0..result.density.dimension() {
        println!(
            "level {level}: {:.3}",
            result.density.probability(level).unwrap()
        );
    }
    // [/docs:simulate]

    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    let amplitudes: Vec<_> = (0..=20).map(|index| f64::from(index) / 10.0).collect();
    let arguments = amplitudes
        .iter()
        .map(|&amplitude| [Argument::Float(amplitude)]);
    let sweep = simulate_sweep(&compiled, &[amplitudes.len()], arguments, &options)?;
    let populations = sweep.level_population(0, 1).unwrap();
    for (amplitude, population) in amplitudes.iter().zip(&populations).step_by(5) {
        println!("amplitude {amplitude:.1}: Rydberg population {population:.3}");
    }
    // [/docs:sweep]

    // [docs:shots]
    docs_snippets::region("shots"); // docs:hide
    let shots = SimOptions {
        readout_assignments: &[ReadoutAssignment {
            qudit: 0,
            probabilities: &[&[0.99, 0.01], &[0.02, 0.98]],
        }],
        shots_count: Some(1000),
        seed: Some(7),
        ..options
    };
    let sampled = simulate(&scheduled, &shots)?;
    let outcomes = sampled.records.as_ref().unwrap();
    let ones = outcomes.iter().filter(|row| row[0] == 1).count();
    println!(
        "shape: ({}, {})",
        outcomes.len(),
        sampled.measurements.len()
    );
    println!(
        "fraction that read 1: {:.3}",
        ones as f64 / outcomes.len() as f64
    );
    // [/docs:shots]

    // [docs:timeline]
    docs_snippets::region("timeline"); // docs:hide
    use cudaq_pulse::viz::Timeline;

    let timeline = Timeline::from_schedule(&scheduled, 10_000)?;
    let path = "atom_rabi_schedule.svg";
    let path = std::env::temp_dir().join(format!("cudaq-pulse-{}-{path}", std::process::id())); // docs:hide
    timeline.save_schedule(&path, "Neutral-atom Rabi schedule")?;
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
