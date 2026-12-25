// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, EventKind, IrLevel, Kernel, NS, Param, Target, compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate, simulate_sweep},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    println!("qudit: 0");
    println!(
        "dressed transition: {:.9} GHz",
        target.qudit_frequencies_hz()[0] / 1e9
    );
    println!("clock: {:.1} GHz", target.clock_ghz());
    // [/docs:target]

    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    let kernel = Kernel::new("rabi", &target, |kernel| {
        let qubit = kernel.qudit(0)?;
        let mut drive_line = kernel.drive_line(&qubit)?;
        let mut readout_line = kernel.readout_line(&qubit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive_line, pulse)?;
        // Start the readout after the drive pulse ends.
        kernel.sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        let envelope = kernel.square(NS.checked_scale(300.0)?, 0.05)?;
        kernel.readout(&mut readout_line, envelope)?;
        Ok(())
    })?;
    // [/docs:kernel]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[Argument::Float(0.16)])?;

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
    let mut initial_density = [Complex64::default(); 9];
    initial_density[0].real = 0.979;
    initial_density[4].real = 0.021;
    let model = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[-184.0e6],
        t1_ns: &[29_100.0],
        t2_ns: &[35_000.0],
        initial_density: &initial_density,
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
    let amplitudes: Vec<_> = (0..=40).map(|index| f64::from(index) / 100.0).collect();
    let arguments = amplitudes
        .iter()
        .map(|&amplitude| [Argument::Float(amplitude)]);
    let sweep = simulate_sweep(&compiled, &[amplitudes.len()], arguments, &options)?;
    let populations = sweep.level_population(0, 1).unwrap();
    println!(
        "members: {:?}, populations: {}",
        sweep.shape(),
        populations.len()
    );
    let (best, population) = populations
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .unwrap();
    println!("largest: {population:.3} at {:.2}", amplitudes[best]);
    // [/docs:sweep]

    // [docs:shots]
    docs_snippets::region("shots"); // docs:hide
    let options = SimOptions {
        program: model,
        shots_count: Some(1000),
        seed: Some(7),
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &options)?;
    let outcomes = result.records.as_ref().unwrap();
    println!("shape: ({}, {})", outcomes.len(), result.measurements.len());
    let ones = outcomes.iter().filter(|outcome| outcome[0] == 1).count();
    println!(
        "fraction that read 1: {:.3}",
        ones as f64 / outcomes.len() as f64
    );
    // [/docs:shots]

    // [docs:timeline]
    docs_snippets::region("timeline"); // docs:hide
    use cudaq_pulse::viz::Timeline;

    let timeline = Timeline::from_schedule(&scheduled, 10_000)?;
    let path = "rabi_schedule.svg";
    let path = std::env::temp_dir().join(format!("cudaq-pulse-{}-{path}", std::process::id())); // docs:hide
    timeline.save_schedule(&path, "Transmon Rabi schedule")?;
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
