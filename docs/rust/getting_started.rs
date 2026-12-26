// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:hello_world]
use cudaq_pulse::{Argument, CompileOptions, EventKind, NS, Param, Target, compile, kernel};

#[kernel]
fn rabi() {
    let qubit = qudit(0)?;
    let mut control = drive_line(&qubit)?;
    let mut acquisition = readout_line(&qubit)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let pulse = gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
    drive(&mut control, pulse)?;
    // Start the readout after the drive pulse ends.
    sync(&mut control, &mut acquisition)?;
    readout(&mut acquisition, square(NS.checked_scale(300.0)?, 0.05)?)?;
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("hello_world"); // docs:hide
    let target = Target::from_json(include_str!("targets/transmon_surface17.json"))?;

    let program = compile(&rabi(&target)?, &CompileOptions::default())?;
    let scheduled = program.lower(&[Argument::Float(0.16)])?;

    let events = scheduled.events(10_000)?;
    println!(
        "length: {} ns",
        scheduled.duration_cycles()? as f64 / target.clock_ghz()
    );
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                line,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:8} line {line}  cycles {start} to {}", start + length);
        }
    }
    if std::env::var_os("CUDAQ_PULSE_DOCS_REGIONS").is_some() // docs:hide
        || std::env::args_os().any(|argument| argument == "--sweep")
    // docs:hide
    {
        // docs:hide
        sweep(&program)?; // docs:hide
    } // docs:hide
    Ok(())
}
// [/docs:hello_world]

fn sweep(program: &cudaq_pulse::CompiledKernel) -> Result<(), Box<dyn std::error::Error>> {
    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    use cudaq_pulse::{SimOptions, simulate_sweep, simulation::CpuProgramOptions};

    let amplitudes = [0.00, 0.08, 0.16, 0.24, 0.32];
    let sweep = simulate_sweep(
        program,
        &[amplitudes.len()],
        amplitudes.map(|amplitude| [Argument::Float(amplitude)]),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                anharmonicity_hz: &[-183_995_398.735_497_47],
                t1_ns: &[29_100.0],
                t2_ns: &[35_000.0],
                thermal_populations: &[0.021],
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let populations = sweep
        .level_population(0, 1)
        .ok_or("qudit 0 uses three levels")?;
    for (amplitude, p1) in amplitudes.into_iter().zip(populations) {
        println!("amplitude {amplitude:.2}: P(1) = {p1:.3}");
    }
    // [/docs:sweep]
    Ok(())
}
