// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{PI, TAU};

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, Error, EventKind, Kernel, NS, Param, Scheduled, Target,
    builder::{CouplingPlacement, CouplingPump},
    compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, TwoPhotonCoupling, simulate},
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::Value;

fn print_schedule(program: &Scheduled) -> ExampleResult {
    for event in program.events(10_000)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                line,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind} on line {line} {start} {duration}");
        }
    }
    Ok(())
}

fn main() -> ExampleResult {
    // [docs:system]
    docs_snippets::region("system"); // docs:hide
    use cudaq_pulse_examples::storage_parity;

    let system = storage_parity::system()?;
    let target = system.target()?;
    let model = system.model();
    println!(
        "{:?}, levels {:?}",
        model.kind.ok_or("missing model")?,
        model.levels
    );
    // [/docs:system]

    // [docs:parity]
    docs_snippets::region("parity"); // docs:hide
    let probabilities = storage_parity::read_parity(&system, &target)?;
    for (name, probability) in storage_parity::PARITY_STATES.into_iter().zip(probabilities) {
        println!("{name}: the ancilla reads 1 with probability {probability:.3}");
    }
    // [/docs:parity]

    // [docs:phase]
    docs_snippets::region("phase"); // docs:hide
    for (turn, photons) in storage_parity::turn_storage_tone(&target)? {
        println!("turned by {turn:.3}: {photons:.4} photons");
    }
    // [/docs:phase]

    // [docs:controller]
    docs_snippets::region("controller"); // docs:hide
    let fixture: Value = serde_json::from_str(include_str!("../cat_target_guides.json"))?;
    let document = &fixture["controller_targets"]["cat"];
    let cat = Target::from_json(document.to_string())?;
    println!(
        "{} carriers at {} GHz",
        cat.carrier_count(),
        cat.clock_ghz()
    );
    // [/docs:controller]

    // [docs:flip_and_check]
    docs_snippets::region("flip_and_check"); // docs:hide
    let flip_and_check = Kernel::new("flip_and_check", &cat, |builder| {
        let buffer = builder.qudit(1)?;
        let mut buffer_drive = builder.drive_line(&buffer)?;
        let hold = builder.square(NS.checked_scale(720.0)?, 0.1)?;
        builder.drive(&mut buffer_drive, hold)?;
        let storage = builder.qudit(0)?;
        let drive = builder.drive_line(&storage)?;
        builder.shift_phase(drive.tone(), PI)?;
        storage_parity::parity_sequence(builder, 0, 2)
    })?;
    let program = compile(&flip_and_check, &CompileOptions::default())?.lower(&[])?;
    for (index, line) in program.detail()?.lines.iter().enumerate() {
        let qudit = line.qudit.ok_or("missing drive or readout qudit")?;
        println!("{index} {} {qudit}", line.role);
    }
    print_schedule(&program)?;
    // [/docs:flip_and_check]

    // [docs:amplitude_limit]
    docs_snippets::region("amplitude_limit"); // docs:hide
    let too_strong = Kernel::new("too_strong", &cat, |builder| {
        let buffer = builder.qudit(1)?;
        let mut line = builder.drive_line(&buffer)?;
        let pulse = builder.square(NS.checked_scale(200.0)?, 0.8)?;
        builder.drive(&mut line, pulse)
    })?;
    let result =
        compile(&too_strong, &CompileOptions::default()).and_then(|kernel| kernel.lower(&[]));
    match result {
        Err(CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        }) => {
            for violation in violations {
                println!("{violation}");
            }
        }
        Err(error) => return Err(error.into()),
        Ok(_) => return Err("the controller accepted a pulse above its amplitude limit".into()),
    }
    // [/docs:amplitude_limit]

    // [docs:pump]
    docs_snippets::region("pump"); // docs:hide
    let document = &fixture["controller_targets"]["pumped"];
    let pumped = Target::from_json(document.to_string())?;
    let controller = document["coupling_lines"][0]["controller"].as_i64();
    let placement = CouplingPlacement {
        controller,
        ..Default::default()
    };
    let [storage_hz, buffer_hz, ..] = pumped.qudit_frequencies_hz() else {
        return Err("missing pump carriers".into());
    };
    let hold_flip_hold = Kernel::new("hold_flip_hold", &pumped, |builder| {
        let storage = builder.qudit(0)?;
        let buffer = builder.qudit(1)?;
        let mut ds = builder.drive_line(&storage)?;
        let mut db = builder.drive_line(&buffer)?;
        let mut pump = builder.coupling_line_with_placement(&[storage, buffer], placement)?;
        let tone = builder.coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz: 2.0 * storage_hz - buffer_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pump_amplitude = Param::<f64>::new(0, "pump");
        let duration = NS.checked_scale(200.0)?;
        let pulse = builder.square(duration.clone(), pump_amplitude.expr())?;
        let hold = builder.square(duration, 0.1)?;
        for _ in 0..2 {
            builder.sync(&mut [(&mut ds).into(), (&mut db).into(), (&mut pump).into()])?;
            builder.drive_coupling_with_tone(&mut pump, pulse, tone)?;
            builder.drive(&mut db, hold)?;
            builder.shift_phase(ds.tone(), PI)?;
        }
        Ok(())
    })?;
    let held = compile(&hold_flip_hold, &CompileOptions::default())?;
    let program = held.lower(&[Argument::Float(0.4)])?;
    print_schedule(&program)?;
    // [/docs:pump]
    assert_eq!(program.duration_cycles()?, 800);

    // [docs:pump_voltage_limit]
    docs_snippets::region("pump_voltage_limit"); // docs:hide
    match held.lower(&[Argument::Float(0.8)]) {
        Err(CompileError::Native {
            error: Error::ControllerLimit { violations },
            ..
        }) => {
            println!("the program does not fit the control system:");
            for violation in violations {
                println!("  {violation}");
            }
        }
        Err(error) => return Err(error.into()),
        Ok(_) => return Err("the controller accepted a pump above its voltage limit".into()),
    }
    // [/docs:pump_voltage_limit]

    // [docs:pump_only]
    docs_snippets::region("pump_only"); // docs:hide
    let duration_ns = 200.0;
    let amplitude = 0.4;
    let pump_hz_per_amplitude = 2.0e6;
    let pump_only = Kernel::new("pump_only", &pumped, |builder| {
        let storage = builder.qudit(0)?;
        let buffer = builder.qudit(1)?;
        let mut pump = builder.coupling_line_with_placement(&[storage, buffer], placement)?;
        let tone = builder.coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz: 2.0 * storage_hz - buffer_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pulse = builder.square(NS.checked_scale(duration_ns)?, amplitude)?;
        builder.drive_coupling_with_tone(&mut pump, pulse, tone)
    })?;
    let program = compile(&pump_only, &CompileOptions::default())?.lower(&[])?;
    let dimension = 6 * 3;
    let mut pair = vec![Complex64::default(); dimension * dimension];
    pair[2 * (dimension + 1)].real = 1.0; // two storage photons, zero buffer photons
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 1],
                level_counts: &[6, 3],
                qudit_frequency_hz: pumped.qudit_frequencies_hz(),
                initial_density: &pair,
                two_photon_couplings: &[TwoPhotonCoupling {
                    storage: 0,
                    buffer: 1,
                    strength_hz: 0.0,
                    pump_hz_per_amplitude,
                }],
                ..Default::default()
            },
            dt_ns: Some(0.025),
            ..Default::default()
        },
    )?;
    let in_buffer: f64 = result
        .level_populations(1)
        .ok_or("missing buffer")?
        .iter()
        .enumerate()
        .map(|(photons, probability)| photons as f64 * probability)
        .sum();
    let expected = (TAU * pump_hz_per_amplitude * amplitude * 2_f64.sqrt() * duration_ns * 1e-9)
        .sin()
        .powi(2);
    assert!((in_buffer - expected).abs() < 1e-6);
    println!("buffer photons: {in_buffer:.4}, closed form {expected:.4}");
    // [/docs:pump_only]
    Ok(())
}
