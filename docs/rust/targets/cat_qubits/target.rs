// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{PI, TAU};

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, CouplingPlacement, CouplingPump, Error,
    EventKind, LoopMode, NS, Param, Scheduled, Target, Time, compile, kernel,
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

// [docs:planned_gates]
struct CatGatePulses {
    duration: Time,
    pump_amplitude: f64,
    buffer_amplitude: f64,
    z_amplitude_per_rad: f64,
    pump_frequency_hz: f64,
    pump_placement: CouplingPlacement,
}

#[kernel]
fn rz(storage: i64, buffer: i64, pulses: &CatGatePulses) -> BuildResult<()> {
    let s = qudit(storage)?;
    let b = qudit(buffer)?;
    let mut ds = drive_line(&s)?;
    let mut db = drive_line(&b)?;
    let mut pump = coupling_line_with_placement(&[s, b], pulses.pump_placement)?;
    let pump_tone = coupling_tone(
        &pump,
        CouplingPump {
            frequency_hz: pulses.pump_frequency_hz,
            followers: [(storage, 2), (buffer, -1)],
        },
    )?;
    let theta = Param::<f64>::new(0, "theta");
    sync(&mut ds, &mut db, &mut pump)?;
    drive_coupling_with_tone(
        &mut pump,
        square(pulses.duration.clone(), pulses.pump_amplitude)?,
        pump_tone,
    )?;
    drive(
        &mut db,
        square(pulses.duration.clone(), pulses.buffer_amplitude)?,
    )?;
    drive(
        &mut ds,
        square(
            pulses.duration.clone(),
            theta.expr() * pulses.z_amplitude_per_rad,
        )?,
    )
}

#[kernel(helper)]
fn x(storage: i64) -> BuildResult<()> {
    let storage = qudit(storage)?;
    shift_phase(drive_line(&storage)?.tone(), PI)
}
// [/docs:planned_gates]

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
    #[kernel]
    fn flip_and_check() -> BuildResult<()> {
        let buffer = qudit(1)?;
        let mut buffer_drive = drive_line(&buffer)?;
        let hold = square(NS.checked_scale(720.0)?, 0.1)?;
        drive(&mut buffer_drive, hold)?;
        let storage = qudit(0)?;
        let storage_drive = drive_line(&storage)?;
        shift_phase(storage_drive.tone(), PI)?;
        inline(storage_parity::parity_sequence(0, 2))
    }
    let program = compile(&flip_and_check(&cat)?, &CompileOptions::default())?.lower(&[])?;
    for (index, line) in program.detail()?.lines.iter().enumerate() {
        let qudit = line.qudit.ok_or("missing drive or readout qudit")?;
        println!("{index} {} {qudit}", line.role);
    }
    print_schedule(&program)?;
    // [/docs:flip_and_check]

    // [docs:amplitude_limit]
    docs_snippets::region("amplitude_limit"); // docs:hide
    #[kernel]
    fn too_strong() -> BuildResult<()> {
        let buffer = qudit(1)?;
        let mut line = drive_line(&buffer)?;
        let pulse = square(NS.checked_scale(200.0)?, 0.8)?;
        drive(&mut line, pulse)
    }
    let result = compile(&too_strong(&cat)?, &CompileOptions::default())
        .and_then(|kernel| kernel.lower(&[]));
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
    let frequency_hz = 2.0 * storage_hz - buffer_hz;
    #[kernel]
    fn hold_flip_hold(placement: CouplingPlacement, frequency_hz: f64) -> BuildResult<()> {
        let storage = qudit(0)?;
        let buffer = qudit(1)?;
        let mut ds = drive_line(&storage)?;
        let mut db = drive_line(&buffer)?;
        let mut pump = coupling_line_with_placement(&[storage, buffer], placement)?;
        let tone = coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pump_amplitude = Param::<f64>::new(0, "pump");
        let duration = NS.checked_scale(200.0)?;
        let pulse = square(duration.clone(), pump_amplitude.expr())?;
        let hold = square(duration, 0.1)?;
        repeat(0..2, LoopMode::Expanded, {
            sync(&mut ds, &mut db, &mut pump)?;
            drive_coupling_with_tone(&mut pump, pulse, tone)?;
            drive(&mut db, hold)?;
            shift_phase(ds.tone(), PI)?;
        })
    }
    let held = compile(
        &hold_flip_hold(&pumped, placement, frequency_hz)?,
        &CompileOptions::default(),
    )?;
    let program = held.lower(&[Argument::Float(0.4)])?;
    print_schedule(&program)?;
    // [/docs:pump]
    assert_eq!(program.duration_cycles()?, 800);

    docs_snippets::region("planned_gates");
    let gate = rz(
        &pumped,
        0,
        1,
        &CatGatePulses {
            duration: NS.checked_scale(200.0)?,
            pump_amplitude: 0.4,
            buffer_amplitude: 0.1,
            z_amplitude_per_rad: 0.025,
            pump_frequency_hz: frequency_hz,
            pump_placement: placement,
        },
    )?;
    let rotation = compile(&gate, &CompileOptions::default())?.lower(&[Argument::Float(0.8)])?;
    let events = rotation.events(100)?;
    let drives: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                duration_cycles,
                ..
            } if kind == "drive" => Some((event.start_cycles, *duration_cycles)),
            _ => None,
        })
        .collect();
    assert_eq!(drives, [(Some(0), Some(400)); 3]);

    #[kernel]
    fn probe_x() -> BuildResult<()> {
        inline(x(0))?;
        let mut storage = drive_line(&qudit(0)?)?;
        drive(&mut storage, square(40, 0.1)?)
    }
    let probe = compile(&probe_x(&pumped)?, &CompileOptions::default())?.lower(&[])?;
    let detail = probe.detail()?;
    assert_eq!(detail.pulses.len(), 1);
    let phase = detail.pulses[0]
        .phase_rad
        .ok_or("missing logical X phase")?;
    assert!((phase.abs() - PI).abs() < 1e-12);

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
    #[kernel]
    fn pump_only(
        placement: CouplingPlacement,
        frequency_hz: f64,
        duration_ns: f64,
        amplitude: f64,
    ) -> BuildResult<()> {
        let storage = qudit(0)?;
        let buffer = qudit(1)?;
        let mut pump = coupling_line_with_placement(&[storage, buffer], placement)?;
        let tone = coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pulse = square(NS.checked_scale(duration_ns)?, amplitude)?;
        drive_coupling_with_tone(&mut pump, pulse, tone)
    }
    let program = compile(
        &pump_only(&pumped, placement, frequency_hz, duration_ns, amplitude)?,
        &CompileOptions::default(),
    )?
    .lower(&[])?;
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
