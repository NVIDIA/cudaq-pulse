// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{PI, SQRT_2, TAU};

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, EventKind, NS, Qudit, SimOptions, Target, US, compile,
    kernel, simulate,
    simulation::{CpuProgramOptions, ReadoutAssignment},
    system::{QuantumSystem, ResidualZZ},
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Fixture {
    attribution: String,
    grid: Value,
    pair: Value,
}

fn main() -> ExampleResult {
    // [docs:row]
    docs_snippets::region("row"); // docs:hide
    let fixture: Fixture = serde_json::from_str(include_str!("../neutral_atom_guides.json"))?;
    let input = serde_json::from_str(include_str!(
        "../../../../tests/parity/systems/neutral-atom.json"
    ))?;
    let system = QuantumSystem::from_dict(&input)?;
    println!("{} {} GHz clock", system.name(), system.clock_ghz());
    for atom in system.qudits().values() {
        let site = atom.site.ok_or("missing site")? as usize;
        let position = &system.sites()[site];
        let (x, y) = (position[0], position[1]);
        println!("{}: site {site} at ({x}, {y}) um", atom.label);
    }
    // [/docs:row]

    // [docs:grid]
    docs_snippets::region("grid"); // docs:hide
    let _grid = Target::from_json(fixture.grid.to_string())?;
    let grid_sites: Vec<[f64; 2]> = serde_json::from_value(fixture.grid["sites"].clone())?;
    println!("{grid_sites:?}");
    // [/docs:grid]

    // [docs:interaction]
    docs_snippets::region("interaction"); // docs:hide
    let laser = system
        .qudit(0)
        .and_then(|atom| atom.drive.as_ref())
        .ok_or("missing laser")?;
    let scale = laser
        .amplitude_scale_rad_per_ns
        .ok_or("missing drive scale")?;
    let rabi_hz = scale / TAU * 1e9;
    let model = system
        .model()
        .neutral_atom()
        .ok_or("missing neutral-atom model")?;
    println!("{model}");
    println!("Rabi rate at amplitude 1: {} MHz", rabi_hz / 1e6);
    println!(
        "blockade radius: {:.2} um",
        model.blockade_radius_um(rabi_hz)?
    );
    for distance in [5.0, 5.0 * SQRT_2, 10.0] {
        println!(
            "{distance:.2} um apart: {:.3} MHz",
            model.interaction_hz(distance)? / 1e6
        );
    }
    // [/docs:interaction]

    // [docs:coherence]
    docs_snippets::region("coherence"); // docs:hide
    let atom = system.qudit(0).ok_or("missing atom")?;
    let t1_us = atom.t1_us.as_f64().ok_or("missing T1")?;
    let t2_star_us = atom.t2_star_us.as_f64().ok_or("missing T2*")?;
    let camera = atom.fluorescence_readout.ok_or("missing camera")?;
    println!("Rydberg lifetime T1: {t1_us} us");
    println!("ground-Rydberg T2*: {t2_star_us} us");
    println!(
        "imaging errors P(0|1) = {}, P(1|0) = {}",
        camera.error_1to0, camera.error_0to1
    );
    // [/docs:coherence]

    // [docs:flip_and_image]
    docs_snippets::region("flip_and_image"); // docs:hide
    let row = system.target()?;
    let a2 = system
        .qudits()
        .values()
        .find(|atom| atom.label == "A2")
        .ok_or("missing A2")?
        .index;
    #[kernel(helper)]
    fn excite_atom(carrier: i64) -> BuildResult<(Qudit, DriveLine)> {
        let atom = qudit(carrier)?;
        let mut drive = drive_line(&atom)?;
        let flip = square(NS.checked_scale(250.0)?, 1.0)?;
        drive(&mut drive, flip)?;
        Ok((atom, drive))
    }

    #[kernel]
    fn flip(carrier: i64) -> BuildResult<()> {
        inline(excite_atom(carrier))?;
        Ok(())
    }

    #[kernel]
    fn flip_and_image(carrier: i64) -> BuildResult<()> {
        let (atom, mut drive) = inline(excite_atom(carrier))?;
        let mut readout_line = readout_line(&atom)?;
        sync(&mut drive, &mut readout_line)?;
        let pulse = square(US.checked_scale(10.0)?, 0.1)?;
        readout(&mut readout_line, pulse)?;
        Ok(())
    }
    let flip = compile(&flip(&row, a2)?, &CompileOptions::default())?.lower(&[])?;
    let image = compile(&flip_and_image(&row, a2)?, &CompileOptions::default())?.lower(&[])?;
    for event in image.events(100)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind} {start} {duration}");
        }
    }
    let count = row.carrier_count();
    let levels = vec![2; count];
    let t1 = vec![1_000.0 * t1_us; count];
    let t2 = vec![1_000.0 * t2_star_us; count];
    let scales = vec![scale; count];
    let physics = CpuProgramOptions {
        modes: &[a2],
        level_counts: &levels,
        t1_ns: &t1,
        t2_ns: &t2,
        drive_scale_rad_per_ns: &scales,
        ..Default::default()
    };
    let options = SimOptions {
        program: physics,
        dt_ns: Some(0.5),
        ..Default::default()
    };
    let after_pulse = simulate(&flip, &options)?
        .level_population(a2, 1)
        .ok_or("missing A2 population")?;
    let after_image = simulate(&image, &options)?
        .level_population(a2, 1)
        .ok_or("missing A2 population")?;
    let decayed = after_pulse * (-10.0 / t1_us).exp();
    println!("P(1) after the pulse: {after_pulse:.3}");
    println!("P(1) after the image: {after_image:.3}");
    println!("{after_pulse:.3} x exp(-10 us / T1) = {decayed:.3}");
    // [/docs:flip_and_image]
    assert!((after_image - decayed).abs() < 1e-9);

    // [docs:shots]
    docs_snippets::region("shots"); // docs:hide
    let assignment = [ReadoutAssignment {
        qudit: a2,
        probabilities: &[
            &[1.0 - camera.error_0to1, camera.error_0to1],
            &[camera.error_1to0, 1.0 - camera.error_1to0],
        ],
    }];
    for (mode, assignments) in [("ideal", &[][..]), ("model", &assignment[..])] {
        let samples = simulate(
            &image,
            &SimOptions {
                shots_count: Some(4000),
                seed: Some(7),
                readout_assignments: assignments,
                ..options
            },
        )?;
        let records = samples.records.ok_or("missing shots")?;
        let ones = records.iter().filter(|row| row.as_slice() == [1]).count();
        let fraction = ones as f64 / records.len() as f64;
        println!("readout=\"{mode}\": {fraction:.3} of the shots read 1");
    }
    // [/docs:shots]

    // [docs:global_laser]
    docs_snippets::region("global_laser"); // docs:hide
    let pair = Target::from_json(fixture.pair.to_string())?;
    let sites: Vec<[f64; 2]> = serde_json::from_value(fixture.pair["sites"].clone())?;
    let x = sites[0][0] - sites[1][0];
    let y = sites[0][1] - sites[1][1];
    let interaction = [ResidualZZ {
        qudits: [0, 1],
        rate_hz: model.interaction_hz(x.hypot(y))?,
        levels: Some([1, 1]),
    }];
    let collective_pi_ns = (PI / (SQRT_2 * scale)).round();
    #[kernel]
    fn global_laser(collective_pi_ns: f64) -> BuildResult<()> {
        let atoms = [qudit(0)?, qudit(1)?];
        let mut laser = broadcast_drive_line(&atoms)?;
        let pulse = square(NS.checked_scale(collective_pi_ns)?, 1.0)?;
        drive(&mut laser, pulse)
    }
    let scheduled = compile(
        &global_laser(&pair, collective_pi_ns)?,
        &CompileOptions::default(),
    )?
    .lower(&[])?;
    let result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 1],
                residual_zz: &interaction,
                ..physics
            },
            ..options
        },
    )?;
    let p = |level| {
        result
            .density
            .probability(level)
            .expect("two-atom basis state")
    };
    let one = p(1) + p(2);
    let both = p(3);
    println!("{collective_pi_ns} ns: one excited {one:.3}, both {both:.4}");
    // [/docs:global_laser]

    // [docs:attribution]
    docs_snippets::region("attribution"); // docs:hide
    println!("{}", fixture.attribution);
    // [/docs:attribution]
    Ok(())
}
