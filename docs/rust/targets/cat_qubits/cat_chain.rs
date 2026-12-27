// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::TAU, ops::Range};

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, CouplingPlacement, CouplingPump, Duration,
    Error, Expr, NS, Param, Schedule, SiteLineRole, Target, US, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, TwoPhotonCoupling, eliminated_cat_jump, simulate},
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

#[path = "../../../../examples/rust/cat/stabilized_cat_simulation.rs"]
mod stabilized_cat_simulation;
use stabilized_cat_simulation::{evolve_storage, hold_window};

#[derive(Deserialize)]
struct Fixture {
    chain: Chain,
}

#[derive(Deserialize)]
struct Chain {
    name: String,
    attribution: String,
    description: serde_json::Value,
    modes: Vec<Mode>,
    coupling: Coupling,
    buffers: Vec<usize>,
    dense_up_to: usize,
    residual_zz: Vec<ResidualZz>,
}

#[derive(Deserialize)]
struct Mode {
    label: String,
    levels: usize,
    t1_us: f64,
    anharmonicity_hz: Option<f64>,
}

#[derive(Deserialize)]
struct Coupling {
    qudits: [usize; 2],
    operator: String,
    rate_hz: f64,
}

#[derive(Deserialize)]
struct ResidualZz {
    qudits: [usize; 2],
    rate_hz: f64,
}

struct CatPhysics {
    levels: Vec<i64>,
    anharmonicity_hz: Vec<f64>,
    t1_ns: Vec<f64>,
    t2_ns: Vec<f64>,
    thermal_populations: Vec<f64>,
    drive_scale_rad_per_ns: Vec<f64>,
}

impl CatPhysics {
    fn from_system(system: &QuantumSystem) -> ExampleResult<Self> {
        let mut physics = Self {
            levels: Vec::new(),
            anharmonicity_hz: Vec::new(),
            t1_ns: Vec::new(),
            t2_ns: Vec::new(),
            thermal_populations: Vec::new(),
            drive_scale_rad_per_ns: Vec::new(),
        };
        for (&carrier, qudit) in system.qudits() {
            assert_eq!(carrier as usize, physics.levels.len());
            physics
                .levels
                .push(system.model().levels_of(carrier) as i64);
            physics
                .anharmonicity_hz
                .push(qudit.anharmonicity_hz.unwrap_or_default());
            physics
                .t1_ns
                .push(1000.0 * qudit.t1_us.as_f64().ok_or("missing scalar T1")?);
            physics
                .t2_ns
                .push(1000.0 * qudit.t2_star_us.as_f64().ok_or("missing scalar T2*")?);
            physics.thermal_populations.push(qudit.thermal_population);
            physics.drive_scale_rad_per_ns.push(
                qudit
                    .drive
                    .as_ref()
                    .and_then(|drive| drive.amplitude_scale_rad_per_ns)
                    .ok_or("missing drive scale")?,
            );
        }
        Ok(physics)
    }

    fn options<'a>(&'a self, target: &'a Target) -> CpuProgramOptions<'a> {
        let count = target.qudit_frequencies_hz().len();
        CpuProgramOptions {
            level_counts: &self.levels[..count],
            qudit_frequency_hz: target.qudit_frequencies_hz(),
            anharmonicity_hz: &self.anharmonicity_hz[..count],
            t1_ns: &self.t1_ns[..count],
            t2_ns: &self.t2_ns[..count],
            thermal_populations: &self.thermal_populations[..count],
            drive_scale_rad_per_ns: &self.drive_scale_rad_per_ns[..count],
            ..Default::default()
        }
    }
}

fn main() -> ExampleResult {
    // [docs:address]
    docs_snippets::region("address"); // docs:hide
    let target = Target::from_json(include_str!("../cat_chain_3.json"))?;
    let fixture: Fixture = serde_json::from_str(include_str!("../cat_target_guides.json"))?;
    let chain = fixture.chain;
    println!("{} {} GHz clock", chain.name, target.clock_ghz());
    for (&id, mode) in target.layout().iter().zip(&chain.modes) {
        let frequency = target.qudit_frequencies_hz()[id as usize];
        println!("{id}: {} at {} GHz", mode.label, frequency / 1e9);
    }
    // [/docs:address]
    assert_eq!(target.layout().len(), chain.modes.len());

    // [docs:model]
    docs_snippets::region("model"); // docs:hide
    let system = QuantumSystem::from_dict(&chain.description)?;
    let model = system.model().cat().ok_or("missing CatModel")?;
    println!("{model}");
    // [/docs:model]

    // [docs:exchange]
    docs_snippets::region("exchange"); // docs:hide
    let coupling = &chain.coupling;
    let [storage_id, buffer_id] = coupling.qudits;
    let storage = &chain.modes[storage_id];
    let buffer = &chain.modes[buffer_id];
    let g2_hz = coupling.rate_hz;
    let kappa_b_hz = 1e6 / (TAU * buffer.t1_us);
    let kappa_1_hz = 1e6 / (TAU * storage.t1_us);
    let kappa_2_hz = 4.0 * g2_hz.powi(2) / kappa_b_hz;
    println!("({storage_id}, {buffer_id}) {}", coupling.operator);
    println!("g2 at pump amplitude 1: {} MHz", g2_hz / 1e6);
    println!(
        "kappa_b: {:.2} MHz, kappa_2: {:.0} kHz",
        kappa_b_hz / 1e6,
        kappa_2_hz / 1e3
    );
    println!(
        "kappa_1: {:.2} kHz, kappa_1 / kappa_2: {:.4}",
        kappa_1_hz / 1e3,
        kappa_1_hz / kappa_2_hz
    );
    let kerr = storage.anharmonicity_hz.ok_or("missing storage Kerr")?;
    println!("storage Kerr: {} kHz", kerr / 1e3);
    // [/docs:exchange]

    // [docs:pump_tones]
    docs_snippets::region("pump_tones"); // docs:hide
    let frequency = target.qudit_frequencies_hz();
    for (cat, &buffer_id) in chain.buffers.iter().enumerate() {
        let storage_id = buffer_id - 1;
        let pump_hz = 2.0 * frequency[storage_id] - frequency[buffer_id];
        println!("cat {cat}: pump tone at {} GHz", pump_hz / 1e9);
    }
    // [/docs:pump_tones]

    // [docs:hold]
    docs_snippets::region("hold"); // docs:hide
    #[kernel(helper)]
    fn hold(
        [storage_id, buffer_id]: [i64; 2],
        pump_hz: f64,
        duration: Duration,
        [pump, buffer_drive]: [Expr; 2],
    ) -> BuildResult<()> {
        let storage = qudit(storage_id)?;
        let buffer = qudit(buffer_id)?;
        let mut storage_line = drive_line(&storage)?;
        let mut buffer_line = drive_line(&buffer)?;
        let mut pump_line = coupling_line(&[storage, buffer])?;
        let tone = coupling_tone(
            &pump_line,
            CouplingPump {
                frequency_hz: pump_hz,
                followers: [(storage_id, 2), (buffer_id, -1)],
            },
        )?;
        sync(&mut storage_line, &mut buffer_line, &mut pump_line)?;
        let pump_waveform = square(duration.clone(), pump)?;
        drive_coupling_with_tone(&mut pump_line, pump_waveform, tone)?;
        let buffer_waveform = square(duration, buffer_drive)?;
        drive(&mut buffer_line, buffer_waveform)
    }

    #[kernel]
    fn hold_one(pair: [i64; 2], pump_hz: f64) -> BuildResult<()> {
        let pump = Param::<f64>::new(0, "pump");
        let buffer_drive = Param::<f64>::new(1, "buffer_drive");
        let duration = Param::<i64>::new(2, "duration");
        inline(hold(
            pair,
            pump_hz,
            duration.expr().into(),
            [pump.expr(), buffer_drive.expr()],
        ))
    }

    let one = Target::from_json(include_str!("../cat_chain_1.json"))?;
    let physics = CatPhysics::from_system(&system)?;
    let one_physics = physics.options(&one);
    let pair = [0, 1];
    let [storage_id, buffer_id] = pair;
    let photons = model.photons()[&storage_id];
    let drive_scale = one_physics.drive_scale_rad_per_ns[buffer_id as usize];
    let drive_hz = drive_scale / 2.0 / TAU * 1e9;
    let buffer_amplitude = -photons * g2_hz / drive_hz;
    let pump_hz = 2.0 * one.qudit_frequencies_hz()[0] - one.qudit_frequencies_hz()[1];
    let kernel = hold_one(&one, pair, pump_hz)?;
    let duration = US.to_cycles(one.clock_ghz())?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[
        Argument::Float(1.0),
        Argument::Float(buffer_amplitude),
        Argument::Integer(duration),
    ])?;
    let held = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &pair,
                two_photon_couplings: &[TwoPhotonCoupling {
                    storage: storage_id,
                    buffer: buffer_id,
                    strength_hz: 0.0,
                    pump_hz_per_amplitude: g2_hz,
                }],
                ..one_physics
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    let state = held.cat_code_state(storage_id, photons)?;
    println!("buffer amplitude {buffer_amplitude:.1}");
    println!("leakage out of |+alpha>, |-alpha>: {:.4}", state.leakage);
    println!(
        "<+alpha| rho |-alpha>: {:.3}",
        state.density_matrix[0][1].real
    );
    // [/docs:hold]

    // [docs:eliminated]
    docs_snippets::region("eliminated"); // docs:hide
    let eliminated = evolve_storage(&one, &program, one_physics, pair, g2_hz)?;
    println!(
        "kappa_b / g2: {:.2}, 4 g2^2 / kappa_b^2: {:.3}",
        kappa_b_hz / g2_hz,
        kappa_2_hz / kappa_b_hz
    );
    let [storage_levels, buffer_levels] = held.dims.as_slice() else {
        return Err("expected a storage and a buffer".into());
    };
    let [eliminated_levels] = eliminated.dims.as_slice() else {
        return Err("expected only the storage".into());
    };
    let modeled_dims = format!("({storage_levels}, {buffer_levels})");
    let eliminated_dims = format!("({eliminated_levels},)");
    for (name, result, dims) in [
        ("modeled", &held, modeled_dims),
        ("eliminated", &eliminated, eliminated_dims),
    ] {
        let state = result.cat_code_state(storage_id, photons)?;
        println!(
            "{name}: levels {dims}, leakage {:.4}, coherence {:.3}",
            state.leakage, state.density_matrix[0][1].real
        );
    }
    // [/docs:eliminated]

    // [docs:slow_buffer]
    docs_snippets::region("slow_buffer"); // docs:hide
    let slow_t1_ns = 160.0;
    match eliminated_cat_jump(
        *storage_levels,
        g2_hz,
        buffer_amplitude * drive_scale / 2.0,
        slow_t1_ns,
    ) {
        Err(Error::InvalidSimulationInput(message)) => println!("{message}"),
        Err(error) => return Err(error.into()),
        Ok(_) => return Err("the approximation accepted a slow buffer".into()),
    }
    // [/docs:slow_buffer]

    // [docs:register_size]
    docs_snippets::region("register_size"); // docs:hide
    let with_buffers: usize = chain.modes.iter().map(|mode| mode.levels).product();
    let without: usize = chain
        .modes
        .iter()
        .enumerate()
        .filter(|(id, _)| !chain.buffers.contains(id))
        .map(|(_, mode)| mode.levels)
        .product();
    println!("cat_chain:3 with its buffers: {with_buffers} levels");
    println!(
        "cat_chain:3 without them: {without} levels, dense_up_to {}",
        chain.dense_up_to
    );
    // [/docs:register_size]

    // [docs:hold_both]
    docs_snippets::region("hold_both"); // docs:hide
    #[kernel]
    fn hold_both(pump_hz: [f64; 2], buffer_drive: f64) -> BuildResult<()> {
        let mut s0 = drive_line(&qudit(0)?)?;
        let mut s1 = drive_line(&qudit(2)?)?;
        sync(&mut s0, &mut s1)?;
        inline(hold(
            [0, 1],
            pump_hz[0],
            US.into(),
            [1.0.into(), buffer_drive.into()],
        ))?;
        inline(hold(
            [2, 3],
            pump_hz[1],
            US.into(),
            [1.0.into(), buffer_drive.into()],
        ))
    }

    let two = Target::from_json(include_str!("../cat_chain_2.json"))?;
    let two_physics = physics.options(&two);
    let pairs = [[0, 1], [2, 3]];
    let frequencies = two.qudit_frequencies_hz();
    let pump_hz = [
        2.0 * frequencies[0] - frequencies[1],
        2.0 * frequencies[2] - frequencies[3],
    ];
    let asap = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let both = compile(&hold_both(&two, pump_hz, buffer_amplitude)?, &asap)?.lower(&[])?;
    let first = evolve_storage(&two, &both, two_physics, pairs[0], g2_hz)?;
    let second = evolve_storage(&two, &both, two_physics, pairs[1], g2_hz)?;
    println!("levels ({}, {})", first.dims[0], second.dims[0]);
    for (storage, result) in [(0, first), (2, second)] {
        let state = result.cat_code_state(storage, model.photons()[&storage])?;
        println!(
            "C{}: leakage {:.4}, coherence {:.3}",
            storage / 2,
            state.leakage,
            state.density_matrix[0][1].real
        );
    }
    // [/docs:hold_both]

    // [docs:pump_fill]
    docs_snippets::region("pump_fill"); // docs:hide
    #[kernel]
    fn in_turn(
        pump_hz: [f64; 2],
        buffer_drive: f64,
        first_hold: i64,
        fill: Option<Range<i64>>,
    ) -> BuildResult<()> {
        let mut s0 = drive_line(&qudit(0)?)?;
        let mut s1 = drive_line(&qudit(2)?)?;
        inline(hold(
            [0, 1],
            pump_hz[0],
            first_hold.into(),
            [1.0.into(), buffer_drive.into()],
        ))?;
        inline(hold(
            [2, 3],
            pump_hz[1],
            first_hold.into(),
            [1.0.into(), buffer_drive.into()],
        ))?;
        sync(&mut s0, &mut s1)?;
        if let Some(window) = fill {
            wait(&mut s0, window.start - first_hold)?;
            inline(hold(
                [0, 1],
                pump_hz[0],
                (window.end - window.start).into(),
                [1.0.into(), buffer_drive.into()],
            ))?;
        }
        inline(hold(
            [2, 3],
            pump_hz[1],
            (2 * first_hold).into(),
            [1.0.into(), buffer_drive.into()],
        ))?;
        sync(&mut s0, &mut s1)
    }

    let first_hold = US.to_cycles(two.clock_ghz())?;
    let lower = |fill| -> ExampleResult<_> {
        Ok(compile(
            &in_turn(&two, pump_hz, buffer_amplitude, first_hold, fill)?,
            &asap,
        )?
        .lower(&[])?)
    };
    let left = lower(None)?;
    let threshold = NS.checked_scale(100.0)?.to_cycles(two.clock_ghz())?;
    let window = hold_window(&left, pairs[0], threshold)?;
    println!(
        "{} {} filled by explicit pump and buffer drive",
        window.start, window.end
    );
    let filled = lower(Some(window))?;
    for (name, program) in [("left alone", left), ("pump_fill", filled)] {
        let result = evolve_storage(&two, &program, two_physics, pairs[0], g2_hz)?;
        let state = result.cat_code_state(0, photons)?;
        println!(
            "C0 {name}: leakage {:.4}, coherence {:.3}",
            state.leakage, state.density_matrix[0][1].real
        );
    }
    // [/docs:pump_fill]

    // [docs:parity_checks]
    docs_snippets::region("parity_checks"); // docs:hide
    for entry in &chain.residual_zz {
        let [storage, ancilla] = entry.qudits;
        println!(
            "{} shifts {}: {} MHz per photon",
            chain.modes[storage].label,
            chain.modes[ancilla].label,
            entry.rate_hz / 1e6,
        );
    }
    let first_shift = chain
        .residual_zz
        .first()
        .ok_or("missing storage-ancilla shift")?;
    let chi_hz = first_shift.rate_hz;
    let ancilla = first_shift.qudits[1];
    println!("parity wait pi / chi: {} ns", 1e9 / (2.0 * chi_hz));
    println!(
        "{:.1} GHz readout of {}",
        target.readout_frequencies_hz()[ancilla] / 1e9,
        chain.modes[ancilla].label
    );
    // [/docs:parity_checks]

    // [docs:wired_limits]
    docs_snippets::region("wired_limits"); // docs:hide
    let wired = Target::from_json(include_str!("../cat_chain_1_wired.json"))?;
    let [storage_hz, buffer_hz] = wired.qudit_frequencies_hz() else {
        return Err("expected the storage and buffer frequencies".into());
    };
    #[kernel]
    fn hold_wired(storage_hz: f64, buffer_hz: f64) -> BuildResult<()> {
        let storage = qudit(0)?;
        let buffer = qudit(1)?;
        let mut storage_line = drive_line(&storage)?;
        let mut buffer_line = drive_line(&buffer)?;
        let mut pump_line = coupling_line_with_placement(
            &[storage, buffer],
            CouplingPlacement {
                controller: Some(0),
                ..Default::default()
            },
        )?;
        let pump_tone = coupling_tone(
            &pump_line,
            CouplingPump {
                frequency_hz: 2.0 * storage_hz - buffer_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pump = Param::<f64>::new(0, "pump");
        let buffer_drive = Param::<f64>::new(1, "buffer_drive");
        let duration = NS.checked_scale(400.0)?;
        let pump_waveform = square(duration.clone(), pump.expr())?;
        let buffer_waveform = square(duration, buffer_drive.expr())?;
        sync(&mut storage_line, &mut buffer_line, &mut pump_line)?;
        drive_coupling_with_tone(&mut pump_line, pump_waveform, pump_tone)?;
        drive(&mut buffer_line, buffer_waveform)
    }
    let held = compile(
        &hold_wired(&wired, *storage_hz, *buffer_hz)?,
        &CompileOptions::default(),
    )?;
    let buffer_amplitude = Argument::Float(-0.4);
    let program = held.lower(&[Argument::Float(0.5), buffer_amplitude])?;
    let coupling_qudits: Vec<_> = program
        .backend_tree()?
        .sites
        .lines
        .into_iter()
        .filter(|line| line.role == SiteLineRole::Coupling)
        .map(|line| line.carrier)
        .collect();
    let [Some(storage), Some(buffer)] = coupling_qudits.as_slice() else {
        return Err("expected one coupling line from the storage to the buffer".into());
    };
    for (index, line) in program.detail()?.lines.iter().enumerate() {
        match (line.role.as_str(), line.qudit) {
            ("drive", Some(qudit)) => println!("{index} drive ({qudit},)"),
            ("coupling", _) => println!("{index} coupling ({storage}, {buffer})"),
            _ => return Err("unexpected line in the cat hold".into()),
        }
    }
    match held.lower(&[Argument::Float(1.0), buffer_amplitude]) {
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
    // [/docs:wired_limits]

    // [docs:attribution]
    docs_snippets::region("attribution"); // docs:hide
    println!("{}", chain.attribution);
    // [/docs:attribution]
    Ok(())
}
