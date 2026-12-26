// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, Error, Kernel, NS, Param, SiteLineRole, Target,
    builder::{CouplingPlacement, CouplingPump},
    compile,
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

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
    println!("Storage and buffer by carrier: {:?}", model.cats());
    println!("Photons by storage: {:?}", model.photons());
    println!("Levels by carrier: {:?}", system.model().levels);
    println!("Dense simulation up to {} levels", model.dense_up_to());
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
    let hold = Kernel::new("hold", &wired, |builder| {
        let storage = builder.qudit(0)?;
        let buffer = builder.qudit(1)?;
        let mut storage_line = builder.drive_line(&storage)?;
        let mut buffer_line = builder.drive_line(&buffer)?;
        let mut pump_line = builder.coupling_line_with_placement(
            &[storage, buffer],
            CouplingPlacement {
                controller: Some(0),
                ..Default::default()
            },
        )?;
        let pump_tone = builder.coupling_tone(
            &pump_line,
            CouplingPump {
                frequency_hz: 2.0 * storage_hz - buffer_hz,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        let pump = Param::<f64>::new(0, "pump");
        let buffer_drive = Param::<f64>::new(1, "buffer_drive");
        let duration = NS.checked_scale(400.0)?;
        let pump_waveform = builder.square(duration.clone(), pump.expr())?;
        let buffer_waveform = builder.square(duration, buffer_drive.expr())?;
        builder.sync(&mut [
            (&mut storage_line).into(),
            (&mut buffer_line).into(),
            (&mut pump_line).into(),
        ])?;
        builder.drive_coupling_with_tone(&mut pump_line, pump_waveform, pump_tone)?;
        builder.drive(&mut buffer_line, buffer_waveform)
    })?;
    let held = compile(&hold, &CompileOptions::default())?;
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
