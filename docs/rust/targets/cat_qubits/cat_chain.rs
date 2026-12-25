// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use cudaq_pulse::Target;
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

    // [docs:attribution]
    docs_snippets::region("attribution"); // docs:hide
    println!("{}", chain.attribution);
    // [/docs:attribution]
    Ok(())
}
