// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{SQRT_2, TAU};

use cudaq_pulse::{
    BuildResult, LoopMode, NS, Schedule, Target, US, kernel, simulation::CpuProgramOptions,
    system::ResidualZZ,
};

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/three_atoms.json"))?;
    let data = [0, 1, 2];
    #[kernel]
    fn flip_all(carriers: &[i64]) -> BuildResult<()> {
        for &carrier in carriers {
            let qudit = qudit(carrier)?;
            let mut line = drive_line(&qudit)?;
            let flip = square(NS.checked_scale(250.0)?, 1.0)?;
            drive(&mut line, flip)?;
        }
        Ok(())
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile(&flip_all(&target, &data)?, Schedule::Alap, &[])?;
    print_drive_schedule(&program.events(10_000)?);
    // [/docs:schedule]

    // [docs:rydberg]
    docs_snippets::region("rydberg"); // docs:hide
    let c6_hz_um6 = 862.69e9;
    let pairs: [([i64; 2], f64); 3] = [([0, 1], 20.0), ([1, 2], 20.0), ([0, 2], 40.0)];
    let interactions = pairs.map(|(qudits, distance)| ResidualZZ {
        qudits,
        levels: Some([1, 1]),
        rate_hz: c6_hz_um6 / distance.powi(6),
    });
    let result = program.propagate_cpu(&CpuProgramOptions {
        modes: &data,
        level_counts: &[2; 3],
        drive_scale_rad_per_ns: &[TAU * 2.0e-3; 3],
        t1_ns: &[150_000.0; 3],
        t2_ns: &[4_000.0; 3],
        residual_zz: &interactions,
        steps: 1000,
        ..Default::default()
    })?;
    for mode in 0..data.len() {
        let rydberg: f64 = (0..result.dimension())
            .filter(|basis| basis & (1 << mode) != 0)
            .filter_map(|basis| result.probability(basis))
            .sum();
        println!("A{} Rydberg: {rydberg:.3}", mode + 1);
    }
    // [/docs:rydberg]

    // [docs:sync]
    docs_snippets::region("sync"); // docs:hide
    #[kernel]
    fn uneven() -> BuildResult<()> {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut first_drive = drive_line(&first)?;
        let mut second_drive = drive_line(&second)?;
        let mut first_readout = readout_line(&first)?;
        let mut second_readout = readout_line(&second)?;

        let flip = square(NS.checked_scale(250.0)?, 1.0)?;
        let image = square(US.checked_scale(10.0)?, 0.1)?;

        repeat(0..3, LoopMode::Expanded, {
            drive(&mut first_drive, flip)?;
        })?;
        drive(&mut second_drive, flip)?;

        // Both images start after the last pulse.
        sync(
            &mut first_drive,
            &mut second_drive,
            &mut first_readout,
            &mut second_readout,
        )?;
        readout(&mut first_readout, image)?;
        readout(&mut second_readout, image)?;
        Ok(())
    }
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    let uneven = uneven(&target)?;
    for policy in [Schedule::Alap, Schedule::Asap] {
        let program = compile(&uneven, policy, &[])?;
        let starts = drive_starts(&program, 1)?;
        println!(
            "{}: second atom's pulse at cycle {starts:?}",
            policy.as_str()
        );
    }
    // [/docs:policies]

    // [docs:blockade_system]
    docs_snippets::region("blockade_system"); // docs:hide
    use cudaq_pulse_examples::van_der_waals_blockade::{C6_HZ_UM6, RABI_HZ, pair_targets};

    let [near, far] = pair_targets()?;
    let radius = (C6_HZ_UM6 / RABI_HZ).powf(1.0 / 6.0);
    println!("blockade radius at {} MHz: {radius:.2} um", RABI_HZ / 1e6);
    // [/docs:blockade_system]

    // [docs:blockade]
    docs_snippets::region("blockade"); // docs:hide
    use cudaq_pulse_examples::van_der_waals_blockade::sample_pairs;

    for (distance, rate_hz, one, both) in sample_pairs([&near, &far])? {
        println!(
            "{distance:4.1} um (V = {:9.4} MHz): one excited {one:.3}, both {both:.4}",
            rate_hz / 1e6
        );
    }
    // [/docs:blockade]

    // [docs:collective_rate]
    docs_snippets::region("collective_rate"); // docs:hide
    use cudaq_pulse_examples::van_der_waals_blockade::collective_rate;

    let ratio = collective_rate(&near)?;
    println!("collective rate / one atom's rate: {ratio:.4} (sqrt(2) = {SQRT_2:.4})");
    // [/docs:collective_rate]
    Ok(())
}
