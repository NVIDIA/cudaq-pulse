// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use cudaq_pulse::{
    BuildResult, CompileOptions, Kernel, KernelBuilder, NS, Param, Target,
    compile as compile_kernel,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::ResidualZZ,
};

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:target]
    docs_snippets::region("target"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_3.json"))?;
    let storages = [0, 2, 4];
    println!("storage carrier IDs: {storages:?}");
    // [/docs:target]

    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let amplitude = Param::<f64>::new(0, "amplitude");
    let scale = TAU * 20e-3;
    let call_amplitude = 2.0 / (scale * 20.0);
    let displace = |builder: &mut KernelBuilder<'_>, carrier| -> BuildResult<()> {
        let qudit = builder.qudit(carrier)?;
        let mut line = builder.drive_line(&qudit)?;
        let push = builder.square(NS.checked_scale(20.0)?, &amplitude)?;
        builder.drive(&mut line, push)
    };
    let mut displace_all = KernelBuilder::for_target(&target);
    for carrier in storages {
        displace(&mut displace_all, carrier)?;
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile(&target, &displace_all, "alap", &[call_amplitude])?;
    print_drive_schedule(&program.events(10_000)?);
    // [/docs:schedule]

    // [docs:photons]
    docs_snippets::region("photons"); // docs:hide
    let mode_levels = 8;
    let storage_levels = [mode_levels; 8];
    let storage_physics = CpuProgramOptions {
        level_counts: &storage_levels,
        qudit_frequency_hz: target.qudit_frequencies_hz(),
        anharmonicity_hz: &[-10_000.0; 8],
        t1_ns: &[100_000.0; 8],
        t2_ns: &[150_000.0; 8],
        drive_scale_rad_per_ns: &[scale; 8],
        steps: 200,
        ..Default::default()
    };
    println!("levels simulated: {:?}", [mode_levels; 3]);
    // With the buffers and ancillas out of the register, the modes evolve independently.
    for (number, carrier) in storages.into_iter().enumerate() {
        let mut only_this_mode = KernelBuilder::for_target(&target);
        displace(&mut only_this_mode, carrier)?;
        let single = compile(&target, &only_this_mode, "alap", &[call_amplitude])?;
        let result = single.propagate_cpu(&CpuProgramOptions {
            modes: &[carrier],
            ..storage_physics
        })?;
        let photons: f64 = (0..result.dimension())
            .map(|level| level as f64 * result.probability(level).unwrap_or_default())
            .sum();
        println!("C{number} mean photon number: {photons:.3}");
    }
    // [/docs:photons]

    // [docs:sync]
    docs_snippets::region("sync"); // docs:hide
    let mut uneven = KernelBuilder::for_target(&target);
    let first = uneven.qudit(0)?;
    let second = uneven.qudit(2)?;
    let mut first_drive = uneven.drive_line(&first)?;
    let mut second_drive = uneven.drive_line(&second)?;
    let mut first_readout = uneven.readout_line(&first)?;
    let mut second_readout = uneven.readout_line(&second)?;

    let push = uneven.square(NS.checked_scale(20.0)?, &amplitude)?;
    let count = uneven.square(NS.checked_scale(200.0)?, 0.05)?;

    for _ in 0..3 {
        uneven.drive(&mut first_drive, push)?;
    }
    uneven.drive(&mut second_drive, push)?;

    // Both readouts start after the last pulse.
    uneven.sync(&mut [
        (&mut first_drive).into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut second_readout).into(),
    ])?;
    uneven.readout(&mut first_readout, count)?;
    uneven.readout(&mut second_readout, count)?;
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    for policy in ["alap", "asap"] {
        let program = compile(&target, &uneven, policy, &[call_amplitude])?;
        let starts = drive_starts(&program, 2)?;
        println!("{policy}: second mode's pulse at cycle {starts:?}");
    }
    // [/docs:policies]

    // [docs:chi]
    docs_snippets::region("chi"); // docs:hide
    let chi = 1.0e6;
    let shifts = [[0, 6], [2, 6], [2, 7], [4, 7]].map(|qudits| ResidualZZ {
        qudits,
        rate_hz: chi,
        levels: None,
    });
    for entry in &shifts {
        let [storage, ancilla] = entry.qudits;
        let [first, second] = if ancilla == 6 { [0, 1] } else { [1, 2] };
        println!(
            "C{} shifts A{first}{second}: {} MHz per photon",
            storage / 2,
            entry.rate_hz / 1e6
        );
    }
    // [/docs:chi]

    // [docs:ramsey]
    docs_snippets::region("ramsey"); // docs:hide
    let wait_ns = 200.0;
    let idles = Kernel::new("idles", &target, |builder| {
        for carrier in [0, 6] {
            let qudit = builder.qudit(carrier)?;
            let mut line = builder.drive_line(&qudit)?;
            builder.wait(&mut line, NS.checked_scale(wait_ns)?)?;
        }
        Ok(())
    })?;
    let program = compile_kernel(&idles, &CompileOptions::default())?.lower(&[])?;
    let size = usize::try_from(mode_levels)?;
    let mut phases = [0.0; 2];
    for (level, phase) in phases.iter_mut().enumerate() {
        // The storage is the least-significant basis digit.
        let row = level * size;
        let column = row + 1;
        let mut state = vec![Complex64::default(); 2 * size];
        state[row] = Complex64::new(FRAC_1_SQRT_2, 0.0);
        state[column] = state[row];
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 6],
                    level_counts: &[mode_levels, 2, mode_levels, 2, mode_levels, 2, 2, 2],
                    t1_ns: &[100_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50_000.0, 0.0],
                    t2_ns: &[150_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30_000.0, 0.0],
                    residual_zz: &shifts[..1],
                    steps: 0,
                    ..storage_physics
                },
                initial_state_vector: Some(&state),
                dt_ns: Some(0.2),
                ..Default::default()
            },
        )?;
        let coherence = result.density.density()[row * 2 * size + column];
        *phase = coherence.imaginary.atan2(coherence.real);
    }
    let chi_ramsey = (phases[1] - phases[0]) / (TAU * wait_ns * 1e-9);
    println!("chi, residual_zz:      {:.4} MHz", chi / 1e6);
    println!("chi, simulated Ramsey: {:.4} MHz", chi_ramsey / 1e6);
    assert!((chi_ramsey / chi - 1.0).abs() < 1e-3);
    // [/docs:ramsey]
    Ok(())
}
