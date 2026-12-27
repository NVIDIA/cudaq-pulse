// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, Gate, LoopMode, Schedule, Target, US, compile as compile_kernel,
    kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
    system::Coupling,
};
use serde::Deserialize;

#[path = "support/several_qubits.rs"]
mod support;
use support::{compile, drive_starts, print_drive_schedule};

#[derive(Deserialize)]
struct Physics {
    frame_hz: Vec<f64>,
    anharmonicity_hz: Vec<f64>,
    t1_ns: Vec<f64>,
    t2_ns: Vec<f64>,
    thermal: Vec<f64>,
}

impl Physics {
    fn options<'a>(&'a self, modes: &'a [i64]) -> CpuProgramOptions<'a> {
        CpuProgramOptions {
            modes,
            qudit_frequency_hz: &self.frame_hz,
            anharmonicity_hz: &self.anharmonicity_hz,
            t1_ns: &self.t1_ns,
            t2_ns: &self.t2_ns,
            thermal_populations: &self.thermal,
            ..Default::default()
        }
    }
}

#[derive(Deserialize)]
struct Reference {
    register: Physics,
    pair: Physics,
    register_excited: [f64; 3],
    coupling_hz: f64,
    idle_zz_hz: f64,
    ramsey_excited: [f64; 2],
}

fn check_population(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual} differs from {expected}"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/several_qubits_transmons.json"))?;
    let options = CompileOptions::default();
    // [docs:register]
    docs_snippets::region("register"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let data = [0, 1, 2];
    #[kernel]
    fn flip_all(carriers: &[i64]) -> BuildResult<()> {
        for &carrier in carriers {
            let qudit = qudit(carrier)?;
            let mut line = drive_line(&qudit)?;
            let flip = drive_calibration(&line, Gate::X, [0, 1])?;
            drive_calibrated(&mut line, flip)?;
        }
        Ok(())
    }
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile_kernel(&flip_all(&target, &data)?, &options)?.lower(&[])?;
    print_drive_schedule(&program.events(10_000)?);
    // [/docs:schedule]

    // [docs:excited]
    docs_snippets::region("excited"); // docs:hide
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                level_counts: &[3; 3],
                ..reference.register.options(&data)
            },
            dt_ns: Some(0.05),
            ..Default::default()
        },
    )?;
    assert_eq!(result.dims, [3; 3]);
    for (index, (label, carrier)) in ["D1", "D2", "D3"].into_iter().zip(data).enumerate() {
        let excited = result
            .level_population(carrier, 1)
            .ok_or("missing level 1")?;
        println!("{label} excited: {excited:.3}");
        check_population(excited, reference.register_excited[index], 1e-5); // docs:hide
    }
    // [/docs:excited]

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

        let first_flip = drive_calibration(&first_drive, Gate::X, [0, 1])?;
        let second_flip = drive_calibration(&second_drive, Gate::X, [0, 1])?;
        let first_measure = readout_calibration(&first_readout, [0, 1])?;
        let second_measure = readout_calibration(&second_readout, [0, 1])?;

        repeat(0..3, LoopMode::Expanded, {
            drive_calibrated(&mut first_drive, first_flip)?;
        })?;
        drive_calibrated(&mut second_drive, second_flip)?;

        // Both readouts start after the last pulse.
        sync(
            &mut first_drive,
            &mut second_drive,
            &mut first_readout,
            &mut second_readout,
        )?;
        readout_calibrated(&mut first_readout, first_measure)?;
        readout_calibrated(&mut second_readout, second_measure)?;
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
            "{}: second qubit's pulse at cycle {starts:?}",
            policy.as_str()
        );
    }
    // [/docs:policies]

    // [docs:coupling]
    docs_snippets::region("coupling"); // docs:hide
    let coupling = Coupling {
        qudits: [10, 0],
        strength_hz: Some(reference.coupling_hz),
        calibrations: Vec::new(),
    };
    println!("g / 2π:  {:.2} MHz", reference.coupling_hz / 1e6);
    println!("idle ZZ: {:.2} kHz", reference.idle_zz_hz / 1e3);
    // [/docs:coupling]

    // [docs:ramsey]
    docs_snippets::region("ramsey"); // docs:hide
    #[kernel]
    fn ramsey_next_to(excite: bool) -> BuildResult<()> {
        let qubit = qudit(0)?;
        let neighbour = qudit(10)?;
        let mut drive = drive_line(&qubit)?;
        let mut other_drive = drive_line(&neighbour)?;
        let mut readout = readout_line(&qubit)?;
        let half_flip = drive_calibration(&drive, Gate::X90, [0, 1])?;
        let neighbour_flip = drive_calibration(&other_drive, Gate::X, [0, 1])?;
        let measure = readout_calibration(&readout, [0, 1])?;

        if excite {
            drive_calibrated(&mut other_drive, neighbour_flip)?;
        }
        sync(&mut drive, &mut other_drive)?;
        drive_calibrated(&mut drive, half_flip)?;
        wait(&mut drive, US.checked_scale(10.0)?)?;
        drive_calibrated(&mut drive, half_flip)?;
        sync(&mut drive, &mut readout)?;
        readout_calibrated(&mut readout, measure)?;
        Ok(())
    }
    // [/docs:ramsey]

    // [docs:ramsey_excited]
    docs_snippets::region("ramsey_excited"); // docs:hide
    let modes = [0, 10];
    let simulation = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[3; 11],
            couplings: &[coupling],
            ..reference.pair.options(&modes)
        },
        dt_ns: Some(0.05),
        ..Default::default()
    };
    for (index, (label, excite)) in [("X2 in ground", false), ("X2 excited", true)]
        .into_iter()
        .enumerate()
    {
        let program = compile_kernel(&ramsey_next_to(&target, excite)?, &options)?.lower(&[])?;
        let result = simulate(&program, &simulation)?;
        let excited = result
            .level_population(0, 1)
            .ok_or("D1 is missing level 1")?;
        println!("{label:12}  D1 excited: {excited:.3}");
        check_population(excited, reference.ramsey_excited[index], 5e-4); // docs:hide
    }
    // [/docs:ramsey_excited]
    Ok(())
}
