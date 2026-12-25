// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Gate, Kernel, KernelBuilder, Target, US, compile as compile_kernel,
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
    let flip_all = Kernel::new("flip_all", &target, |builder| {
        for carrier in data {
            let qudit = builder.qudit(carrier)?;
            let mut line = builder.drive_line(&qudit)?;
            let flip = line.calibration(builder, Gate::X, [0, 1])?;
            builder.drive_calibrated(&mut line, flip)?;
        }
        Ok(())
    })?;
    // [/docs:register]

    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = compile_kernel(&flip_all, &options)?.lower(&[])?;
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
    let mut uneven = KernelBuilder::for_target(&target);
    let first = uneven.qudit(0)?;
    let second = uneven.qudit(1)?;
    let mut first_drive = uneven.drive_line(&first)?;
    let mut second_drive = uneven.drive_line(&second)?;
    let mut first_readout = uneven.readout_line(&first)?;
    let mut second_readout = uneven.readout_line(&second)?;

    let first_flip = first_drive.calibration(&uneven, Gate::X, [0, 1])?;
    let second_flip = second_drive.calibration(&uneven, Gate::X, [0, 1])?;
    let first_measure = first_readout.calibration(&uneven, [0, 1])?;
    let second_measure = second_readout.calibration(&uneven, [0, 1])?;

    for _ in 0..3 {
        uneven.drive_calibrated(&mut first_drive, first_flip)?;
    }
    uneven.drive_calibrated(&mut second_drive, second_flip)?;

    // Both readouts start after the last pulse.
    uneven.sync(&mut [
        (&mut first_drive).into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut second_readout).into(),
    ])?;
    uneven.readout_calibrated(&mut first_readout, first_measure)?;
    uneven.readout_calibrated(&mut second_readout, second_measure)?;
    // [/docs:sync]

    // [docs:policies]
    docs_snippets::region("policies"); // docs:hide
    for policy in ["alap", "asap"] {
        let program = compile(&target, &uneven, policy, &[])?;
        let starts = drive_starts(&program, 1)?;
        println!("{policy}: second qubit's pulse at cycle {starts:?}");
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
    let ramsey_next_to = |excite| {
        Kernel::new("ramsey_next_to", &target, |kernel| {
            let qubit = kernel.qudit(0)?;
            let neighbour = kernel.qudit(10)?;
            let mut drive = kernel.drive_line(&qubit)?;
            let mut other_drive = kernel.drive_line(&neighbour)?;
            let mut readout = kernel.readout_line(&qubit)?;
            let half_flip = drive.calibration(kernel, Gate::X90, [0, 1])?;
            let neighbour_flip = other_drive.calibration(kernel, Gate::X, [0, 1])?;
            let measure = readout.calibration(kernel, [0, 1])?;

            if excite {
                kernel.drive_calibrated(&mut other_drive, neighbour_flip)?;
            }
            kernel.sync(&mut [(&mut drive).into(), (&mut other_drive).into()])?;
            kernel.drive_calibrated(&mut drive, half_flip)?;
            kernel.wait(&mut drive, US.checked_scale(10.0)?)?;
            kernel.drive_calibrated(&mut drive, half_flip)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            kernel.readout_calibrated(&mut readout, measure)?;
            Ok(())
        })
    };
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
        let program = compile_kernel(&ramsey_next_to(excite)?, &options)?.lower(&[])?;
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
