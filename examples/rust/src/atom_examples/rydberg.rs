// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive two atoms from level 1 and shift only the doubly excited pair state.

use std::f64::consts::{PI, SQRT_2};

use crate::ExampleResult;
use cudaq_pulse::{
    Argument, CompileOptions, Kernel, LineRole, Param, compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::{QuantumSystem, ResidualZZ},
};
use serde_json::json;

const PAIR_PI_NS: i64 = 175;
const OMEGA: f64 = PI / (SQRT_2 * PAIR_PI_NS as f64);
const BLOCKADE_HZ: f64 = 50.0e6;

// [docs:rydberg_term]
pub fn blockade_term() -> ResidualZZ {
    ResidualZZ {
        qudits: [0, 1],
        levels: Some([2, 2]),
        rate_hz: BLOCKADE_HZ,
    }
}
// [/docs:rydberg_term]

// [docs:rydberg_blockade]
pub fn print_populations() -> ExampleResult {
    let qudits = [0, 1].map(|index| {
        json!({
            "index": index,
            "frequency_hz": null,
            "t1_us": 0.0,
            "t2_star_us": 0.0,
            "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": OMEGA},
        })
    });
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "two-atoms",
        "clock_ghz": 1.0,
        "qudits": qudits,
        "model": {"kind": "transmon", "levels": {"0": 3, "1": 3}},
    }))?;
    let target = system.target()?;
    let duration = Param::<i64>::new(0, "duration");
    let kernel = Kernel::new("both_to_rydberg", &target, |builder| {
        let a = builder.qudit(0)?;
        let b = builder.qudit(1)?;
        let wave = builder.square(duration.expr(), 1.0)?;
        for atom in [a, b] {
            let mut line = builder.drive_line(&atom)?;
            let rydberg = builder.transition_tone(&atom, LineRole::Drive, [1, 2])?;
            builder.drive_with_tone(&mut line, wave, rydberg)?;
        }
        Ok(())
    })?;
    let program =
        compile(&kernel, &CompileOptions::default())?.lower(&[Argument::Integer(PAIR_PI_NS)])?;
    assert_eq!(program.duration()?.as_nanoseconds(), PAIR_PI_NS as f64);

    let mut start = [Complex64::default(); 9];
    start[4] = Complex64::new(1.0, 0.0); // |1, 1>
    let blockade = [blockade_term()];
    // Python diagonalizes the Hamiltonian in the three driven pair states.
    let cases = [
        (
            "independent",
            &[][..],
            [
                0.038_868_148_705_416_28,
                0.316_563_835_510_354_05,
                0.644_568_015_784_230_5,
            ],
        ),
        (
            "blockaded",
            &blockade[..],
            [
                0.000_203_752_674_476_693_22,
                0.998_932_965_296_482_2,
                0.000_863_282_029_040_772_2,
            ],
        ),
    ];
    for (label, residual_zz, python) in cases {
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 1],
                    level_counts: &[3, 3],
                    anharmonicity_hz: &[f64::NAN, f64::NAN],
                    drive_scale_rad_per_ns: &[OMEGA, OMEGA],
                    residual_zz,
                    ..Default::default()
                },
                initial_state_vector: Some(&start),
                dt_ns: Some(0.025),
                ..Default::default()
            },
        )?;
        let p = |index| result.density.probability(index).expect("pair basis state");
        let populations = [p(4), p(5) + p(7), p(8)];
        for (actual, expected) in populations.into_iter().zip(python) {
            assert!(
                (actual - expected).abs() <= 1e-9,
                "{label}: {actual} vs Python {expected}"
            );
        }
        let [neither, one, both] = populations;
        println!(
            "{label}, {PAIR_PI_NS} ns: P(1,1) {neither:.4}, P(one in 2) {one:.4}, P(2,2) {both:.4}"
        );
    }
    Ok(())
}
// [/docs:rydberg_blockade]
