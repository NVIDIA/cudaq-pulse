// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive two atoms with one global laser and compare their Rydberg populations
//! to the Hamiltonian of a pair coupled through a van der Waals interaction.

use std::f64::consts::{PI, SQRT_2, TAU};

use crate::ExampleResult;
use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, EventKind, Kernel, Param, Target, compile,
    simulation::{
        Complex64, CpuInterval, CpuProgramOptions, CpuSimulation, DensityResult, SimOptions,
        simulate, simulate_cpu, simulate_sweep,
    },
    system::ResidualZZ,
};

pub const C6_HZ_UM6: f64 = 862.69e9;
pub const RABI_HZ: f64 = 1.0e6;
const SCALE: f64 = TAU * RABI_HZ * 1e-9;

fn global_laser(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("global_laser", target, |kernel| {
        let atoms = [kernel.qudit(0)?, kernel.qudit(1)?];
        let mut laser = kernel.broadcast_drive_line(&atoms)?;
        let duration_ns = Param::<f64>::new(0, "duration_ns");
        let cycles = (duration_ns.expr() * target.clock_ghz()).cast(cudaq_pulse::NumericType::I64);
        let pulse = kernel.square(cycles, 1.0)?;
        kernel.drive(&mut laser, pulse)
    })
}

fn populations(density: &DensityResult) -> [f64; 4] {
    std::array::from_fn(|state| density.probability(state).expect("two atomic levels"))
}

/// Independent dense Hamiltonian in basis order |00>, |01>, |10>, |11>.
fn reference(interaction_hz: f64, duration_ns: f64) -> ExampleResult<[f64; 4]> {
    let mut hamiltonian = [Complex64::default(); 16];
    hamiltonian[15] = Complex64::new(TAU * interaction_hz * 1e-9, 0.0);
    for state in 0..4 {
        for atom in 0..2 {
            let flipped = state ^ (1 << atom);
            hamiltonian[4 * state + flipped] = Complex64::new(SCALE / 2.0, 0.0);
        }
    }
    let mut initial_density = [Complex64::default(); 16];
    initial_density[0] = Complex64::new(1.0, 0.0);
    let result = simulate_cpu(&CpuSimulation {
        dimension: 4,
        hamiltonian: &hamiltonian,
        collapse_operators: &[],
        drive_operators: &[],
        initial_density: &initial_density,
        intervals: &[CpuInterval::Constant {
            duration_ns,
            amplitudes: &[],
        }],
    })?;
    Ok(populations(&result))
}

fn options(interactions: &[ResidualZZ]) -> SimOptions<'_> {
    SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 1],
            level_counts: &[2, 2],
            drive_scale_rad_per_ns: &[SCALE, SCALE],
            residual_zz: interactions,
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    }
}

/// Exported targets for the near and far atom pairs.
pub fn pair_targets() -> ExampleResult<[Target; 2]> {
    let near = Target::from_json(include_bytes!("../targets/van_der_waals_blockade_5um.json"))?;
    let far = Target::from_json(include_bytes!(
        "../targets/van_der_waals_blockade_20um.json"
    ))?;
    Ok([near, far])
}

/// Check the pair against the dense Hamiltonian and Python. Each row has the
/// distance in µm, interaction in Hz, and one- and two-excitation probabilities.
pub fn sample_pairs([near, far]: [&Target; 2]) -> ExampleResult<Vec<(f64, f64, f64, f64)>> {
    let settings = CompileOptions::default();
    let collective_pi_ns = (PI / (SQRT_2 * SCALE)).round();
    let mut results = Vec::new();
    for ((target, distance), python) in [(near, 5.0_f64), (far, 20.0_f64)].into_iter().zip([
        [
            0.000_044_546_042_390_106_56,
            0.499_895_058_730_070_06,
            0.499_895_058_730_070_06,
            0.000_165_336_497_469_522_15,
        ],
        [
            0.038_428_716_144_595_19,
            0.157_623_255_369_030_19,
            0.157_623_255_369_030_2,
            0.646_324_773_117_344_7,
        ],
    ]) {
        let interaction_hz = C6_HZ_UM6 / distance.powi(6);
        let interactions = [ResidualZZ {
            qudits: [0, 1],
            levels: Some([1, 1]),
            rate_hz: interaction_hz,
        }];
        let kernel = global_laser(target)?;
        let compiled = compile(&kernel, &settings)?;
        let program = compiled.lower(&[Argument::Float(collective_pi_ns)])?;
        let events = program.events(100)?;
        assert_eq!(events.root_events().len(), 1);
        assert!(matches!(
            &events.root_events()[0].kind,
            EventKind::Timed { kind, qudit: Some(0), .. } if kind == "drive"
        ));

        let simulated = populations(&simulate(&program, &options(&interactions))?.density);
        let dense = reference(interaction_hz, collective_pi_ns)?;
        for ((simulated, dense), python) in simulated.into_iter().zip(dense).zip(python) {
            assert!((simulated - dense).abs() < 1e-9, "{simulated} vs {dense}");
            assert!(
                (simulated - python).abs() < 1e-9,
                "{simulated} vs Python {python}"
            );
        }
        let one = simulated[1] + simulated[2];
        let both = simulated[3];
        results.push((distance, interaction_hz, one, both));
    }
    Ok(results)
}

/// Sweep the near pair and fit its rate relative to the single-atom Rabi rate.
pub fn collective_rate(near: &Target) -> ExampleResult<f64> {
    let settings = CompileOptions::default();
    let kernel = global_laser(near)?;
    let compiled = compile(&kernel, &settings)?;
    let interactions = [ResidualZZ {
        qudits: [0, 1],
        levels: Some([1, 1]),
        rate_hz: C6_HZ_UM6 / 5.0_f64.powi(6),
    }];
    let durations: Vec<_> = (20..=1200).step_by(20).map(f64::from).collect();
    let sweep = simulate_sweep(
        &compiled,
        &[durations.len()],
        durations
            .iter()
            .map(|&duration| [Argument::Float(duration)]),
        &options(&interactions),
    )?;
    let one: Vec<_> = sweep
        .members()
        .iter()
        .map(|member| {
            let states = populations(&member.density);
            states[1] + states[2]
        })
        .collect();
    let misfit = |ratio: f64| {
        durations
            .iter()
            .zip(&one)
            .map(|(&duration, &one)| {
                let expected = (ratio * SCALE * duration / 2.0).sin().powi(2);
                (expected - one).powi(2)
            })
            .sum::<f64>()
    };
    let ratio = (0..=4000)
        .map(|index| 1.2 + f64::from(index) / 10_000.0)
        .min_by(|&a, &b| misfit(a).total_cmp(&misfit(b)))
        .unwrap();
    assert!((ratio - SQRT_2).abs() < 1e-3);
    Ok(ratio)
}
