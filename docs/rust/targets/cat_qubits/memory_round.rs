// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, IrLevel, LoopMode, Measurement, NS, ReadoutLine,
    Schedule, Target, compile, kernel,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Reference {
    basis: usize,
    fock: String,
    syndrome: [i64; 2],
    probability: f64,
    photons: f64,
    reset_excitation: [f64; 2],
}

// [docs:memory_checks]
#[kernel(helper)]
fn joint_parity(
    left: &mut DriveLine,
    right: &mut DriveLine,
    ancilla: &mut DriveLine,
    probe: &mut ReadoutLine,
    amplitude: f64,
) -> BuildResult<Measurement> {
    sync(left, right, ancilla)?;
    drive(ancilla, square(NS.checked_scale(20.0)?, amplitude)?)?;
    wait(&mut *ancilla, NS.checked_scale(480.0)?)?;
    drive(ancilla, square(NS.checked_scale(20.0)?, -amplitude)?)?;
    sync(left, right, ancilla, probe)?;
    readout(probe, square(NS.checked_scale(200.0)?, 0.05)?)
}

#[kernel]
fn memory_checks(rounds: i64, mode: LoopMode, [left, right]: [f64; 2]) -> BuildResult<()> {
    let c1 = qudit(2)?;
    let mut s0 = drive_line(&qudit(0)?)?;
    let mut s1 = drive_line(&c1)?;
    let mut s2 = drive_line(&qudit(4)?)?;
    let a01 = qudit(6)?;
    let a12 = qudit(7)?;
    let mut d01 = drive_line(&a01)?;
    let mut d12 = drive_line(&a12)?;
    let mut r01 = readout_line(&a01)?;
    let mut r12 = readout_line(&a12)?;

    repeat(0..rounds, mode, {
        let s01 = inline(joint_parity(&mut s0, &mut s1, &mut d01, &mut r01, left))?;
        let s12 = inline(joint_parity(&mut s1, &mut s2, &mut d12, &mut r12, right))?;
        sync(&mut s1, &mut d01, &mut d12, &mut r01, &mut r12)?;
        if mode == LoopMode::Expanded {
            expectation(&[c1], "photon_number")?;
        }
        if s01 {
            drive(&mut d01, square(NS.checked_scale(40.0)?, left)?)?;
        }
        if s12 {
            drive(&mut d12, square(NS.checked_scale(40.0)?, right)?)?;
        }
        sync(&mut d01, &mut d12, &mut r01, &mut r12)?;
    })?;
    Ok(())
}

fn main() -> ExampleResult {
    docs_snippets::region("memory_checks"); // docs:hide
    let target = Target::from_json(include_bytes!("../cat_chain_3.json"))?;
    let fixture: Value = serde_json::from_str(include_str!("../cat_target_guides.json"))?;
    let system = QuantumSystem::from_dict(&fixture["chain"]["description"])?;
    let mut scale = [0.0; 8];
    for ancilla in [6, 7] {
        scale[ancilla as usize] = system
            .qudit(ancilla)
            .and_then(|qudit| qudit.drive.as_ref())
            .and_then(|drive| drive.amplitude_scale_rad_per_ns)
            .ok_or("missing ancilla drive scale")?;
    }
    let amplitude = [scale[6], scale[7]].map(|scale| FRAC_PI_2 / (20.0 * scale));
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let kernel = memory_checks(&target, 3, LoopMode::Recorded, amplitude)?;
    let rolled = compile(&kernel, &options)?.lower(&[])?;
    let ir = rolled.mlir(IrLevel::Pulse)?;
    assert_eq!(ir.matches("scf.for").count(), 1);
    assert_eq!(ir.matches("scf.if").count(), 2);
    let timing = rolled.timing()?;
    assert_eq!(timing.loops[0].trips, Some(3));
    println!("3 recorded rounds with two conditional ancilla resets each");
    // [/docs:memory_checks]

    // [docs:memory_cpu]
    docs_snippets::region("memory_cpu"); // docs:hide
    let kernel = memory_checks(&target, 1, LoopMode::Expanded, amplitude)?;
    let round = compile(&kernel, &options)?.lower(&[])?;
    let frequency = target.qudit_frequencies_hz();
    let number = [0.0, 0.0, 0.0, 1.0].map(|entry| Complex64::new(entry, 0.0));
    let cases: Vec<Reference> = serde_json::from_str(include_str!(
        "../../../../tests/parity/cat_memory_round.json"
    ))?;
    for case in cases {
        let mut initial = [Complex64::default(); 32];
        initial[case.basis].real = 1.0;
        let result = simulate(
            &round,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 2, 4, 6, 7],
                    level_counts: &[2; 8],
                    qudit_frequency_hz: frequency,
                    drive_scale_rad_per_ns: &scale,
                    residual_zz: system.residual_zz(),
                    ..Default::default()
                },
                initial_state_vector: Some(&initial),
                expectations: &[(0, &number)],
                dt_ns: Some(0.5),
                ..Default::default()
            },
        )?;
        let probability: f64 = result
            .branches
            .iter()
            .filter(|branch| branch.levels == case.syndrome)
            .map(|branch| branch.probability)
            .sum();
        let mean = result.expectation(0).ok_or("missing photon number")?.real;
        assert!((probability - case.probability).abs() < 1e-6);
        assert!((mean - case.photons).abs() < 1e-8);
        for (ancilla, expected) in [6, 7].into_iter().zip(case.reset_excitation) {
            let excited = result
                .level_population(ancilla, 1)
                .ok_or("missing ancilla")?;
            assert!((excited - expected).abs() < 1e-6);
        }
        let [s01, s12] = case.syndrome;
        println!(
            "{} -> {s01}{s12} (p={probability:.6}), C1 photons {mean:.1}",
            case.fock
        );
    }
    Ok(())
    // [/docs:memory_cpu]
}
