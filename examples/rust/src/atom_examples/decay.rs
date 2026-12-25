// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evolve independent decay and correlated dephasing of a three-level atom.

use super::transitions;
use crate::ExampleResult;
use cudaq_pulse::{
    CompileOptions, Kernel, Scheduled, US, compile,
    simulation::{
        CollapseEntry, CollapseOperator, Complex64, CpuProgramOptions, DensityResult, SimOptions,
        simulate,
    },
};

const IDLE_NS: f64 = 1000.0;
// Level 2 relaxes to levels 0 and 1 at 1 / (4 microseconds) each.
const DECAY_RATE: f64 = 1.0 / 4000.0;
const ADJACENT_PURE_RATE: f64 = 1.0 / 4000.0;

fn entry(row: i64, column: i64, amplitude: f64) -> CollapseEntry {
    CollapseEntry {
        row,
        column,
        amplitude,
    }
}

fn collapse(entries: &[CollapseEntry]) -> CollapseOperator<'_> {
    CollapseOperator {
        carrier: 0,
        entries,
    }
}

fn after_idle(
    program: &Scheduled,
    state: &[Complex64],
    operators: &[CollapseOperator<'_>],
) -> ExampleResult<DensityResult> {
    let result = simulate(
        program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                // Each transition of the atom has its own carrier.
                anharmonicity_hz: &[f64::NAN],
                collapse_operators: operators,
                ..Default::default()
            },
            initial_state_vector: Some(state),
            ..Default::default()
        },
    )?;
    Ok(result.density)
}

pub fn idle() -> ExampleResult<Scheduled> {
    let (target, _) = transitions::load()?;
    let kernel = Kernel::new("idle", &target, |builder| {
        let atom = builder.qudit(0)?;
        let mut line = builder.drive_line(&atom)?;
        builder.wait(&mut line, US.checked_scale(1.0)?)
    })?;
    let idle = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(idle.duration()?.as_nanoseconds(), IDLE_NS);

    Ok(idle)
}

fn decay_entries() -> [[CollapseEntry; 1]; 2] {
    [
        [entry(0, 2, DECAY_RATE.sqrt())],
        [entry(1, 2, DECAY_RATE.sqrt())],
    ]
}

// [docs:decay]
pub fn print_decay(idle: &Scheduled) -> ExampleResult {
    let [to_ground, to_qubit] = decay_entries();
    let decay = [collapse(&to_ground), collapse(&to_qubit)];
    let mut excited = [Complex64::default(); 3];
    excited[2] = Complex64::new(1.0, 0.0);
    let result = after_idle(idle, &excited, &decay)?;
    let remaining = (-2.0 * DECAY_RATE * IDLE_NS).exp();
    let ground = (1.0 - remaining) / 2.0;
    let populations =
        std::array::from_fn::<_, 3, _>(|level| result.probability(level).expect("qutrit"));
    for (actual, expected) in populations.into_iter().zip([ground, ground, remaining]) {
        assert!((actual - expected).abs() <= 1e-9);
    }
    let [p0, p1, p2] = populations;
    println!("after 1 μs from level 2: P(0, 1, 2) = {p0:.4} {p1:.4} {p2:.4}");

    println!("closed form: P(2) = {remaining:.4}, P(0) = P(1) = {ground:.4}");
    Ok(())
}
// [/docs:decay]

// [docs:dephasing]
pub fn print_dephasing(idle: &Scheduled) -> ExampleResult {
    let [to_ground, to_qubit] = decay_entries();
    let decay = [collapse(&to_ground), collapse(&to_qubit)];
    let scale = (2.0 * ADJACENT_PURE_RATE).sqrt();
    // One jump per stated pair partitions the levels of the chain at that pair.
    let first_pair = [entry(1, 1, scale), entry(2, 2, scale)];
    let second_pair = [entry(2, 2, scale)];
    let mut chain = decay.to_vec();
    chain.extend([collapse(&first_pair), collapse(&second_pair)]);

    // One common fluctuation moves levels 1 and 2 by one and two steps.
    let shared = [entry(1, 1, scale), entry(2, 2, 2.0 * scale)];
    let mut all_pairs = decay.to_vec();
    all_pairs.push(collapse(&shared));

    let equal_superposition = [Complex64::new(1.0 / 3.0_f64.sqrt(), 0.0); 3];
    for (name, operators, pure_factor) in [
        ("adjacent pairs", &chain, 2.0),
        ("every pair", &all_pairs, 4.0),
    ] {
        let density = after_idle(idle, &equal_superposition, operators)?;
        let pairs = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, pure_factor)];
        for (lower, upper, factor) in pairs {
            let term = density.density()[lower * 3 + upper];
            let measured = 3.0 * term.real.hypot(term.imaginary);
            let relaxation = if upper == 2 { DECAY_RATE } else { 0.0 };
            let expected = (-IDLE_NS * (factor * ADJACENT_PURE_RATE + relaxation)).exp();
            assert!(
                (measured - expected).abs() <= 1e-9,
                "{name}, {lower}{upper}"
            );
            println!("{name}: |rho{lower}{upper}| ratio {measured:.4}");
        }
    }
    Ok(())
}
// [/docs:dephasing]
