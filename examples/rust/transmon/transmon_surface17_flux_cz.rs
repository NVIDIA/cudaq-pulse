// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile, rebind, and simulate the transmon_surface17 flux CZ calibration.

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, CompiledKernel, Schedule, Target, compile, kernel,
    simulation::CpuProgramOptions,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::Value;

mod flux_cz;
use flux_cz::{AUTHORED_LINES, AUX, DATA, SHIPPED_LINES, call_cz, rows};
mod flux_cz_simulation;
use flux_cz_simulation::{
    COMP, FluxCalibration, basis, cz_numbers, evolve, fixture, gate_metrics, number,
    ranked_pauli_errors, swapped,
};

fn build(
    target: &Target,
    coupling_lines: &[&[usize]],
    plateau: i64,
    ramp: i64,
) -> ExampleResult<CompiledKernel> {
    #[kernel]
    fn flux_cz(coupling_lines: &[&[usize]], plateau: i64, ramp: i64) -> BuildResult<()> {
        let auxiliary = qudit(AUX as i64)?;
        let data = qudit(DATA as i64)?;
        inline(call_cz(auxiliary, data, coupling_lines, plateau, ramp))
    }
    let kernel = flux_cz(target, coupling_lines, plateau, ramp)?;
    Ok(compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..CompileOptions::default()
        },
    )?)
}

fn check(label: &str, actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{label}: Rust {actual:.12e}, Python {expected:.12e} (tolerance {tolerance:.1e})"
    );
}

fn check_cz(actual: [f64; 4], expected: Vec<f64>) {
    for (i, label) in [
        "conditional phase",
        "leakage",
        "data phase",
        "auxiliary phase",
    ]
    .iter()
    .enumerate()
    {
        let tolerance = if i == 1 { 2e-6 } else { 0.02 };
        check(label, actual[i], expected[i], tolerance);
    }
}

fn main() -> ExampleResult {
    let authored = Target::from_json(include_str!("../targets/flux_cz_authored.json"))?;
    let shipped = Target::from_json(include_str!("../targets/flux_cz_shipped.json"))?;
    let fixture = fixture()?;
    let values = ["amplitude", "transition", "park", "phase_aux", "phase_data"]
        .map(|key| number(&fixture["values"][key]));
    let calibration = FluxCalibration::from_fixture(&fixture);
    let tunings = calibration.tunings();
    let options = calibration.options(&tunings);
    let compiled = build(&authored, AUTHORED_LINES, 51, 32)?;
    let program = compiled.lower(&values.map(Argument::Float))?;
    let short = program.duration()?.as_nanoseconds();
    let schedule = rows(&program)?;

    for plateau in [51, 53] {
        let lhs =
            build(&authored, AUTHORED_LINES, plateau, 32)?.lower(&values.map(Argument::Float))?;
        let rhs =
            build(&shipped, SHIPPED_LINES, plateau, 32)?.lower(&values.map(Argument::Float))?;
        assert_eq!(rows(&lhs)?, rows(&rhs)?);
        let original = evolve(&lhs, options, &basis(COMP[3]))?;
        let reference = evolve(&rhs, options, &basis(COMP[3]))?;
        for (a, b) in original.iter().zip(reference.iter()) {
            check("authored and shipped real density", a.real, b.real, 1e-12);
            check(
                "authored and shipped imaginary density",
                a.imaginary,
                b.imaginary,
                1e-12,
            );
        }
        println!("plateau {plateau}: same schedule and density");
    }

    let [phase, leakage, data_phase, aux_phase] = cz_numbers(&program, options)?;
    let swap = swapped(&program, options)?;
    let oracle = |value: &Value| {
        value
            .as_array()
            .expect("fixture metric row")
            .iter()
            .map(number)
            .collect()
    };
    check_cz(
        [phase, leakage, data_phase, aux_phase],
        oracle(&fixture["cz"]),
    );
    check("swap", swap, number(&fixture["swap"]), 2e-7);
    assert!((phase - 180.0).abs() < 1.0 && leakage < 1e-3 && swap < 1e-4);
    println!(
        "conditional phase {phase:.1} degrees, leakage {leakage:.1e}, |01> to |10> {swap:.1e}"
    );
    println!(
        "phase gathered alone: data {data_phase:.1} degrees, auxiliary {aux_phase:.1} degrees"
    );

    let corrections = [-data_phase.to_radians(), -aux_phase.to_radians()];
    let mut adjusted = values;
    adjusted[3] = corrections[1];
    adjusted[4] = corrections[0];
    let corrected = compiled.lower(&adjusted.map(Argument::Float))?;
    let drive_hz = authored.qudit_frequencies_hz();
    let metrics = gate_metrics(&corrected, options, drive_hz, corrections)?;
    check("CZ error", metrics.error, number(&fixture["error"]), 2e-5);
    check(
        "mean leakage",
        metrics.leakage,
        number(&fixture["leakage"]),
        2e-6,
    );
    assert!(metrics.error < 7e-3);
    println!(
        "CZ error {:.1e}, fidelity {:.4}, leakage {:.1e}",
        metrics.error,
        1.0 - metrics.error,
        metrics.leakage
    );
    let errors = ranked_pauli_errors(&metrics);
    for (label, share) in &errors {
        check(label, *share, number(&fixture["pauli"][label]), 1e-5);
    }
    let largest = errors
        .iter()
        .take(4)
        .map(|(label, p)| format!("{label} {p:.1e}"))
        .collect::<Vec<_>>();
    println!("largest Pauli errors: {}", largest.join(", "));

    let coherent = gate_metrics(
        &corrected,
        CpuProgramOptions {
            t1_ns: &[],
            t2_ns: &[],
            ..options
        },
        drive_hz,
        corrections,
    )?;
    check(
        "coherent CZ error",
        coherent.error,
        number(&fixture["coherent_error"]),
        2e-5,
    );
    assert!(coherent.error < 1e-3);
    println!(
        "without decay: CZ error {:.1e}, fidelity {:.5}",
        coherent.error,
        1.0 - coherent.error
    );

    for (axis, param) in [("transition_sweep", 1), ("park_sweep", 2)] {
        for row in fixture[axis].as_array().expect("fixture sweep") {
            let mut swept = values;
            swept[param] = number(&row[0]);
            let rebound = compiled.lower(&swept.map(Argument::Float))?;
            assert_eq!(rows(&rebound)?, schedule);
            let metrics = cz_numbers(&rebound, options)?;
            check_cz(metrics, oracle(row).into_iter().skip(1).collect());
            println!(
                "{axis}: amplitude {:+.6}, phase {:6.1} degrees, leakage {:.1e}",
                swept[param], metrics[0], metrics[1]
            );
        }
    }

    let longer = build(&authored, AUTHORED_LINES, 53, 32)?.lower(&values.map(Argument::Float))?;
    let long = longer.duration()?.as_nanoseconds();
    assert_eq!((short, long), (92.5, 94.5));
    println!("gate length: {short} ns, then {long} ns");

    let sudden = build(&authored, AUTHORED_LINES, 82, 1)?.lower(&values.map(Argument::Float))?;
    let sudden_swap = swapped(&sudden, options)?;
    check(
        "sudden ramp swap",
        sudden_swap,
        number(&fixture["sudden_swap"]),
        2e-6,
    );
    assert!(sudden_swap > 1e-3);
    println!("ramps of one cycle: |01> to |10> {sudden_swap:.1e}");
    Ok(())
}
