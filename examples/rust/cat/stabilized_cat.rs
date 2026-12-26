// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hold a cat with a pump and buffer drive, then simulate the eliminated buffer.

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, CouplingPump, Duration, Expr, Kernel, KernelBuilder, NS,
    Param, Scheduled, Target, compile,
    simulation::{
        CollapseOperator, Complex64, CpuProgramOptions, SimOptions, SimulationResult,
        TwoPhotonCoupling, eliminated_cat_jump, simulate,
    },
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

mod stabilized_cat_fill;

const STORAGE: i64 = 0;
const BUFFER: i64 = 1;
const HOLD_NS: f64 = 1000.0;

#[derive(Deserialize)]
struct Reference {
    target: serde_json::Value,
    frequency_hz: [f64; 2],
    anharmonicity_hz: [f64; 2],
    t1_ns: [f64; 2],
    t2_ns: [f64; 2],
    thermal: [f64; 2],
    drive_scale: [f64; 2],
    photons: f64,
    g2_hz: f64,
    buffer_amplitude: f64,
    held: ResultReference,
    eliminated: ResultReference,
    pump_fill: stabilized_cat_fill::Reference,
}

#[derive(Deserialize)]
struct ResultReference {
    dims: Vec<usize>,
    density: Vec<[f64; 2]>,
    code_density: [[f64; 2]; 4],
    fock_density: [[f64; 2]; 4],
    fock_leakage: f64,
    photons: f64,
    parity: f64,
    leakage: f64,
    times_ns: [f64; 2],
}

fn hold(target: &Target, reference: &Reference) -> ExampleResult<Scheduled> {
    let kernel = Kernel::new("hold", target, |k| {
        let duration = Param::<i64>::new(2, "duration");
        let pump = Param::<f64>::new(0, "pump");
        let buffer_drive = Param::<f64>::new(1, "buffer_drive");
        record_hold(
            k,
            [STORAGE, BUFFER],
            2.0 * reference.frequency_hz[0] - reference.frequency_hz[1],
            duration.expr().into(),
            [pump.expr(), buffer_drive.expr()],
        )
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[
        Argument::Float(1.0),
        Argument::Float(reference.buffer_amplitude),
        Argument::Integer((HOLD_NS * target.clock_ghz()).round() as i64),
    ])?)
}

fn record_hold(
    k: &mut KernelBuilder<'_>,
    [storage_id, buffer_id]: [i64; 2],
    pump_hz: f64,
    duration: Duration,
    [pump, buffer_drive]: [Expr; 2],
) -> BuildResult<()> {
    let storage = k.qudit(storage_id)?;
    let buffer = k.qudit(buffer_id)?;
    let mut storage_line = k.drive_line(&storage)?;
    let mut buffer_line = k.drive_line(&buffer)?;
    let mut pump_line = k.coupling_line(&[storage, buffer])?;
    let tone = k.coupling_tone(
        &pump_line,
        CouplingPump {
            frequency_hz: pump_hz,
            followers: [(storage_id, 2), (buffer_id, -1)],
        },
    )?;
    k.sync(&mut [
        (&mut storage_line).into(),
        (&mut buffer_line).into(),
        (&mut pump_line).into(),
    ])?;
    let pulse = k.square(duration.clone(), pump)?;
    k.drive_coupling_with_tone(&mut pump_line, pulse, tone)?;
    let pulse = k.square(duration, buffer_drive)?;
    k.drive(&mut buffer_line, pulse)
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "Rust {actual}, Python {expected}"
    );
}

fn check_matrix(
    actual: impl IntoIterator<Item = Complex64>,
    expected: &[[f64; 2]],
    tolerance: f64,
) {
    let actual: Vec<_> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (value, [real, imaginary]) in actual.into_iter().zip(expected) {
        assert!(
            (value.real - real).hypot(value.imaginary - imaginary) <= tolerance,
            "Rust {value:?}, Python {real} + {imaginary}i"
        );
    }
}

fn check_result(result: &SimulationResult, expected: &ResultReference, size: f64) -> ExampleResult {
    assert_eq!(result.dims, expected.dims);
    assert_eq!(result.times_ns, expected.times_ns);
    check_matrix(
        result.density.density().iter().copied(),
        &expected.density,
        1e-5,
    );
    let state = result.cat_code_state(STORAGE, size)?;
    check_matrix(
        state.density_matrix.into_iter().flatten(),
        &expected.code_density,
        1e-5,
    );
    close(state.leakage, expected.leakage, 1e-5);
    let fock = result.code_state(STORAGE)?;
    check_matrix(
        fock.density_matrix.into_iter().flatten(),
        &expected.fock_density,
        1e-5,
    );
    close(fock.leakage, expected.fock_leakage, 1e-5);
    let populations = result.level_populations(STORAGE).unwrap();
    let photons: f64 = populations
        .iter()
        .enumerate()
        .map(|(n, p)| n as f64 * p)
        .sum();
    let parity: f64 = populations
        .iter()
        .enumerate()
        .map(|(n, p)| if n % 2 == 0 { *p } else { -*p })
        .sum();
    close(photons, expected.photons, 1e-4);
    close(parity, expected.parity, 1e-4);
    println!("  {photons:.3} photons, parity {parity:.3}");
    println!(
        "  code states: leakage {:.4}, coherence {:.3}",
        state.leakage, state.density_matrix[0][1].real
    );
    Ok(())
}

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/stabilized_cat.json"))?;
    let target = Target::from_json(reference.target.to_string())?;
    let levels = [reference.held.dims[0] as i64, reference.held.dims[1] as i64];
    let physics = CpuProgramOptions {
        level_counts: &levels,
        qudit_frequency_hz: &reference.frequency_hz,
        anharmonicity_hz: &reference.anharmonicity_hz,
        t1_ns: &reference.t1_ns,
        t2_ns: &reference.t2_ns,
        thermal_populations: &reference.thermal,
        drive_scale_rad_per_ns: &reference.drive_scale,
        ..Default::default()
    };
    let full = hold(&target, &reference)?;
    let held = simulate(
        &full,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[STORAGE, BUFFER],
                two_photon_couplings: &[TwoPhotonCoupling {
                    storage: STORAGE,
                    buffer: BUFFER,
                    strength_hz: 0.0,
                    pump_hz_per_amplitude: reference.g2_hz,
                }],
                ..physics
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    println!("Modeled buffer: {:?}", held.dims);
    check_result(&held, &reference.held, reference.photons)?;

    let storage = Kernel::new("hold_storage", &target, |k| {
        let storage = k.qudit(STORAGE)?;
        let mut drive = k.drive_line(&storage)?;
        k.wait(&mut drive, NS.checked_scale(HOLD_NS)?)
    })?;
    let scheduled = compile(&storage, &CompileOptions::default())?.lower(&[])?;
    let jump = eliminated_cat_jump(
        reference.held.dims[0],
        reference.g2_hz,
        reference.buffer_amplitude * reference.drive_scale[1] / 2.0,
        reference.t1_ns[1],
    )?;
    let eliminated = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[STORAGE],
                collapse_operators: &[CollapseOperator {
                    carrier: STORAGE,
                    entries: &jump,
                }],
                ..physics
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    println!("Eliminated buffer: {:?}", eliminated.dims);
    check_result(&eliminated, &reference.eliminated, reference.photons)?;
    stabilized_cat_fill::verify(
        &reference.pump_fill,
        reference.buffer_amplitude,
        reference.g2_hz,
        reference.photons,
    )
}
