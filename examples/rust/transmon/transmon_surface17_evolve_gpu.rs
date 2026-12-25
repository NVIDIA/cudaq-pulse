// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evolve the coupled X1–D2 pair on an NVIDIA GPU. Pass `--cpu` to use the CPU.

use cudaq_pulse::{CompileOptions, EventKind, Gate, Kernel, NS, compile};
use cudaq_pulse::{
    gpu::GpuRuntime,
    simulation::{CpuProgramOptions, SimOptions, SimulationBackend, SimulationResult, simulate},
    system::Coupling,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

const D2: usize = 1;
const X1: usize = 9;
const LEVELS: usize = 3;

fn evolve_pair(backend: SimulationBackend<'_>) -> ExampleResult<SimulationResult> {
    let target = transmon_target()?;
    let kernel = Kernel::new("evolve_pair", &target, |builder| {
        let x1 = builder.qudit(X1 as i64)?;
        let d2 = builder.qudit(D2 as i64)?;
        let mut auxiliary = builder.drive_line(&x1)?;
        let mut data = builder.drive_line(&d2)?;
        let half_flip = auxiliary.calibration(builder, Gate::X90, [0, 1])?;
        let flip = data.calibration(builder, Gate::X, [0, 1])?;
        builder.drive_calibrated(&mut auxiliary, half_flip)?;
        builder.drive_calibrated(&mut data, flip)?;
        builder.sync(&mut [(&mut auxiliary).into(), (&mut data).into()])?;

        // The published X1–D2 CZ calibration reserves a 98 ns slot.
        let cz_slot = NS.checked_scale(98.0)?;
        builder.wait(&mut auxiliary, cz_slot.clone())?;
        builder.wait(&mut data, cz_slot)
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(scheduled.duration()?, NS.checked_scale(138.0)?);
    let events = scheduled.events(10_000)?;
    let timed: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) => Some((kind.as_str(), *qudit, start, *duration)),
            _ => None,
        })
        .collect();
    assert_eq!(
        timed,
        [
            ("drive", X1 as i64, 0, 80),
            ("drive", D2 as i64, 0, 80),
            ("wait", X1 as i64, 80, 196),
            ("wait", D2 as i64, 80, 196),
        ]
    );

    // The Python model supplies these rotating frequencies and decay values
    // for the selected pair. The calibrated drive tones come from the target.
    let mut qudit_frequency_hz = [0.0; X1 + 1];
    [qudit_frequency_hz[D2], qudit_frequency_hz[X1]] =
        [3_993_965_140.534_284, 6_097_016_264.128_36];
    let mut anharmonicity_hz = [0.0; X1 + 1];
    [anharmonicity_hz[D2], anharmonicity_hz[X1]] =
        [-183_994_047.384_973_88, -169_997_290.159_458_37];
    let mut t1_ns = [0.0; X1 + 1];
    [t1_ns[D2], t1_ns[X1]] = [33_000.0, 12_400.0];
    let mut t2_ns = [0.0; X1 + 1];
    [t2_ns[D2], t2_ns[X1]] = [13_500.0, 5_600.0];
    let mut thermal_populations = [0.0; X1 + 1];
    [thermal_populations[D2], thermal_populations[X1]] = [0.007, 0.002];
    let options = CpuProgramOptions {
        modes: &[D2 as i64, X1 as i64],
        level_counts: &[LEVELS as i64; X1 + 1],
        qudit_frequency_hz: &qudit_frequency_hz,
        anharmonicity_hz: &anharmonicity_hz,
        t1_ns: &t1_ns,
        t2_ns: &t2_ns,
        thermal_populations: &thermal_populations,
        drive_scale_rad_per_ns: &[1.0; X1 + 1],
        couplings: &[Coupling {
            qudits: [X1 as i64, D2 as i64],
            strength_hz: Some(5_918_429.535_635_205),
            calibrations: vec![],
        }],
        ..Default::default()
    };
    Ok(simulate(
        &scheduled,
        &SimOptions {
            program: options,
            dt_ns: Some(0.02),
            backend,
            ..Default::default()
        },
    )?)
}

fn trace(result: &SimulationResult) -> f64 {
    let density = &result.density;
    (0..density.dimension())
        .map(|level| density.probability(level).unwrap())
        .sum()
}

fn main() -> ExampleResult {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let runtime = match arguments.as_slice() {
        [] => Some(GpuRuntime::load()?),
        [mode] if mode == "--cpu" => None,
        _ => return Err("usage: transmon_surface17_evolve_gpu [--cpu]".into()),
    };
    let result = evolve_pair(
        runtime
            .as_ref()
            .map_or(SimulationBackend::Cpu, SimulationBackend::Gpu),
    )?;
    let dimension = result.density.dimension();
    println!("=== Final state: qudits [{D2}, {X1}], shape ({dimension}, {dimension}) ===");
    println!("Density-matrix trace: {:.8}", trace(&result));
    let x1 = result.level_populations(X1 as i64).unwrap()[1];
    let d2 = result.level_populations(D2 as i64).unwrap()[1];
    println!("  P(X1 excited) = {x1:.4}");
    println!("  P(D2 excited) = {d2:.4}");
    Ok(())
}

#[test]
fn cpu_matches_python_reference() -> ExampleResult {
    let result = evolve_pair(SimulationBackend::Cpu)?;
    assert_eq!(result.density.dimension(), LEVELS * LEVELS);
    assert!((trace(&result) - 1.0).abs() < 1e-9);
    let x1 = result.level_populations(X1 as i64).unwrap()[1];
    let d2 = result.level_populations(D2 as i64).unwrap()[1];
    assert!((x1 - 0.494_417_028_320_212_9).abs() < 1e-6, "X1: {x1}");
    assert!((d2 - 0.988_980_212_135_709_7).abs() < 1e-6, "D2: {d2}");
    Ok(())
}
