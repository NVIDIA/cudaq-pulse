// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile readout and feedback, then simulate measurement-conditioned reset.

use std::f64::consts::PI;

use cudaq_pulse::{
    BuildResult, CompileOptions, IrLevel, Kernel, KernelBuilder, NS, Target, Waveform, compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde_json::json;

fn drag_pulse(kernel: &mut KernelBuilder<'_>, amplitude: f64) -> BuildResult<Waveform> {
    kernel.drag(
        NS.checked_scale(20.0)?,
        amplitude,
        NS.checked_scale(5.0)?,
        NS.checked_scale(0.25)?,
    )
}

fn probe(kernel: &mut KernelBuilder<'_>) -> BuildResult<Waveform> {
    kernel.square(NS.checked_scale(500.0)?, 0.05)
}

fn measure_single_qudit(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("measure_single_qudit", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let pulse = drag_pulse(kernel, 0.5)?;
        kernel.drive(&mut drive, pulse)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let envelope = probe(kernel)?;
        kernel.readout(&mut readout, envelope)?;
        Ok(())
    })
}

fn active_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let envelope = probe(kernel)?;
        let outcome = kernel.readout(&mut readout, envelope)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        // Retain the measurement and its conditional drive in the program.
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                let flip = kernel.square(NS.checked_scale(20.0)?, PI / 20.0)?;
                kernel.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    })
}

fn repeated_measurement(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("repeated_measurement", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half_flip = drag_pulse(kernel, 0.25)?;
        kernel.repeat(0, 5, 1, |kernel| {
            kernel.drive(&mut drive, half_flip)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let envelope = probe(kernel)?;
            kernel.readout(&mut readout, envelope)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            kernel.wait(&mut drive, NS.checked_scale(250.0)?)
        })
    })
}

fn ramsey_with_readout(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("ramsey_with_readout", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half_flip = drag_pulse(kernel, 0.25)?;
        kernel.drive(&mut drive, half_flip)?;
        kernel.wait(&mut drive, NS.checked_scale(100.0)?)?;
        kernel.drive(&mut drive, half_flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let envelope = probe(kernel)?;
        kernel.readout(&mut readout, envelope)?;
        Ok(())
    })
}

fn simulate_reset() -> ExampleResult {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "reset-demo",
        "model": {"kind": "transmon"},
        "qudits": [{"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8,
                    "t1_us": 0.0, "t2_star_us": 0.0}],
    }))?;
    let target = system.target()?;
    let reset = active_reset(&target)?;
    let scheduled = compile(&reset, &CompileOptions::default())?.lower(&[])?;

    // The equal superposition has a 2-by-2 block of 0.5 in its density matrix.
    let mut initial_density = [Complex64::default(); 9];
    for cell in [0, 1, 3, 4] {
        initial_density[cell].real = 0.5;
    }
    let result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                anharmonicity_hz: &[-2e8],
                initial_density: &initial_density,
                ..CpuProgramOptions::default()
            },
            shots_count: Some(1000),
            seed: Some(7),
            ..SimOptions::default()
        },
    )?;
    assert_eq!(result.measurements.len(), 1);
    assert_eq!(
        result
            .records
            .as_ref()
            .expect("1000 shots were requested")
            .len(),
        1000
    );
    assert_eq!(result.branches.len(), 2);
    for branch in &result.branches {
        assert!((branch.probability - 0.5).abs() < 1e-12);
        println!(
            "  measured {:?}: p = {:.3}",
            branch.levels, branch.probability
        );
    }
    let ground = result.density.probability(0).expect("level 0 is simulated");
    assert!(ground > 0.99);
    println!("  final |0> population: {ground:.4}");
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let options = CompileOptions::default();

    println!("=== Measure single qubit ===");
    let measure = compile(&measure_single_qudit(&target)?, &options)?.lower(&[])?;
    let mlir = measure.mlir(IrLevel::Pulse)?;
    assert!(mlir.contains("pulse.readout") && mlir.contains(", iq "));
    print!("{mlir}");

    println!("\n=== Active reset (measurement-conditioned branch) ===");
    let reset = compile(&active_reset(&target)?, &options)?.lower(&[])?;
    let mlir = reset.mlir(IrLevel::Pulse)?;
    assert!(mlir.contains("pulse.is_set") && mlir.contains("scf.if"));
    print!("{mlir}");

    println!("\n=== Simulating it (CPU reference) ===");
    simulate_reset()?;

    println!("\n=== Repeated measurement (5 rounds) ===");
    let repeated = compile(&repeated_measurement(&target)?, &options)?.lower(&[])?;
    let mlir = repeated.mlir(IrLevel::Pulse)?;
    assert!(mlir.contains("scf.for") && mlir.contains("pulse.readout"));
    print!("{mlir}");

    println!("\n=== Ramsey with readout (100 ns delay) ===");
    let ramsey = compile(&ramsey_with_readout(&target)?, &options)?.lower(&[])?;
    assert_eq!(ramsey.duration_cycles()?, 1280);
    print!("{}", ramsey.mlir(IrLevel::Pulse)?);
    println!("  {} recorded ops", ramsey.metrics().op_count);
    Ok(())
}
