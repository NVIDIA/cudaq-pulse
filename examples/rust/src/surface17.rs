// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical metadata and the drive-only Surface-17 cycle.

use crate::{ExampleResult, control_systems_compared::Fixture};
use cudaq_pulse::{
    BuildResult, CompileOptions, Gate, NS, Schedule, Scheduled, Target, compile, kernel,
    system::{Calibration, PhysicalQudit, QuantumSystem},
};

/// Load the inline chip description from the Python system parity corpus.
pub fn physical_system() -> ExampleResult<QuantumSystem> {
    let system = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))?;
    Ok(QuantumSystem::from_dict(&system)?)
}

pub fn qudit_by_label<'a>(
    system: &'a QuantumSystem,
    label: &str,
) -> ExampleResult<&'a PhysicalQudit> {
    system
        .qudits()
        .values()
        .find(|qudit| qudit.label == label)
        .ok_or_else(|| format!("missing Surface-17 qudit {label}").into())
}

pub fn x1_d2_cz(system: &QuantumSystem) -> ExampleResult<&Calibration> {
    let x1 = qudit_by_label(system, "X1")?;
    let d2 = qudit_by_label(system, "D2")?;
    system
        .coupling(x1.index, d2.index)
        .and_then(|pair| pair.calibrations.iter().find(|pulse| pulse.gate == "cz"))
        .ok_or_else(|| "missing X1–D2 CZ calibration".into())
}

/// Print the CZ pair labels in the physical execution order.
pub fn print_cz_steps(system: &QuantumSystem, fixture: &Fixture) {
    for (index, layer) in fixture.cz_layers.iter().enumerate() {
        let pairs: Vec<_> = layer
            .iter()
            .map(|&(aux, data)| {
                format!(
                    "{}-{}",
                    system.qudits()[&(aux as i64)].label,
                    system.qudits()[&(data as i64)].label
                )
            })
            .collect();
        println!("CZ step {}: {}", index + 1, pairs.join(", "));
    }
}

/// Record the calibrated drives and reserved CZ slots for one Surface-17 cycle.
#[kernel]
fn code_cycle(fixture: &Fixture) -> BuildResult<()> {
    let mut lines = Vec::new();
    let mut pi = Vec::new();
    let mut half_pi = Vec::new();
    for index in 0..17 {
        let qudit = qudit(index)?;
        let line = drive_line(&qudit)?;
        pi.push(drive_calibration(&line, Gate::X, [0, 1])?);
        half_pi.push(drive_calibration(&line, Gate::X90, [0, 1])?);
        lines.push(line);
    }

    let cz_slot = NS.checked_scale(fixture.cz_ns)?;
    let data = 0..9;
    for (auxiliaries, basis_change, steps) in [(13..17, 0..0, 0..4), (9..13, 0..9, 4..8)] {
        for index in auxiliaries.clone().chain(basis_change.clone()) {
            drive_calibrated(&mut lines[index], half_pi[index])?;
        }
        for (slot, layer) in fixture.cz_layers[steps].iter().enumerate() {
            sync(&mut lines.iter_mut().map(Into::into).collect::<Vec<_>>())?;
            // The calibration reserves each flux CZ's 98 ns slot.
            for &(aux, data) in layer {
                wait(&mut lines[aux], cz_slot.clone())?;
                wait(&mut lines[data], cz_slot.clone())?;
            }
            if slot == 1 {
                sync(&mut lines.iter_mut().map(Into::into).collect::<Vec<_>>())?;
                for index in data.clone() {
                    drive_calibrated(&mut lines[index], pi[index])?;
                }
            }
        }
        sync(&mut lines.iter_mut().map(Into::into).collect::<Vec<_>>())?;
        for index in auxiliaries.chain(basis_change) {
            drive_calibrated(&mut lines[index], half_pi[index])?;
        }
        sync(&mut lines.iter_mut().map(Into::into).collect::<Vec<_>>())?;
    }
    Ok(())
}

/// Compile the cycle with the timing from the Surface-17 example.
pub fn surface_code_cycle(target: &Target, fixture: &Fixture) -> ExampleResult<Scheduled> {
    let cycle = code_cycle(target, fixture)?;
    let options = CompileOptions {
        schedule: Schedule::Alap,
        passes: &[],
        check_program_limits: false,
        ..CompileOptions::default()
    };
    Ok(compile(&cycle, &options)?.lower(&[])?)
}
