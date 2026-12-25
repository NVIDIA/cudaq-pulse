// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_1_SQRT_2;

use super::{
    BranchCoverage, Complex64, MAX_PROGRAM_DIMENSION, SimOptions, SimulationBackend,
    ensemble::dimensions, simulate,
};
use crate::{Error, Scheduled};

/// One-qubit operation metrics on levels 0 and 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QubitGateMetrics {
    /// One minus the average gate fidelity, including leakage.
    pub error: f64,
    /// Population lost from levels 0 and 1, averaged over the two basis inputs.
    pub leakage: f64,
    /// The identity probability after undoing the ideal operation.
    pub process_fidelity: f64,
    /// Probabilities of the X, Y and Z errors following the ideal operation.
    pub pauli_errors: [f64; 3],
}

fn inner(left: [Complex64; 2], right: [Complex64; 2]) -> Complex64 {
    let mut value = Complex64::default();
    for (a, b) in left.into_iter().zip(right) {
        value.real += a.real * b.real + a.imaginary * b.imaginary;
        value.imaginary += a.real * b.imaginary - a.imaginary * b.real;
    }
    value
}

/// Characterize one qudit's computational subspace against a row-major unitary.
///
/// Evolves the six Pauli eigenstates after applying the inverse ideal gate.
/// Initial states and shot sampling in `options` are replaced by these exact
/// ensemble runs. A nonzero `reference_turn_rad` is the phase the simulation
/// frame has gained on the desired output reference. It multiplies the
/// output matrix element ρ₀₁ by `exp(i * reference_turn_rad)`.
pub fn qubit_gate_metrics(
    program: &Scheduled,
    options: &SimOptions<'_>,
    ideal: [[Complex64; 2]; 2],
    reference_turn_rad: f64,
) -> Result<QubitGateMetrics, Error> {
    let dims = dimensions(&options.program)?;
    let [dimension] = dims[..] else {
        return Err(Error::InvalidSimulationInput(
            "qubit gate metrics require one physical carrier".into(),
        ));
    };
    if dimension < 2
        || dimension.checked_mul(dimension).is_none()
        || (matches!(options.backend, SimulationBackend::Cpu) && dimension > MAX_PROGRAM_DIMENSION)
    {
        return Err(Error::InvalidSimulationInput(
            "qubit gate metrics require a supported register with at least two levels".into(),
        ));
    }
    if !reference_turn_rad.is_finite() {
        return Err(Error::InvalidSimulationInput(
            "the gate output reference turn must be finite".into(),
        ));
    }
    let columns = [[ideal[0][0], ideal[1][0]], [ideal[0][1], ideal[1][1]]];
    let overlap = inner(columns[0], columns[1]);
    let unitary = columns
        .iter()
        .all(|&column| (inner(column, column).real - 1.0).abs() <= 1e-9)
        && overlap.real.hypot(overlap.imaginary) <= 1e-9;
    if !unitary {
        return Err(Error::InvalidSimulationInput(
            "the ideal qubit gate must be unitary".into(),
        ));
    }

    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let half = Complex64::new(FRAC_1_SQRT_2, 0.0);
    let eigenstates = [
        [[half, half], [half, Complex64::new(-FRAC_1_SQRT_2, 0.0)]],
        [
            [half, Complex64::new(0.0, FRAC_1_SQRT_2)],
            [half, Complex64::new(0.0, -FRAC_1_SQRT_2)],
        ],
        [[one, zero], [zero, one]],
    ];
    let mut initial = Vec::new();
    initial.try_reserve_exact(dimension).map_err(|_| {
        Error::InvalidSimulationInput("gate input state exceeds the available storage".into())
    })?;
    initial.resize(dimension, zero);
    let (sin, cos) = reference_turn_rad.sin_cos();
    let mut survival = 0.0;
    let mut transfer = [0.0; 3];
    for (axis, pair) in eigenstates.into_iter().enumerate() {
        for (sign, eigenstate) in [1.0, -1.0].into_iter().zip(pair) {
            // The columns of the ideal gate give its inverse action by inner products.
            initial[0] = inner(columns[0], eigenstate);
            initial[1] = inner(columns[1], eigenstate);
            let state = simulate(
                program,
                &SimOptions {
                    program: super::CpuProgramOptions {
                        initial_density: &[],
                        ..options.program
                    },
                    initial_state_vector: Some(&initial),
                    branches: BranchCoverage::All,
                    shots_count: None,
                    ..*options
                },
            )?
            .density;
            let matrix = state.density();
            let ground = matrix[0].real;
            let excited = matrix[dimension + 1].real;
            let off = matrix[1];
            let pauli = [
                2.0 * (off.real * cos - off.imaginary * sin),
                -2.0 * (off.real * sin + off.imaginary * cos),
                ground - excited,
            ];
            survival += (ground + excited) / 6.0;
            transfer[axis] += sign * pauli[axis] / 2.0;
        }
    }
    // The Pauli twirl transforms the transfer diagonal [survival, x, y, z].
    let [x, y, z] = transfer;
    let process_fidelity = (survival + x + y + z) / 4.0;
    Ok(QubitGateMetrics {
        error: 1.0 - (2.0 * process_fidelity + survival) / 3.0,
        leakage: 1.0 - survival,
        process_fidelity,
        pauli_errors: [
            (survival + x - y - z) / 4.0,
            (survival - x + y - z) / 4.0,
            (survival - x - y + z) / 4.0,
        ],
    })
}
