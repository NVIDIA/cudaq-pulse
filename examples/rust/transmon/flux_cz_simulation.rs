// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use cudaq_pulse::{
    Scheduled,
    simulation::{Complex64, CpuProgramOptions, FluxTuningPoint, SampledFluxTuning},
    system::Coupling,
};
use serde_json::Value;

const DATA: usize = 3;
const AUX: usize = 10;
const MODES: [i64; 2] = [DATA as i64, AUX as i64];
pub(super) const COMP: [usize; 4] = [0, 1, 3, 4];
const DIM: usize = 9;
const LEVEL_COUNTS: [i64; AUX + 1] = [3; AUX + 1];
const CZ: [f64; 4] = [1.0, 1.0, 1.0, -1.0];

type ExampleResult<T> = Result<T, Box<dyn std::error::Error>>;
type State = [Complex64; DIM];
type Density = [Complex64; DIM * DIM];

pub(super) fn fixture() -> Result<Value, serde_json::Error> {
    serde_json::from_str(include_str!(
        "../../../tests/parity/transmon_surface17_flux_cz.json"
    ))
}

pub(super) struct FluxCalibration {
    points: [Vec<FluxTuningPoint>; 2],
    couplings: [Coupling; 1],
    frequencies: [f64; AUX + 1],
    alphas: [f64; AUX + 1],
    t1: [f64; AUX + 1],
    t2: [f64; AUX + 1],
    thermal: [f64; AUX + 1],
}

impl FluxCalibration {
    pub(super) fn from_fixture(fixture: &Value) -> Self {
        let points = [0, 1].map(|i| {
            fixture["tuning"][i]
                .as_array()
                .expect("fixture tuning samples")
                .iter()
                .map(|row| FluxTuningPoint {
                    amplitude: number(&row[0]),
                    frequency_hz: number(&row[1]),
                    anharmonicity_hz: number(&row[2]),
                })
                .collect()
        });
        Self {
            points,
            couplings: [Coupling {
                qudits: MODES,
                strength_hz: Some(number(&fixture["strength_hz"])),
                calibrations: Vec::new(),
            }],
            frequencies: carrier_values(&fixture["frequency_hz"]),
            alphas: carrier_values(&fixture["anharmonicity_hz"]),
            t1: carrier_values(&fixture["t1_ns"]),
            t2: carrier_values(&fixture["t2_ns"]),
            thermal: carrier_values(&fixture["thermal_populations"]),
        }
    }

    pub(super) fn tunings(&self) -> [SampledFluxTuning<'_>; 2] {
        std::array::from_fn(|i| SampledFluxTuning {
            carrier: MODES[i],
            points: &self.points[i],
        })
    }

    pub(super) fn options<'a>(
        &'a self,
        tunings: &'a [SampledFluxTuning<'a>],
    ) -> CpuProgramOptions<'a> {
        CpuProgramOptions {
            modes: &MODES,
            level_counts: &LEVEL_COUNTS,
            qudit_frequency_hz: &self.frequencies,
            anharmonicity_hz: &self.alphas,
            t1_ns: &self.t1,
            t2_ns: &self.t2,
            thermal_populations: &self.thermal,
            couplings: &self.couplings,
            flux_tunings: tunings,
            ..Default::default()
        }
    }
}

pub(super) fn ranked_pauli_errors(metrics: &GateMetrics) -> Vec<(String, f64)> {
    let labels = ["I", "X", "Y", "Z"];
    let mut errors = (1..16)
        .map(|p| {
            let label = format!("{}{}", labels[p / 4], labels[p % 4]);
            (label, metrics.pauli[p])
        })
        .collect::<Vec<_>>();
    errors.sort_by(|(a, x), (b, y)| {
        (y * 1e9)
            .round()
            .total_cmp(&(x * 1e9).round())
            .then(a.cmp(b))
    });
    errors
}

pub(super) fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .expect("Python flux CZ fixture contains a number")
}

fn carrier_values(value: &Value) -> [f64; AUX + 1] {
    let mut values = [0.0; AUX + 1];
    values[DATA] = number(&value[0]);
    values[AUX] = number(&value[1]);
    values
}

pub(super) fn basis(index: usize) -> State {
    let mut state = [Complex64::default(); DIM];
    state[index].real = 1.0;
    state
}

fn multiply(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.real * b.real - a.imaginary * b.imaginary,
        a.real * b.imaginary + a.imaginary * b.real,
    )
}

fn conjugate(z: Complex64) -> Complex64 {
    Complex64::new(z.real, -z.imaginary)
}

pub(super) fn evolve(
    program: &Scheduled,
    options: CpuProgramOptions<'_>,
    state: &State,
) -> ExampleResult<Density> {
    let initial_density: Density =
        std::array::from_fn(|i| multiply(state[i / DIM], conjugate(state[i % DIM])));
    // The flux samples are held for one cycle. Each RK4 step ends at or
    // within a sample interval, with 256 substeps per cycle for the fast shift.
    let steps = usize::try_from(program.duration_cycles()?)? * 256;
    let result = program.propagate_cpu(&CpuProgramOptions {
        initial_density: &initial_density,
        steps,
        ..options
    })?;
    Ok(result.density().try_into()?)
}

fn population(rho: &Density, i: usize) -> f64 {
    rho[i * (DIM + 1)].real
}

pub(super) fn cz_numbers(
    program: &Scheduled,
    options: CpuProgramOptions<'_>,
) -> ExampleResult<[f64; 4]> {
    let mut plus = [Complex64::default(); DIM];
    for i in COMP {
        plus[i].real = 0.5;
    }
    let rho = evolve(program, options, &plus)?;
    let phase = |i| {
        let z: Complex64 = rho[i * DIM];
        z.imaginary.atan2(z.real).to_degrees()
    };
    let data_phase = phase(COMP[1]);
    let aux_phase = phase(COMP[2]);
    let conditional = (phase(COMP[3]) - data_phase - aux_phase).rem_euclid(360.0);
    let excited = evolve(program, options, &basis(COMP[3]))?;
    let leakage = 1.0 - COMP.iter().map(|&i| population(&excited, i)).sum::<f64>();
    Ok([conditional, leakage, data_phase, aux_phase])
}

pub(super) fn swapped(program: &Scheduled, options: CpuProgramOptions<'_>) -> ExampleResult<f64> {
    Ok(population(
        &evolve(program, options, &basis(COMP[1]))?,
        COMP[2],
    ))
}

pub(super) struct GateMetrics {
    pub(super) error: f64,
    pub(super) leakage: f64,
    pub(super) pauli: [f64; 16],
}

/// Apply one two-qubit Pauli to a basis vector. The first letter is the
/// least-significant (data) qudit, in the Python gate-map convention.
fn pauli_image(label: usize, mut basis: usize) -> (usize, Complex64) {
    let mut factor = Complex64::new(1.0, 0.0);
    for (qubit, letter) in [label / 4, label % 4].into_iter().enumerate() {
        let bit = 1 << qubit;
        let sign = if basis & bit == 0 { 1.0 } else { -1.0 };
        match letter {
            1 => basis ^= bit,
            2 => {
                basis ^= bit;
                factor = multiply(factor, Complex64::new(0.0, sign));
            }
            3 => factor = multiply(factor, Complex64::new(sign, 0.0)),
            _ => {}
        }
    }
    (basis, factor)
}

pub(super) fn gate_metrics(
    program: &Scheduled,
    options: CpuProgramOptions<'_>,
    drive_hz: &[f64],
    drive_phase: [f64; 2],
) -> ExampleResult<GateMetrics> {
    let duration = program.duration()?.as_nanoseconds();
    let turns =
        [DATA, AUX].map(|q| TAU * (options.qudit_frequency_hz[q] - drive_hz[q]) * duration * 1e-9);
    let turns = [turns[0] - drive_phase[0], turns[1] - drive_phase[1]];
    let frame = (0..4)
        .map(|i| {
            let angle = -((i & 1) as f64 * turns[0] + (i >> 1) as f64 * turns[1]);
            Complex64::new(angle.cos(), angle.sin())
        })
        .collect::<Vec<_>>();

    // The computational map has 16 columns. Four basis inputs give the
    // diagonal columns, and two superpositions per pair give the coherences.
    let computational = |state: &State| -> ExampleResult<[Complex64; 16]> {
        let rho = evolve(program, options, state)?;
        Ok(std::array::from_fn(|i| {
            let row = i / 4;
            let col = i % 4;
            multiply(
                multiply(frame[row], rho[COMP[row] * DIM + COMP[col]]),
                conjugate(frame[col]),
            )
        }))
    };
    let mut columns = [[Complex64::default(); 16]; 16];
    for (i, &index) in COMP.iter().enumerate() {
        columns[i * 5] = computational(&basis(index))?;
    }
    for (i, &first) in COMP.iter().enumerate() {
        for (j, &second) in COMP.iter().enumerate().skip(i + 1) {
            let mut plus = [Complex64::default(); DIM];
            plus[first].real = FRAC_1_SQRT_2;
            plus[second].real = FRAC_1_SQRT_2;
            let real = computational(&plus)?;
            plus[second] = Complex64::new(0.0, FRAC_1_SQRT_2);
            let imag = computational(&plus)?;
            // E(|i><j|) = E(ρ+) + i E(ρi) - (1+i)(E(ρi,i)+E(ρj,j))/2.
            for k in 0..16 {
                let a = columns[i * 5][k];
                let b = columns[j * 5][k];
                let avg =
                    Complex64::new(0.5 * (a.real + b.real), 0.5 * (a.imaginary + b.imaginary));
                let off = Complex64::new(
                    real[k].real - avg.real - (imag[k].imaginary - avg.imaginary),
                    real[k].imaginary - avg.imaginary + (imag[k].real - avg.real),
                );
                columns[i * 4 + j][k] = off;
                columns[j * 4 + i][(k % 4) * 4 + k / 4] = conjugate(off);
            }
        }
    }
    let survival = (0..4)
        .flat_map(|i| (0..4).map(move |j| columns[i * 5][j * 5].real))
        .sum::<f64>()
        / 4.0;
    let process = columns
        .iter()
        .enumerate()
        .map(|(i, column)| CZ[i / 4] * CZ[i % 4] * column[i].real)
        .sum::<f64>()
        / 16.0;
    let error = 1.0 - (4.0 * process + survival) / 5.0;

    let pauli_fidelity: [f64; 16] = std::array::from_fn(|label| {
        let images = [0, 1, 2, 3].map(|i| pauli_image(label, i));
        let mut trace = 0.0;
        for (out_col, &(out_row, output)) in images.iter().enumerate() {
            for (in_col, &(in_row, input)) in images.iter().enumerate() {
                let element = columns[4 * in_row + in_col][4 * out_row + out_col];
                trace += CZ[in_row]
                    * CZ[in_col]
                    * multiply(multiply(conjugate(output), element), input).real;
            }
        }
        trace / 4.0
    });
    let anticommutes = |x, y| x != 0 && y != 0 && x != y;
    let pauli = std::array::from_fn(|a| {
        pauli_fidelity
            .iter()
            .enumerate()
            .map(|(b, fidelity)| {
                let odd = anticommutes(a / 4, b / 4) ^ anticommutes(a % 4, b % 4);
                if odd { -fidelity } else { *fidelity }
            })
            .sum::<f64>()
            / 16.0
    });
    Ok(GateMetrics {
        error,
        leakage: 1.0 - survival,
        pauli,
    })
}
