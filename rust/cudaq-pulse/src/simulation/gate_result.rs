// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{array, cell::OnceCell, collections::BTreeMap, ops::Deref};

use super::{
    Complex64, SimOptions, SimulationResult, TwoQubitGateMetrics, conjugate,
    coupling_operator::OperatorTiming,
    ensemble::{simulate_resolved, sweep_offset, sweep_rows},
    gate_reference_turns, multiply,
    qubit_gate::inner,
    simulate,
    two_qubit_gate::{computational_map, pauli_probability, pauli_transfer},
};
use crate::{Argument, CompileError, CompiledKernel, Error, Gate, Scheduled};

/// A named or row-major ideal operation on the computational subspace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateUnitary {
    /// A gate from the shared CUDA-Q Pulse gate inventory.
    Named(Gate),
    /// A one-qubit unitary in basis order.
    OneQubit([[Complex64; 2]; 2]),
    /// A two-qubit unitary, with the first simulated mode varying fastest.
    TwoQubit([[Complex64; 4]; 4]),
}

impl From<Gate> for GateUnitary {
    fn from(gate: Gate) -> Self {
        Self::Named(gate)
    }
}

impl From<[[Complex64; 2]; 2]> for GateUnitary {
    fn from(unitary: [[Complex64; 2]; 2]) -> Self {
        Self::OneQubit(unitary)
    }
}

impl From<[[Complex64; 4]; 4]> for GateUnitary {
    fn from(unitary: [[Complex64; 4]; 4]) -> Self {
        Self::TwoQubit(unitary)
    }
}

/// An ensemble whose schedule and options remain available for gate analysis.
/// The first metric builds the computational process map, which later metrics
/// reuse regardless of the ideal gate. The result borrows any host callbacks
/// and custom simulation data through its original options.
pub struct GateMetricsResult<'a> {
    result: SimulationResult,
    origin: Option<(GateProgram<'a>, SimOptions<'a>)>,
    map: OnceCell<GateMap>,
}

enum GateProgram<'a> {
    Borrowed(&'a Scheduled),
    Owned(Box<Scheduled>),
}

impl AsRef<Scheduled> for GateProgram<'_> {
    fn as_ref(&self) -> &Scheduled {
        match self {
            Self::Borrowed(program) => program,
            Self::Owned(program) => program,
        }
    }
}

/// Simulate a concrete schedule and retain the context for lazy gate analysis.
pub fn simulate_for_gate_metrics<'a>(
    program: &'a Scheduled,
    options: &SimOptions<'a>,
) -> Result<GateMetricsResult<'a>, Error> {
    GateMetricsResult::simulate(GateProgram::Borrowed(program), options)
}

impl Deref for GateMetricsResult<'_> {
    type Target = SimulationResult;

    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

impl<'a> GateMetricsResult<'a> {
    fn simulate(program: GateProgram<'a>, options: &SimOptions<'a>) -> Result<Self, Error> {
        Ok(Self {
            result: simulate(program.as_ref(), options)?,
            origin: Some((program, *options)),
            map: OnceCell::new(),
        })
    }

    /// Mean gate infidelity against the ideal unitary, including population loss.
    #[doc = include_str!("../python_links/simulation/GateMetricsResult/gate_error.md")]
    pub fn gate_error(&self, gate: impl Into<GateUnitary>) -> Result<f64, Error> {
        let map = self.process_map()?;
        match (map, gate.into().resolve()?) {
            (GateMap::One(columns), GateUnitary::OneQubit(unitary)) => {
                gate_error::<2, 4>(columns, unitary)
            }
            (GateMap::Two(columns), GateUnitary::TwoQubit(unitary)) => {
                gate_error::<4, 16>(columns, unitary)
            }
            _ => Err(wrong_gate_size()),
        }
    }

    /// Mean population lost from levels 0 and 1 of every simulated carrier.
    #[doc = include_str!("../python_links/simulation/GateMetricsResult/leakage.md")]
    pub fn leakage(&self) -> Result<f64, Error> {
        let survival = match self.process_map()? {
            GateMap::One(columns) => survival::<2, 4>(columns),
            GateMap::Two(columns) => survival::<4, 16>(columns),
        };
        Ok(1.0 - survival)
    }

    /// Nonidentity Pauli probabilities of the run after undoing the ideal unitary.
    #[doc = include_str!("../python_links/simulation/GateMetricsResult/pauli_error.md")]
    pub fn pauli_error(
        &self,
        gate: impl Into<GateUnitary>,
    ) -> Result<BTreeMap<&'static str, f64>, Error> {
        let map = self.process_map()?;
        match (map, gate.into().resolve()?) {
            (GateMap::One(columns), GateUnitary::OneQubit(unitary)) => {
                pauli_error::<2, 4>(columns, unitary, &["X", "Y", "Z"])
            }
            (GateMap::Two(columns), GateUnitary::TwoQubit(unitary)) => {
                pauli_error::<4, 16>(columns, unitary, &TwoQubitGateMetrics::PAULI_LABELS)
            }
            _ => Err(wrong_gate_size()),
        }
    }

    /// Select branches for state analysis, clearing the whole-program gate context.
    pub fn postselect(&self, keep: impl FnMut(&super::Branch) -> bool) -> Result<Self, Error> {
        Ok(Self {
            result: self.result.postselect(keep)?,
            origin: None,
            map: OnceCell::new(),
        })
    }

    /// Take ownership of the density and records without the borrowed gate context.
    pub fn into_result(self) -> SimulationResult {
        self.result
    }

    fn process_map(&self) -> Result<&GateMap, Error> {
        if let Some(map) = self.map.get() {
            return Ok(map);
        }
        let (program, options) = self.origin.as_ref().ok_or_else(|| {
            Error::UnsupportedGateMetrics(
                "this result holds no program to read gate_error, leakage or pauli_error from: a \
                 post-selected result keeps none; read them on the result simulate returned"
                    .into(),
            )
        })?;
        let program = program.as_ref();
        let prepared = super::defaults::with_simulation_options(
            program,
            options,
            |program, options, cat, _, operator_timing| {
                if cat.is_some_and(|cat| cat.buffer() == crate::system::CatBuffer::Eliminated) {
                    return Err(Error::UnsupportedGateMetrics(
                        "gate metrics are unavailable with eliminated cat buffers".into(),
                    ));
                }
                GateMap::read(program, options, &self.result.dims, operator_timing)
            },
        )?;
        let _ = self.map.set(prepared);
        Ok(self.map.get().expect("initialized gate process map"))
    }
}

/// Simulation results and cached gate analyses over a row-major argument grid.
pub struct GateMetricsSweep<'a> {
    shape: Vec<usize>,
    members: Vec<GateMetricsResult<'a>>,
}

/// Specialize and simulate each argument row, retaining each concrete schedule
/// for lazy gate analysis. Callback and custom model data stay borrowed.
pub fn simulate_sweep_for_gate_metrics<'a, A: AsRef<[Argument]>>(
    program: &CompiledKernel,
    shape: &[usize],
    arguments: impl IntoIterator<Item = A>,
    options: &SimOptions<'a>,
) -> Result<GateMetricsSweep<'a>, CompileError> {
    super::ensemble::validate_accuracy(options)?;
    super::ensemble::validate_time_step(options)?;
    let options = SimOptions {
        accuracy: None,
        ..*options
    };
    let members = sweep_rows(shape, arguments)?
        .into_iter()
        .map(|args| {
            let schedule = program.lower(args.as_ref())?;
            Ok(GateMetricsResult::simulate(
                GateProgram::Owned(Box::new(schedule)),
                &options,
            )?)
        })
        .collect::<Result<_, CompileError>>()?;
    Ok(GateMetricsSweep {
        shape: shape.to_vec(),
        members,
    })
}

impl<'a> GateMetricsSweep<'a> {
    /// Extent of each sweep axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of members in the sweep.
    pub fn size(&self) -> usize {
        self.members.len()
    }

    /// Number of sweep axes.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Results in row-major order.
    pub fn members(&self) -> &[GateMetricsResult<'a>] {
        &self.members
    }

    /// A member by its index on each sweep axis.
    pub fn get(&self, index: &[usize]) -> Option<&GateMetricsResult<'a>> {
        self.members.get(sweep_offset(&self.shape, index)?)
    }

    /// Each member's infidelity against the same ideal gate, in row-major order.
    #[doc = include_str!("../python_links/simulation/GateMetricsSweep/gate_error.md")]
    pub fn gate_error(&self, gate: impl Into<GateUnitary>) -> Result<Vec<f64>, Error> {
        let gate = gate.into();
        self.members
            .iter()
            .map(|member| member.gate_error(gate))
            .collect()
    }

    /// Each member's leakage in row-major order.
    #[doc = include_str!("../python_links/simulation/GateMetricsSweep/leakage.md")]
    pub fn leakage(&self) -> Result<Vec<f64>, Error> {
        self.members
            .iter()
            .map(GateMetricsResult::leakage)
            .collect()
    }

    /// Row-major vectors of error probabilities for each nonidentity Pauli label.
    #[doc = include_str!("../python_links/simulation/GateMetricsSweep/pauli_error.md")]
    pub fn pauli_error(
        &self,
        gate: impl Into<GateUnitary>,
    ) -> Result<BTreeMap<&'static str, Vec<f64>>, Error> {
        let gate = gate.into();
        let mut probabilities = BTreeMap::new();
        for member in &self.members {
            for (label, probability) in member.pauli_error(gate)? {
                probabilities
                    .entry(label)
                    .or_insert_with(|| Vec::with_capacity(self.size()))
                    .push(probability);
            }
        }
        Ok(probabilities)
    }
}

enum GateMap {
    One(Box<[[Complex64; 4]; 4]>),
    Two(Box<[[Complex64; 16]; 16]>),
}

impl GateMap {
    fn read(
        program: &Scheduled,
        options: &SimOptions<'_>,
        dims: &[usize],
        operator_timing: OperatorTiming,
    ) -> Result<Self, Error> {
        let turns = gate_reference_turns(program, &options.program)?;
        let phase = |turn: f64| {
            let (sine, cosine) = turn.sin_cos();
            Complex64::new(cosine, -sine)
        };
        let one = Complex64::new(1.0, 0.0);
        match (dims, turns.as_slice()) {
            ([levels], [turn]) if *levels >= 2 => Ok(Self::One(Box::new(read_map::<2, 4>(
                program,
                options,
                *levels,
                [0, 1],
                [one, phase(*turn)],
                operator_timing,
            )?))),
            ([first, second], [a, b]) if *first >= 2 && *second >= 2 => {
                let (a, b) = (phase(*a), phase(*b));
                Ok(Self::Two(Box::new(read_map::<4, 16>(
                    program,
                    options,
                    first * second,
                    [0, 1, *first, first + 1],
                    [one, a, b, multiply(a, b)],
                    operator_timing,
                )?)))
            }
            _ => Err(Error::UnsupportedGateMetrics(
                "gate metrics require one or two carriers with at least two levels each".into(),
            )),
        }
    }
}

fn read_map<const D: usize, const E: usize>(
    program: &Scheduled,
    options: &SimOptions<'_>,
    dimension: usize,
    indices: [usize; D],
    frames: [Complex64; D],
    operator_timing: OperatorTiming,
) -> Result<[[Complex64; E]; E], Error> {
    let mut initial = vec![Complex64::default(); dimension];
    let options = SimOptions {
        program: super::CpuProgramOptions {
            initial_density: &[],
            ..options.program
        },
        branches: super::BranchCoverage::All,
        shots_count: None,
        accuracy: None,
        iq: false,
        retain_callback_iq: false,
        ..*options
    };
    computational_map::<D, E>(|input| {
        for (index, amplitude) in indices.into_iter().zip(input) {
            initial[index] = amplitude;
        }
        let evolved = simulate_resolved(
            program,
            &SimOptions {
                initial_state_vector: Some(&initial),
                ..options
            },
            false,
            false,
            None,
            operator_timing,
        )?;
        Ok(array::from_fn(|cell| {
            let row = cell / D;
            let col = cell % D;
            let value = evolved.density.density()[indices[row] * dimension + indices[col]];
            multiply(multiply(frames[row], value), conjugate(frames[col]))
        }))
    })
}

impl GateUnitary {
    fn resolve(self) -> Result<Self, Error> {
        let Self::Named(gate) = self else {
            return Ok(self);
        };
        let real = |value| Complex64::new(value, 0.0);
        let imaginary = |value| Complex64::new(0.0, value);
        let [zero, one, minus] = [real(0.0), real(1.0), real(-1.0)];
        let (sine, cosine) = std::f64::consts::FRAC_PI_4.sin_cos();
        let diagonal = |last| [[one, zero], [zero, last]];
        Ok(Self::OneQubit(match gate {
            Gate::X => [[zero, one], [one, zero]],
            Gate::X90 => [
                [real(cosine), imaginary(-sine)],
                [imaginary(-sine), real(cosine)],
            ],
            Gate::Y => [[zero, imaginary(-1.0)], [imaginary(1.0), zero]],
            Gate::Y90 => [[real(cosine), real(-sine)], [real(sine), real(cosine)]],
            Gate::Z => diagonal(minus),
            Gate::S => diagonal(imaginary(1.0)),
            Gate::T => diagonal(Complex64::new(cosine, sine)),
            Gate::Cz => {
                return Ok(Self::TwoQubit([
                    [one, zero, zero, zero],
                    [zero, one, zero, zero],
                    [zero, zero, one, zero],
                    [zero, zero, zero, minus],
                ]));
            }
            Gate::Readout => {
                return Err(Error::InvalidSimulationInput(
                    "readout has no ideal unitary on the computational subspace".into(),
                ));
            }
        }))
    }
}

fn wrong_gate_size() -> Error {
    Error::InvalidSimulationInput("the ideal gate has a different size from the process map".into())
}

fn undo_gate<const D: usize, const E: usize>(
    columns: &[[Complex64; E]; E],
    unitary: [[Complex64; D]; D],
) -> Result<[[Complex64; E]; E], Error> {
    let rows_are_unitary = unitary.iter().enumerate().all(|(i, &row)| {
        (inner(row, row).real - 1.0).abs() <= 1e-9
            && unitary[..i].iter().all(|&other| {
                let overlap = inner(other, row);
                overlap.real.hypot(overlap.imaginary) <= 1e-9
            })
    });
    if !rows_are_unitary {
        return Err(Error::InvalidSimulationInput(
            "the ideal gate must be unitary".into(),
        ));
    }
    Ok(array::from_fn(|input| {
        let row = unitary[input / D].map(conjugate);
        let col = unitary[input % D];
        let mut output = [Complex64::default(); E];
        for (index, column) in columns.iter().enumerate() {
            let weight = multiply(row[index / D], col[index % D]);
            for (sum, &value) in output.iter_mut().zip(column) {
                let term = multiply(weight, value);
                sum.real += term.real;
                sum.imaginary += term.imaginary;
            }
        }
        output
    }))
}

fn survival<const D: usize, const E: usize>(columns: &[[Complex64; E]; E]) -> f64 {
    let mut kept = 0.0;
    for input in 0..D {
        for output in 0..D {
            kept += columns[input * (D + 1)][output * (D + 1)].real;
        }
    }
    kept / D as f64
}

fn gate_error<const D: usize, const E: usize>(
    columns: &[[Complex64; E]; E],
    unitary: [[Complex64; D]; D],
) -> Result<f64, Error> {
    let after = undo_gate(columns, unitary)?;
    let process = (0..E).map(|i| after[i][i].real).sum::<f64>() / E as f64;
    Ok(1.0 - (D as f64 * process + survival::<D, E>(columns)) / (D + 1) as f64)
}

fn pauli_error<const D: usize, const E: usize>(
    columns: &[[Complex64; E]; E],
    unitary: [[Complex64; D]; D],
    labels: &[&'static str],
) -> Result<BTreeMap<&'static str, f64>, Error> {
    let after = undo_gate(columns, unitary)?;
    let transfer = pauli_transfer::<D, E>(&after);
    Ok(labels
        .iter()
        .enumerate()
        .map(|(index, &label)| (label, pauli_probability(&transfer, index + 1)))
        .collect())
}
