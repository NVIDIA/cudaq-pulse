// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPU integration for dense, small-register Lindblad intervals.

use std::{mem, slice, str};

use cudaq_pulse_sys as sys;

use crate::{
    Error, check_abi,
    module::{Buffer, check_status},
    system::{Coupling, ResidualZZ},
};

mod cat;
mod classical;
mod coarse_step;
mod code_state;
mod crosstalk;
mod ensemble;
mod iq;
mod qubit_gate;

pub use cat::{TwoPhotonCoupling, eliminated_cat_jump};
pub(crate) use classical::ClassicalStop;
pub use classical::{
    CallHandler, CallHandlerWithHistory, ClassicalHandler, ClassicalHandlerWithHistory,
};
pub use coarse_step::CoarseStepWarning;
pub use code_state::CodeState;
pub use crosstalk::ReadoutCrosstalk;
pub(crate) use crosstalk::SystemReadoutCrosstalk;
pub(crate) use crosstalk::readout_crosstalk_attributes;
pub(crate) use ensemble::Sampler;

pub use ensemble::{
    Branch, BranchCoverage, CallRecord, CallbackIqSample, CallbackIqShot, Measurement,
    ReadoutAssignment, SimOptions, SimulationBackend, SimulationResult, SweepResult, simulate,
    simulate_sweep,
};
pub use iq::{
    IqAmplifier, IqCallbackModel, IqReceiver, IqRelaxation, IqResonator, IqTrace, IqTransition,
    IqTransitionRelaxation, IqWindow, ReadoutIq, SquareIq, SquareIqModel,
};
pub use qubit_gate::{QubitGateMetrics, qubit_gate_metrics};

/// A complex-valued element of a density matrix or operator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    /// Real component.
    pub real: f64,
    /// Imaginary component.
    pub imaginary: f64,
}

impl Complex64 {
    /// Construct a complex value from its two components.
    pub const fn new(real: f64, imaginary: f64) -> Self {
        Self { real, imaginary }
    }
}

impl From<Complex64> for sys::cqp_complex_f64 {
    fn from(value: Complex64) -> Self {
        Self {
            real: value.real,
            imaginary: value.imaginary,
        }
    }
}

impl From<sys::cqp_complex_f64> for Complex64 {
    fn from(value: sys::cqp_complex_f64) -> Self {
        Self::new(value.real, value.imaginary)
    }
}

/// One interval with constant or sampled drive amplitudes.
#[derive(Clone, Copy, Debug)]
pub enum CpuInterval<'a> {
    /// Exact integration of the constant Lindbladian using its matrix exponential.
    Constant {
        /// Interval length in nanoseconds.
        duration_ns: f64,
        /// One coefficient per drive operator. Empty uses the static Hamiltonian.
        amplitudes: &'a [f64],
    },
    /// Runge-Kutta integration using samples at the start, middle and end of each step.
    Sampled {
        /// Duration of each integration step in nanoseconds.
        step_ns: f64,
        /// Number of steps in the interval.
        steps: usize,
        /// Coefficients in drive-operator, step and sample order.
        amplitudes: &'a [f64],
    },
}

impl From<CpuInterval<'_>> for sys::cqp_cpu_interval {
    fn from(interval: CpuInterval<'_>) -> Self {
        let (kind, time_ns, step_count, values) = match interval {
            CpuInterval::Constant {
                duration_ns,
                amplitudes,
            } => (sys::CQP_CPU_CONSTANT, duration_ns, 0, amplitudes),
            CpuInterval::Sampled {
                step_ns,
                steps,
                amplitudes,
            } => (sys::CQP_CPU_SAMPLED, step_ns, steps, amplitudes),
        };
        Self {
            kind,
            time_ns,
            step_count,
            coefficients: sys::cqp_span_f64 {
                data: values.as_ptr(),
                size: values.len(),
            },
        }
    }
}

/// The row-major dense operators and input state for one CPU simulation.
#[derive(Clone, Copy, Debug)]
pub struct CpuSimulation<'a> {
    /// Number of levels in the full register, from one through four.
    pub dimension: usize,
    /// Static Hamiltonian in radians per nanosecond.
    pub hamiltonian: &'a [Complex64],
    /// Consecutive collapse matrices in reciprocal square-root nanoseconds.
    pub collapse_operators: &'a [Complex64],
    /// Consecutive drive Hamiltonians in radians per nanosecond.
    pub drive_operators: &'a [Complex64],
    /// Density matrix at the start of the first interval, in row-major order.
    pub initial_density: &'a [Complex64],
    /// Intervals to propagate in order, carrying the density between them.
    pub intervals: &'a [CpuInterval<'a>],
}

/// One real entry of a sparse Lindblad collapse matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollapseEntry {
    /// Zero-based row in the carrier's local collapse matrix.
    pub row: i64,
    /// Zero-based column in the carrier's local collapse matrix.
    pub column: i64,
    /// Matrix coefficient in reciprocal square-root nanoseconds.
    pub amplitude: f64,
}

/// A collapse operator acting on one physical carrier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollapseOperator<'a> {
    /// Physical carrier ID on which this operator acts.
    pub carrier: i64,
    /// Sparse matrix entries on that carrier.
    pub entries: &'a [CollapseEntry],
}

/// A calibration sample of a qudit's flux-tuned frequency and anharmonicity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxTuningPoint {
    /// Flux drive amplitude, in the units of its coupling line.
    pub amplitude: f64,
    /// Qudit transition frequency in hertz at this amplitude.
    pub frequency_hz: f64,
    /// Qudit anharmonicity in hertz at this amplitude.
    pub anharmonicity_hz: f64,
}

/// Sampled tuning for a single physical carrier driven at baseband on its
/// coupling line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledFluxTuning<'a> {
    /// Physical carrier ID for this calibration.
    pub carrier: i64,
    /// Strictly increasing amplitude samples covering zero and every played
    /// amplitude. The simulator interpolates between samples and subtracts the
    /// frequency and anharmonicity at zero flux.
    pub points: &'a [FluxTuningPoint],
}

/// Options for evolving one concrete, scheduled Pulse interval on the CPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuProgramOptions<'a> {
    /// Physical carrier IDs in tensor-product order. Empty uses the module's modes.
    pub modes: &'a [i64],
    /// Optional counts indexed by physical carrier ID.
    pub level_counts: &'a [i64],
    /// Optional per-carrier anharmonicities indexed by physical ID.
    pub anharmonicity_hz: &'a [f64],
    /// Optional energy relaxation times in nanoseconds, indexed by physical ID.
    pub t1_ns: &'a [f64],
    /// Optional transverse coherence times in nanoseconds, indexed by physical ID.
    pub t2_ns: &'a [f64],
    /// Optional equilibrium excited-state probabilities indexed by physical ID.
    pub thermal_populations: &'a [f64],
    /// Optional per-carrier Rabi rate of a unit drive amplitude.
    pub drive_scale_rad_per_ns: &'a [f64],
    /// Optional start and end times in nanoseconds.
    pub window_ns: Option<[f64; 2]>,
    /// Prior measurement outcomes as rows of readout, loop iterations, and outcome.
    pub path: &'a [&'a [i64]],
    /// Number of integration steps. Zero uses the lowering's choice.
    pub steps: usize,
    /// Row-major density. Empty starts in the register's ground state.
    pub initial_density: &'a [Complex64],
    /// Explicit local Lindblad operators. These replace the program's explicit
    /// operators when provided and act alongside any scalar T1 and T2 decay.
    pub collapse_operators: &'a [CollapseOperator<'a>],
    /// Static ZZ terms that replace the program's static terms when supplied.
    pub residual_zz: &'a [ResidualZZ],
    /// Exchange couplings that replace the program's exchange terms.
    /// Each coupling must give a finite strength in Hz.
    pub couplings: &'a [Coupling],
    /// Simulation frame frequencies in Hz, indexed by physical carrier.
    /// Drive tones retain their compiled frequencies.
    pub qudit_frequency_hz: &'a [f64],
    /// Optional sampled tuning for each carrier with a baseband flux pulse.
    pub flux_tunings: &'a [SampledFluxTuning<'a>],
    /// Modeled storage-buffer couplings with a linear response to their pumps.
    pub two_photon_couplings: &'a [TwoPhotonCoupling],
}

/// The propagated density matrix in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityResult {
    pub(crate) dimension: usize,
    pub(crate) density: Vec<Complex64>,
}

/// The dense state returned by CPU simulation.
pub type CpuSimulationResult = DensityResult;

impl DensityResult {
    /// Number of basis states in the propagated register.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Borrow the propagated density matrix in row-major order.
    pub fn density(&self) -> &[Complex64] {
        &self.density
    }

    /// Return the diagonal probability for a register basis state, if in range.
    pub fn probability(&self, level: usize) -> Option<f64> {
        (level < self.dimension).then(|| self.density[level * (self.dimension + 1)].real)
    }
}

fn matrix(values: &[sys::cqp_complex_f64]) -> sys::cqp_span_complex_f64 {
    sys::cqp_span_complex_f64 {
        data: values.as_ptr(),
        size: values.len(),
    }
}

const MAX_MATRIX_SIZE: usize = (sys::CQP_CPU_MAX_DIMENSION as usize).pow(2);
const MAX_PROGRAM_DIMENSION: usize = sys::CQP_CPU_PROGRAM_MAX_DIMENSION as usize;

fn density_result(
    dimension: usize,
    result: &[sys::cqp_complex_f64],
) -> Result<CpuSimulationResult, Error> {
    let cells = dimension
        .checked_mul(dimension)
        .and_then(|size| result.get(..size))
        .filter(|cells| !cells.is_empty())
        .ok_or(Error::InvalidNativeOutput {
            operation: "CPU simulation",
            reason: "accepted a dimension outside the native result array",
        })?;
    Ok(CpuSimulationResult {
        dimension,
        density: cells.iter().copied().map(Into::into).collect(),
    })
}

/// Integrate a register using the native CPU matrix exponential and RK4 solver.
pub fn simulate_cpu(simulation: &CpuSimulation<'_>) -> Result<CpuSimulationResult, Error> {
    check_abi()?;
    let native_matrix =
        |values: &[Complex64]| values.iter().copied().map(Into::into).collect::<Vec<_>>();
    let hamiltonian = native_matrix(simulation.hamiltonian);
    let collapse = native_matrix(simulation.collapse_operators);
    let drives = native_matrix(simulation.drive_operators);
    let initial_density = native_matrix(simulation.initial_density);
    let intervals: Vec<_> = simulation
        .intervals
        .iter()
        .copied()
        .map(Into::into)
        .collect();
    let inputs = sys::cqp_cpu_simulation {
        size: mem::size_of::<sys::cqp_cpu_simulation>(),
        version: sys::CQP_CPU_SIMULATION_VERSION,
        dimension: simulation.dimension,
        hamiltonian: matrix(&hamiltonian),
        collapse_operators: matrix(&collapse),
        drive_operators: matrix(&drives),
        initial_density: matrix(&initial_density),
        intervals: intervals.as_ptr(),
        interval_count: intervals.len(),
    };
    let mut result = [Complex64::default().into(); MAX_MATRIX_SIZE];
    // SAFETY: The input matrices, sampled amplitudes and result array
    // outlive the call, and their respective sizes match their allocations.
    let status = unsafe { sys::cqp_simulate_cpu(&inputs, result.as_mut_ptr(), result.len()) };
    check_status(status)?;
    density_result(simulation.dimension, &result)
}

pub(crate) fn with_program_options<T>(
    options: &CpuProgramOptions<'_>,
    bounded_classical_window: bool,
    call: impl FnOnce(&sys::cqp_cpu_program_options) -> T,
) -> T {
    let integers = |values: &[i64]| sys::cqp_span_i64 {
        data: values.as_ptr(),
        size: values.len(),
    };
    let floats = |values: &[f64]| sys::cqp_span_f64 {
        data: values.as_ptr(),
        size: values.len(),
    };
    let window = options
        .window_ns
        .map(|[start_ns, end_ns]| sys::cqp_cpu_window { start_ns, end_ns });
    let path: Vec<_> = options.path.iter().map(|entry| integers(entry)).collect();
    let initial_density: Vec<_> = options
        .initial_density
        .iter()
        .copied()
        .map(Into::into)
        .collect();
    let collapse_entries: Vec<Vec<_>> = options
        .collapse_operators
        .iter()
        .map(|operator| {
            operator
                .entries
                .iter()
                .map(|entry| sys::cqp_collapse_entry {
                    size: mem::size_of::<sys::cqp_collapse_entry>(),
                    row: entry.row,
                    column: entry.column,
                    amplitude: entry.amplitude,
                })
                .collect()
        })
        .collect();
    let collapse_operators: Vec<_> = options
        .collapse_operators
        .iter()
        .zip(&collapse_entries)
        .map(|(operator, entries)| sys::cqp_collapse_operator {
            size: mem::size_of::<sys::cqp_collapse_operator>(),
            carrier: operator.carrier,
            entries: entries.as_ptr(),
            entry_count: entries.len(),
        })
        .collect();
    let zz_levels: Vec<_> = options
        .residual_zz
        .iter()
        // The native verifier rejects a level outside its signed index range.
        .map(|term| {
            term.levels
                .map(|levels| levels.map(|level| i64::try_from(level).unwrap_or(-1)))
        })
        .collect();
    let static_zz: Vec<_> = options
        .residual_zz
        .iter()
        .zip(&zz_levels)
        .map(|(term, levels)| sys::cqp_static_zz {
            size: mem::size_of::<sys::cqp_static_zz>(),
            carriers: term.qudits,
            levels: integers(levels.as_ref().map_or(&[], |levels| levels.as_slice())),
            rate_hz: term.rate_hz,
        })
        .collect();
    let exchange_couplings: Vec<_> = options
        .couplings
        .iter()
        .map(|coupling| sys::cqp_exchange_coupling {
            size: mem::size_of::<sys::cqp_exchange_coupling>(),
            carriers: coupling.qudits,
            strength_hz: coupling.strength_hz.unwrap_or(f64::NAN),
        })
        .collect();
    let flux_points: Vec<Vec<_>> = options
        .flux_tunings
        .iter()
        .map(|tuning| {
            tuning
                .points
                .iter()
                .map(|point| sys::cqp_flux_tuning_point {
                    amplitude: point.amplitude,
                    frequency_hz: point.frequency_hz,
                    anharmonicity_hz: point.anharmonicity_hz,
                })
                .collect()
        })
        .collect();
    let flux_tunings: Vec<_> = options
        .flux_tunings
        .iter()
        .zip(&flux_points)
        .map(|(tuning, points)| sys::cqp_flux_tuning {
            size: mem::size_of::<sys::cqp_flux_tuning>(),
            carrier: tuning.carrier,
            points: points.as_ptr(),
            point_count: points.len(),
        })
        .collect();
    let two_photon_couplings: Vec<_> = options
        .two_photon_couplings
        .iter()
        .map(|coupling| sys::cqp_two_photon_coupling {
            size: mem::size_of::<sys::cqp_two_photon_coupling>(),
            storage: coupling.storage,
            buffer: coupling.buffer,
            strength_hz: coupling.strength_hz,
            pump_hz_per_amplitude: coupling.pump_hz_per_amplitude,
        })
        .collect();
    let inputs = sys::cqp_cpu_program_options {
        size: mem::size_of::<sys::cqp_cpu_program_options>(),
        version: sys::CQP_CPU_SIMULATION_VERSION,
        modes: integers(options.modes),
        level_counts: integers(options.level_counts),
        anharmonicity_hz: floats(options.anharmonicity_hz),
        t1_ns: floats(options.t1_ns),
        t2_ns: floats(options.t2_ns),
        drive_scale_rad_per_ns: floats(options.drive_scale_rad_per_ns),
        window: window.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        path: path.as_ptr(),
        path_count: path.len(),
        step_count: options.steps,
        initial_density: matrix(&initial_density),
        thermal_populations: floats(options.thermal_populations),
        collapse_operators: collapse_operators.as_ptr(),
        collapse_operator_count: collapse_operators.len(),
        static_zz: static_zz.as_ptr(),
        static_zz_count: static_zz.len(),
        exchange_couplings: exchange_couplings.as_ptr(),
        exchange_coupling_count: exchange_couplings.len(),
        qudit_frequency_hz: floats(options.qudit_frequency_hz),
        flux_tunings: flux_tunings.as_ptr(),
        flux_tuning_count: flux_tunings.len(),
        bounded_classical_window: u8::from(bounded_classical_window),
        two_photon_couplings: two_photon_couplings.as_ptr(),
        two_photon_coupling_count: two_photon_couplings.len(),
    };
    call(&inputs)
}

/// The caller holds a live module handle throughout this call.
pub(crate) unsafe fn propagate_cpu(
    module: sys::cqp_module,
    options: &CpuProgramOptions<'_>,
    bounded_classical_window: bool,
) -> Result<CpuSimulationResult, Error> {
    let mut dimension = 0;
    let known_dimension = (!options.modes.is_empty())
        .then(|| {
            options.modes.iter().try_fold(1usize, |product, &mode| {
                let index = usize::try_from(mode).ok()?;
                let levels = usize::try_from(*options.level_counts.get(index)?).ok()?;
                (levels > 0).then_some(())?;
                product.checked_mul(levels)
            })
        })
        .flatten();
    let capacity = known_dimension
        .unwrap_or(MAX_PROGRAM_DIMENSION)
        .min(MAX_PROGRAM_DIMENSION)
        .pow(2);
    let mut small = [Complex64::default().into(); MAX_MATRIX_SIZE];
    let mut large = (capacity > small.len()).then(|| vec![Complex64::default().into(); capacity]);
    let result = large.as_deref_mut().unwrap_or(&mut small);
    let status = with_program_options(options, bounded_classical_window, |inputs| {
        // SAFETY: The caller borrows the module, the marshaller keeps all
        // buffers live for this call, and the outputs are writable.
        unsafe {
            sys::cqp_module_simulate_cpu(
                module,
                inputs,
                result.as_mut_ptr(),
                result.len(),
                &mut dimension,
            )
        }
    });
    check_status(status)?;
    density_result(dimension, result)
}

pub(crate) struct MeasurementStop {
    pub index: i64,
    pub iteration: Vec<i64>,
    pub measurement: Measurement,
}

pub(crate) struct ExpectationStop {
    pub number: i64,
    pub name: String,
    pub qudits: Vec<i64>,
    pub start_cycles: i64,
    pub readouts_before: i64,
}

fn bad_stop(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "simulation stop discovery",
        reason,
    }
}

// The caller selects the plain C element type specified for each native span.
unsafe fn in_storage<T>(buffer: &Buffer, data: *const T, count: usize) -> Result<&[T], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    let storage = buffer.bytes()?;
    let start = data.addr().checked_sub(storage.as_ptr().addr());
    let end = start.and_then(|start| {
        count
            .checked_mul(mem::size_of::<T>())
            .and_then(|count| start.checked_add(count))
    });
    if !data.is_aligned() || end.is_none_or(|end| end > storage.len()) {
        return Err(bad_stop("a returned span lies outside its owned storage"));
    }
    // SAFETY: The native table owns initialized C elements. Bounds and
    // alignment were verified against the storage borrowed for this slice.
    Ok(unsafe { slice::from_raw_parts(data, count) })
}

pub(crate) unsafe fn next_measurement(
    module: sys::cqp_module,
    path: &[&[i64]],
) -> Result<Option<MeasurementStop>, Error> {
    let path: Vec<_> = path
        .iter()
        .map(|step| sys::cqp_span_i64 {
            data: step.as_ptr(),
            size: step.len(),
        })
        .collect();
    // SAFETY: This C record has only scalars and nullable raw pointers.
    let mut stop: sys::cqp_measurement_stop = unsafe { mem::zeroed() };
    stop.size = mem::size_of_val(&stop);
    // SAFETY: The caller borrows the module for the call and all input and
    // output spans remain live for the call.
    let status =
        unsafe { sys::cqp_module_next_measurement(module, path.as_ptr(), path.len(), &mut stop) };
    let storage = Buffer(stop.storage);
    check_status(status)?;
    if stop.found == 0 {
        return Ok(None);
    }
    // SAFETY: The ABI specifies arrays of i64 stored in the result buffer.
    let iteration =
        unsafe { in_storage(&storage, stop.iteration.data, stop.iteration.size)? }.to_vec();
    // SAFETY: The kernel iteration is an i64 view into the same owned storage.
    let kernel_iteration = unsafe {
        in_storage(
            &storage,
            stop.kernel_iteration.data,
            stop.kernel_iteration.size,
        )?
    }
    .to_vec();
    Ok(Some(MeasurementStop {
        index: stop.index,
        iteration,
        measurement: Measurement {
            readout: stop.kernel_number,
            iteration: kernel_iteration,
            qudit: stop.qudit,
            start_ns: stop.start_ns,
            end_ns: stop.end_ns,
        },
    }))
}

pub(crate) unsafe fn expectation_stops(
    module: sys::cqp_module,
) -> Result<(f64, Vec<ExpectationStop>), Error> {
    // SAFETY: This C record has only scalars and nullable raw pointers.
    let mut table: sys::cqp_expectation_stop_table = unsafe { mem::zeroed() };
    table.size = mem::size_of_val(&table);
    // SAFETY: The caller borrows the module and the output is writable.
    let status = unsafe { sys::cqp_module_expectation_stops(module, &mut table) };
    let storage = Buffer(table.storage);
    check_status(status)?;
    // SAFETY: Each span is valid for the duration of the owned storage.
    let rows = unsafe { in_storage(&storage, table.stops, table.count)? };
    let stops = rows
        .iter()
        .map(|stop| {
            // SAFETY: The ABI defines the operator bytes and qudits in storage.
            let name = unsafe {
                in_storage(
                    &storage,
                    stop.operator_name.cast::<u8>(),
                    stop.operator_name_size,
                )?
            };
            // SAFETY: The qudit IDs are an i64 view into the owned table.
            let qudits = unsafe { in_storage(&storage, stop.qudits.data, stop.qudits.size)? };
            Ok(ExpectationStop {
                number: stop.number,
                name: str::from_utf8(name)
                    .map_err(|_| bad_stop("operator name is not UTF-8"))?
                    .to_owned(),
                qudits: qudits.to_vec(),
                start_cycles: stop.start_cycles,
                readouts_before: stop.readouts_before,
            })
        })
        .collect::<Result<_, _>>()?;
    if !table.clock_ghz.is_finite() || table.clock_ghz <= 0.0 {
        return Err(bad_stop("program clock must be finite and positive"));
    }
    Ok((table.clock_ghz, stops))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rabi_evolves_through_constant_and_sampled_intervals() {
        let zero = Complex64::default();
        let one = Complex64::new(1.0, 0.0);
        let amplitudes = [0.2; 600];
        let simulation = CpuSimulation {
            dimension: 2,
            hamiltonian: &[zero; 4],
            collapse_operators: &[],
            drive_operators: &[zero, one, one, zero],
            initial_density: &[one, zero, zero, zero],
            intervals: &[
                CpuInterval::Constant {
                    duration_ns: 2.0,
                    amplitudes: &[0.2],
                },
                CpuInterval::Sampled {
                    step_ns: 0.01,
                    steps: 200,
                    amplitudes: &amplitudes,
                },
            ],
        };
        let result = simulate_cpu(&simulation).unwrap();
        assert_eq!(result.dimension(), 2);
        assert_eq!(result.probability(2), None);
        let expected = 0.8_f64.sin().powi(2);
        assert!((result.probability(1).unwrap() - expected).abs() < 1e-11);

        let invalid = CpuSimulation {
            dimension: 5,
            ..simulation
        };
        assert!(matches!(
            simulate_cpu(&invalid),
            Err(Error::Native(error)) if error.status == sys::CQP_ERR_INVALID_VALUE
        ));
    }
}
