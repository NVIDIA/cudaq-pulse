// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use super::{
    ClassicalHandler, ClassicalHandlerWithHistory, ClassicalStop, CoarseStepWarning, Complex64,
    CpuProgramOptions, DensityResult, DressedLayoutWarning, ExpectationStop, IqCallbackModel,
    IqTrace, MAX_PROGRAM_DIMENSION, MAX_TRAJECTORY_DIMENSION, MeasurementStop,
    classical::Handler,
    coarse_step::{coarsest_timestep, default_timestep, divergence_message},
    defaults::with_simulation_options,
    iq::{CallbackPoint, DrawnIq, IqResult, IqSources},
};
use crate::{
    Argument, ClassicalCallTiming, ClassicalIqCall, CompileError, CompiledKernel, Detail, Error,
    Module, Scheduled,
    classical::base_name,
    gpu::GpuRuntime,
    system::{CatBuffer, CatModel, QuantumSystem},
    wire::Value,
};

mod display;
mod trajectory;

const NEGLIGIBLE: f64 = 1e-14;

/// The measurement paths to include in the simulated ensemble.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[doc = include_str!("../python_links/simulation/BranchCoverage.md")]
pub enum BranchCoverage {
    /// Follow each path with a nonnegligible exact probability.
    #[default]
    All,
    /// Follow the paths drawn by the requested shots.
    Sampled,
}

/// Calibration used to infer dephasing times from the target's quantum system.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Dephasing {
    /// Use each qudit's Ramsey T2*.
    #[default]
    Ramsey,
    /// Use each qudit's Hahn-echo T2.
    HahnEcho,
}

/// The engine used to evolve between measurement or expectation stops.
#[derive(Clone, Copy, Default)]
pub enum SimulationBackend<'a> {
    /// Evolve using the native small-register CPU propagator.
    #[default]
    Cpu,
    /// Evolve through the CUDA-Q Pulse GPU runtime.
    Gpu(&'a GpuRuntime),
}

/// Assignment and in-window IQ relaxation used for simulated readouts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ReadoutMode {
    /// Report the measured level.
    #[default]
    Ideal,
    /// Apply the target's assignment errors.
    Model,
    /// Apply assignment errors and include level changes during IQ integration.
    ModelWithDecay,
}

/// Integration method used by the selected simulation backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationIntegrator {
    /// First-order Runge–Kutta on GPU.
    Rk1,
    /// Second-order Runge–Kutta on GPU.
    Rk2,
    /// Fourth-order Runge–Kutta on CPU or GPU.
    Rk4,
    /// Magnus integration on GPU.
    Magnus,
    /// Crank–Nicolson integration on GPU.
    CrankNicolson,
}

impl SimulationIntegrator {
    fn native_name(self) -> &'static str {
        match self {
            Self::Rk1 => "rk1",
            Self::Rk2 => "rk2",
            Self::Rk4 => "rk4",
            Self::Magnus => "magnus",
            Self::CrankNicolson => "crank_nicolson",
        }
    }
}

/// A carrier's probability of reporting each outcome for a given true level.
#[derive(Clone, Copy, Debug)]
pub struct ReadoutAssignment<'a> {
    /// Physical carrier ID.
    pub qudit: i64,
    /// Rows indexed by true level and columns indexed by reported outcome.
    /// True levels beyond the last row report their own level.
    pub probabilities: &'a [&'a [f64]],
}

/// Options for simulating a concrete schedule.
#[derive(Clone, Copy, Default)]
pub struct SimOptions<'a> {
    /// Register, initial density, time window and numeric propagation settings.
    pub program: CpuProgramOptions<'a>,
    /// Optional unit state vector in basis order.
    ///
    /// Leave the program's initial density empty when supplying a vector.
    pub initial_state_vector: Option<&'a [Complex64]>,
    /// Number of shots to draw. An empty count requests the exact ensemble alone.
    pub shots_count: Option<usize>,
    /// Optional maximum integration step in nanoseconds.
    pub dt_ns: Option<f64>,
    /// Optional error budget for adaptive fixed-grid steps on small CPU registers.
    pub accuracy: Option<f64>,
    /// Select the target's Ramsey or Hahn-echo coherence calibration.
    /// Explicit transverse coherence times take precedence.
    pub dephasing: Dephasing,
    /// Simulate with this system's physical parameters while retaining the compiled pulses.
    pub quantum_system: Option<&'a QuantumSystem>,
    /// Seed for the Rust shot sampler.
    pub seed: Option<u64>,
    /// Select the exact ensemble or the paths drawn by the sampler.
    pub branches: BranchCoverage,
    /// Propagator to use for each interval.
    pub backend: SimulationBackend<'a>,
    /// Integration method. Omit for the backend default of RK4.
    pub integrator: Option<SimulationIntegrator>,
    /// Row-major operator matrices by the expectation number recorded by the builder.
    pub expectations: &'a [(i64, &'a [Complex64])],
    /// Assignment and IQ relaxation model for readout.
    pub readout: ReadoutMode,
    /// Explicit assignment errors by physical carrier, applied after projection.
    pub readout_assignments: &'a [ReadoutAssignment<'a>],
    /// Callbacks for bounded classical calls at distinct submit sites on CPU.
    /// A bounded reply-driven wait can move pulses that have yet to start.
    pub handlers: &'a [ClassicalHandler<'a>],
    /// Callbacks that need the earlier calls made on their own branch.
    pub handlers_with_history: &'a [ClassicalHandlerWithHistory<'a>],
    /// Dispersive readout models by carrier for IQ results and IQ-valued callbacks.
    pub iq_callbacks: &'a [IqCallbackModel<'a>],
    /// Retain the sources for drawing IQ points and traces lazily from the result.
    /// Requires positive shots, per-carrier models, and a program without expectations.
    pub iq: bool,
    /// Keep the IQ pairs supplied to host callbacks on each sampled shot.
    pub retain_callback_iq: bool,
    /// Branch on triangular service latency even when the simulation has no shots.
    /// Otherwise, a simulation without shots uses the nominal latency.
    pub latency_branching: bool,
}

/// One readout occurrence in a retained loop or in the root of the program.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/simulation/Measurement.md")]
pub struct Measurement {
    /// Readout number in the kernel.
    #[doc = include_str!("../python_links/simulation/Measurement/readout.md")]
    pub readout: i64,
    /// Loop rounds from outermost to innermost.
    #[doc = include_str!("../python_links/simulation/Measurement/iteration.md")]
    pub iteration: Vec<i64>,
    /// Physical carrier on which the readout occurred.
    #[doc = include_str!("../python_links/simulation/Measurement/qudit.md")]
    pub qudit: i64,
    /// Readout start in nanoseconds.
    #[doc = include_str!("../python_links/simulation/Measurement/start_ns.md")]
    pub start_ns: f64,
    /// Readout end in nanoseconds.
    #[doc = include_str!("../python_links/simulation/Measurement/end_ns.md")]
    pub end_ns: f64,
}

/// A classical call executed on one simulation path.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/simulation/CallRecord.md")]
pub struct CallRecord {
    /// Compiled name of the called function, including any specialization suffix.
    #[doc = include_str!("../python_links/simulation/CallRecord/function.md")]
    pub function: String,
    /// Time at which this path submitted the call, in nanoseconds.
    #[doc = include_str!("../python_links/simulation/CallRecord/start_ns.md")]
    pub start_ns: f64,
    /// Service latency bounds and scheduled answer timing.
    pub timing: ClassicalCallTiming,
    /// Whether the answer met the wait's timeout.
    #[doc = include_str!("../python_links/simulation/CallRecord/in_time.md")]
    pub in_time: bool,
    /// Decoded request values.
    #[doc = include_str!("../python_links/simulation/CallRecord/arguments.md")]
    pub arguments: Vec<crate::wire::Value>,
    /// Decoded response values, empty for a late answer.
    #[doc = include_str!("../python_links/simulation/CallRecord/answer.md")]
    pub answer: Vec<crate::wire::Value>,
}

impl CallRecord {
    /// Name under which the classical function was declared.
    #[doc = include_str!("../python_links/simulation/CallRecord/declared_name.md")]
    pub fn declared_name(&self) -> &str {
        crate::classical::base_name(&self.function)
    }
}

/// One wire-precision IQ pair supplied to a classical callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallbackIqSample {
    /// Column of the source measurement in the simulation result.
    pub measurement: usize,
    /// Index in the shot's branch call list.
    pub call: usize,
    /// Position of the I component in the flattened callback input values.
    pub value_offset: usize,
    /// Interleaved I and Q components as received by the handler.
    pub point: [f32; 2],
}

/// The callback IQ retained for one sampled shot.
#[derive(Clone, Debug, PartialEq)]
pub struct CallbackIqShot {
    /// Index of the shot's branch in the simulation result.
    pub branch: usize,
    /// IQ pairs in callback and argument order, including repeated readings.
    pub samples: Vec<CallbackIqSample>,
}

/// A completed simulation path.
#[derive(Clone)]
#[doc = include_str!("../python_links/simulation/Branch.md")]
pub struct Branch {
    /// One reported outcome per result measurement. A skipped readout is `-1`.
    #[doc = include_str!("../python_links/simulation/Branch/levels.md")]
    pub levels: Vec<i64>,
    /// Exact probability, or shot fraction when sampling the ensemble.
    #[doc = include_str!("../python_links/simulation/Branch/probability.md")]
    pub probability: f64,
    /// Classical calls in execution order.
    #[doc = include_str!("../python_links/simulation/Branch/calls.md")]
    pub calls: Vec<CallRecord>,
    /// The operator values evaluated on this path, by expectation number.
    #[doc = include_str!("../python_links/simulation/Branch/values.md")]
    pub values: BTreeMap<i64, Complex64>,
    true_levels: Vec<i64>,
    state: Arc<DensityResult>,
}

impl Branch {
    /// The projected levels before assignment errors, in measurement order.
    pub fn true_levels(&self) -> &[i64] {
        &self.true_levels
    }

    /// Answers recorded for the compiled callable name, in execution order.
    pub fn answers<'a>(
        &'a self,
        function: &'a str,
    ) -> impl Iterator<Item = &'a [crate::wire::Value]> {
        self.calls
            .iter()
            .filter(move |call| call.function == function)
            .map(|call| call.answer.as_slice())
    }

    /// Answers in call order for a declared function name, across its specializations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] when this branch made no call to `function`.
    #[doc = include_str!("../python_links/simulation/Branch/answers_for.md")]
    pub fn answers_for(&self, function: &str) -> Result<Vec<&[Value]>, Error> {
        let answers: Vec<_> = self
            .calls
            .iter()
            .filter(|call| call.declared_name() == function)
            .map(|call| call.answer.as_slice())
            .collect();
        if !answers.is_empty() {
            return Ok(answers);
        }
        let mut seen = BTreeSet::new();
        let called: Vec<_> = self
            .calls
            .iter()
            .map(CallRecord::declared_name)
            .filter(|name| seen.insert(*name))
            .collect();
        let called = if called.is_empty() {
            "no classical function".into()
        } else {
            format!("'{}'", called.join("', '"))
        };
        Err(Error::NotFound(format!(
            "this branch made no call to '{function}'; it called {called}"
        )))
    }
}

impl fmt::Debug for Branch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Branch")
            .field("levels", &self.levels)
            .field("true_levels", &self.true_levels)
            .field("probability", &self.probability)
            .field("calls", &self.calls)
            .field("values", &self.values)
            .finish()
    }
}

impl PartialEq for Branch {
    fn eq(&self, other: &Self) -> bool {
        self.levels == other.levels
            && self.true_levels == other.true_levels
            && self.probability == other.probability
            && self.calls == other.calls
            && self.values == other.values
    }
}

/// The contribution to a mean of the branches that reached an expectation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpectationWeight {
    /// Probability of reaching the statement when no shots were requested.
    Probability(f64),
    /// Number of sampled shots that reached the statement.
    Shots(usize),
    /// Number of trajectories that reached the statement.
    Trajectories(usize),
}

/// Statistics for a recorded expectation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpectationStatistics {
    /// Probability-weighted expectation among branches that reached it.
    pub value: Complex64,
    /// Statistical error, zero for the density-matrix solver.
    #[doc = include_str!("../python_links/simulation/ExpectationStatistics/error.md")]
    pub error: f64,
    /// Reaching weight in this result, including any postselection.
    #[doc = include_str!("../python_links/simulation/ExpectationStatistics/weight.md")]
    pub weight: ExpectationWeight,
}

/// The density matrix, branches, and optional shot records of an evolution.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/SimulationResult.md")]
pub struct SimulationResult {
    /// Final ensemble density in row-major order.
    #[doc = include_str!("../python_links/SimulationResult/density.md")]
    pub density: DensityResult,
    /// Levels per qudit, in least-to-most significant basis order.
    #[doc = include_str!("../python_links/SimulationResult/dims.md")]
    pub dims: Vec<usize>,
    /// Physical carrier IDs in basis order.
    #[doc = include_str!("../python_links/SimulationResult/qudits.md")]
    pub qudits: Vec<i64>,
    /// Distinct readouts in order of their earliest ends across the simulated paths.
    #[doc = include_str!("../python_links/SimulationResult/measurements.md")]
    pub measurements: Vec<Measurement>,
    /// Paths included in the ensemble.
    #[doc = include_str!("../python_links/SimulationResult/branches.md")]
    pub branches: Vec<Branch>,
    /// Shot outcomes, one row per shot in measurement column order.
    #[doc = include_str!("../python_links/SimulationResult/records.md")]
    pub records: Option<Vec<Vec<i64>>>,
    /// Start and latest branch end of evolution in nanoseconds.
    #[doc = include_str!("../python_links/SimulationResult/times_ns.md")]
    pub times_ns: [f64; 2],
    /// Cumulative probability of the branches retained by postselection.
    #[doc = include_str!("../python_links/SimulationResult/acceptance.md")]
    pub acceptance: f64,
    expectation_shots: Option<Vec<usize>>,
    trajectory: Option<trajectory::Summary>,
    true_records: Option<Vec<Vec<i64>>>,
    callback_iq: Option<Vec<CallbackIqShot>>,
    iq: Option<IqResult>,
    coarse_step_warning: Option<CoarseStepWarning>,
    dressed_layout_warning: Option<DressedLayoutWarning>,
}

impl SimulationResult {
    /// Number of quantum trajectories used, when the model selected that solver.
    pub fn trajectory_count(&self) -> Option<usize> {
        self.trajectory.as_ref().map(|result| result.count)
    }

    /// See whether an explicit step was too coarse for the neutral-atom pair terms.
    pub fn coarse_step_warning(&self) -> Option<&CoarseStepWarning> {
        self.coarse_step_warning.as_ref()
    }

    /// See whether the simulated qudits could match their whole-system dressed frequencies.
    pub fn dressed_layout_warning(&self) -> Option<&DressedLayoutWarning> {
        self.dressed_layout_warning.as_ref()
    }

    /// Keep the branches accepted by a predicate, normalizing their probabilities
    /// and final density. The resulting acceptance is relative to the original
    /// ensemble, and each kept measurement record retains its original columns.
    ///
    /// This returns an error if the selected branches have no probability.
    /// A result of trajectories has one branch, as its program takes no
    /// measurements: keeping it returns the result unchanged.
    /// Records and their IQ data are omitted when a reported outcome occurs
    /// in both kept and rejected branches.
    #[doc = include_str!("../python_links/SimulationResult/postselect.md")]
    pub fn postselect(&self, keep: impl FnMut(&Branch) -> bool) -> Result<Self, Error> {
        self.postselect_impl(keep, false)
    }

    /// Postselect while using stored branch identities or true outcomes to
    /// recover shots whose reported outcomes are ambiguous.
    ///
    /// Records are omitted when the additional data still cannot identify
    /// which branches were kept.
    pub fn postselect_with_shot_identity(
        &self,
        keep: impl FnMut(&Branch) -> bool,
    ) -> Result<Self, Error> {
        self.postselect_impl(keep, true)
    }

    fn postselect_impl(
        &self,
        mut keep: impl FnMut(&Branch) -> bool,
        use_shot_identity: bool,
    ) -> Result<Self, Error> {
        let kept = self.branches.iter().map(&mut keep).collect::<Vec<_>>();
        if self.trajectory.is_some() {
            // A program simulated by trajectories takes no measurements, so
            // its result has the one branch, kept whole or not at all.
            if kept.iter().all(|&keep| keep) {
                return Ok(self.clone());
            }
            if !kept.iter().any(|&keep| keep) {
                return Err(Error::EmptyPostselection(kept.len()));
            }
            return Err(Error::UnsupportedFeature(
                "a result of trajectories keeps all of its branches or none (a program \
                 simulated by trajectories takes no measurements yet)",
            ));
        }
        let selected = self
            .branches
            .iter()
            .zip(&kept)
            .filter_map(|(branch, &keep)| keep.then_some(branch));
        let accepted: f64 = selected.clone().map(|branch| branch.probability).sum();
        if !accepted.is_finite() || accepted <= 0.0 {
            return Err(Error::EmptyPostselection(self.branches.len()));
        }

        let dimension = self.density.dimension;
        let mut density = vec![Complex64::default(); self.density.density.len()];
        let mut branches = Vec::new();
        for branch in selected {
            let mut branch = branch.clone();
            branch.probability /= accepted;
            if branch.probability > 0.0 {
                if branch.state.dimension != dimension {
                    return Err(invalid(
                        "postselection branch has a different register dimension",
                    ));
                }
                let trace: f64 = branch
                    .state
                    .density
                    .iter()
                    .step_by(dimension + 1)
                    .map(|entry| entry.real)
                    .sum();
                if !trace.is_finite() || trace <= 0.0 {
                    return Err(invalid(
                        "postselection branch has no positive density trace",
                    ));
                }
                add_density(&mut density, &branch.state, branch.probability / trace);
            }
            branches.push(branch);
        }

        let mut callback_iq = self.callback_iq.as_ref().map(|_| Vec::new());
        let mut iq_selection = self.iq.as_ref().map(|_| Vec::new());
        let selected_shots =
            self.records
                .as_ref()
                .zip(self.true_records())
                .and_then(|(records, true_records)| {
                    if !use_shot_identity {
                        let outcomes: BTreeSet<_> = branches
                            .iter()
                            .map(|branch| branch.levels.as_slice())
                            .collect();
                        if self.branches.iter().zip(&kept).any(|(branch, &keep)| {
                            !keep && outcomes.contains(branch.levels.as_slice())
                        }) {
                            return None;
                        }
                    }
                    let rows = records.iter().zip(true_records);
                    if self.callback_iq.is_some() || self.iq.is_some() {
                        let mut indices = (0..branches.len()).peekable();
                        let branch_map: Vec<_> =
                            kept.iter().map(|&keep| indices.next_if(|_| keep)).collect();
                        return Some(
                            rows.enumerate()
                                .filter_map(|(row, (reported, actual))| {
                                    let shot =
                                        self.callback_iq.as_ref().and_then(|shots| shots.get(row));
                                    let previous = shot
                                        .map(|shot| shot.branch)
                                        .or_else(|| self.iq.as_ref()?.branch(row))?;
                                    let branch = branch_map.get(previous).copied().flatten()?;
                                    if let Some((shot, target)) = shot.zip(callback_iq.as_mut()) {
                                        target.push(CallbackIqShot {
                                            branch,
                                            samples: shot.samples.clone(),
                                        });
                                    }
                                    if let Some(selection) = &mut iq_selection {
                                        selection.push((row, branch));
                                    }
                                    Some((reported.clone(), actual.clone()))
                                })
                                .unzip(),
                        );
                    }
                    let outcomes: BTreeSet<_> = branches
                        .iter()
                        .map(|branch| (branch.levels.as_slice(), branch.true_levels()))
                        .collect();
                    let ambiguous = self.branches.iter().zip(&kept).any(|(branch, &keep)| {
                        !keep
                            && outcomes.contains(&(branch.levels.as_slice(), branch.true_levels()))
                    });
                    (!ambiguous).then(|| {
                        rows.filter(|(reported, actual)| {
                            outcomes.contains(&(reported.as_slice(), actual.as_slice()))
                        })
                        .map(|(reported, actual)| (reported.clone(), actual.clone()))
                        .unzip()
                    })
                });
        let (records, true_records) = selected_shots.unzip();
        let has_records = records.is_some();
        Ok(Self {
            density: DensityResult { dimension, density },
            dims: self.dims.clone(),
            qudits: self.qudits.clone(),
            measurements: self.measurements.clone(),
            branches,
            records,
            expectation_shots: self.expectation_shots.as_ref().map(|shots| {
                shots
                    .iter()
                    .zip(&kept)
                    .filter_map(|(&count, &keep)| keep.then_some(count))
                    .collect()
            }),
            trajectory: None,
            true_records: true_records.filter(|_| self.true_records.is_some()),
            callback_iq: callback_iq.filter(|_| has_records),
            iq: self
                .iq
                .as_ref()
                .zip(iq_selection.as_ref())
                .filter(|_| has_records)
                .map(|(iq, rows)| iq.select(rows)),
            times_ns: self.times_ns,
            acceptance: self.acceptance * accepted,
            coarse_step_warning: self.coarse_step_warning.clone(),
            dressed_layout_warning: self.dressed_layout_warning.clone(),
        })
    }

    /// Shot outcomes before assignment errors, in the same order as the reported records.
    #[doc = include_str!("../python_links/SimulationResult/true_records.md")]
    pub fn true_records(&self) -> Option<&[Vec<i64>]> {
        self.true_records.as_deref().or(self.records.as_deref())
    }

    /// IQ pairs supplied to host callbacks, in reported and true record row order.
    /// Available with [`SimOptions::retain_callback_iq`]. Each row contains only
    /// the IQ arguments sampled for that shot, including calls whose replies timed out.
    pub fn callback_iq(&self) -> Option<&[CallbackIqShot]> {
        self.callback_iq.as_deref()
    }

    /// Lazily draw the IQ point of each measurement, in shot record order.
    /// A skipped measurement has no point. IQ arguments already used by a callback
    /// keep the pair delivered to its handler, using the last pair for a repeated source.
    #[doc = include_str!("../python_links/SimulationResult/iq.md")]
    pub fn iq(&self) -> Result<&[Vec<Option<Complex64>>], Error> {
        self.iq
            .as_ref()
            .map(IqResult::points)
            .ok_or_else(|| invalid("simulate with iq enabled and a positive shot count"))
    }

    /// Stream the shot traces of a measurement in record order.
    /// A skipped measurement has no trace. Each trace integrates to that shot's IQ point.
    #[doc = include_str!("../python_links/SimulationResult/iq_trace.md")]
    pub fn iq_trace(
        &self,
        measurement: usize,
    ) -> Result<impl ExactSizeIterator<Item = Option<IqTrace<'_>>> + '_, Error> {
        self.iq
            .as_ref()
            .ok_or_else(|| invalid("simulate with iq enabled and a positive shot count"))?
            .traces(measurement)
    }

    /// Populations of one physical carrier, ordered by level.
    #[doc = include_str!("../python_links/SimulationResult/level_populations.md")]
    pub fn level_populations(&self, qudit: i64) -> Option<Vec<f64>> {
        let mode = self.qudits.iter().position(|&id| id == qudit)?;
        let levels = *self.dims.get(mode)?;
        if let Some(populations) = self
            .trajectory
            .as_ref()
            .and_then(|result| result.populations.as_ref())
        {
            return populations.get(mode).cloned();
        }
        let stride = self.dims[..mode]
            .iter()
            .try_fold(1usize, |step, dim| step.checked_mul(*dim))?;
        if levels == 0 || stride == 0 {
            return None;
        }
        let mut populations = vec![0.0; levels];
        for i in 0..self.density.dimension {
            let level = i / stride % populations.len();
            populations[level] += self.density.density[i * (self.density.dimension + 1)].real;
        }
        Some(populations)
    }

    /// Population of one level of a physical carrier.
    #[doc = include_str!("../python_links/SimulationResult/level_population.md")]
    pub fn level_population(&self, qudit: i64, level: usize) -> Option<f64> {
        self.level_populations(qudit)?.get(level).copied()
    }

    /// The probability-weighted mean of this expectation over paths that reached it.
    pub fn expectation(&self, number: i64) -> Option<Complex64> {
        self.expectation_statistics(number)
            .map(|statistics| statistics.value)
    }

    /// Read the uncertainty in both components of an expectation.
    ///
    /// The real component agrees with [ExpectationStatistics::error]. For
    /// a non-Hermitian trajectory expectation, the imaginary component
    /// gives the uncertainty in the imaginary part of the mean.
    pub fn expectation_error(&self, number: i64) -> Option<Complex64> {
        if let Some(trajectory) = &self.trajectory {
            let &(statistics, imaginary) = trajectory.expectations.get(&number)?;
            return Some(Complex64::new(statistics.error, imaginary));
        }
        self.expectation_statistics(number)
            .map(|statistics| Complex64::new(statistics.error, 0.0))
    }

    /// Return the value, real statistical error, and reaching weight for an expectation.
    ///
    /// The density-matrix solver uses branch probabilities for the mean, even with shots.
    /// An expectation beyond the simulation's time window has no statistics.
    pub fn expectation_statistics(&self, number: i64) -> Option<ExpectationStatistics> {
        if let Some(trajectory) = &self.trajectory {
            return trajectory
                .expectations
                .get(&number)
                .map(|(statistics, _)| *statistics);
        }
        let mut mean = Complex64::default();
        let mut probability = 0.0;
        let mut shots = 0;
        for (index, branch) in self.branches.iter().enumerate() {
            if let Some(value) = branch.values.get(&number) {
                mean.real += value.real * branch.probability;
                mean.imaginary += value.imaginary * branch.probability;
                probability += branch.probability;
                if let Some(count) = self
                    .expectation_shots
                    .as_ref()
                    .and_then(|counts| counts.get(index))
                {
                    shots += count;
                }
            }
        }
        (probability > 0.0).then(|| ExpectationStatistics {
            value: Complex64::new(mean.real / probability, mean.imaginary / probability),
            error: 0.0,
            weight: if self.expectation_shots.is_some() {
                ExpectationWeight::Shots(shots)
            } else {
                ExpectationWeight::Probability(probability)
            },
        })
    }
}

fn add_density(density: &mut [Complex64], state: &DensityResult, weight: f64) {
    for (entry, value) in density.iter_mut().zip(&state.density) {
        entry.real += value.real * weight;
        entry.imaginary += value.imaginary * weight;
    }
}

/// Results over a user-supplied grid of numeric arguments in row-major order.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/SweepResult.md")]
pub struct SweepResult {
    shape: Vec<usize>,
    members: Vec<SimulationResult>,
    empty_layout: Option<SweepLayout>,
}

#[derive(Clone, Debug, PartialEq)]
struct SweepLayout {
    qudits: Vec<i64>,
    dims: Vec<usize>,
}

impl SweepLayout {
    fn from_member(member: &SimulationResult) -> Self {
        Self {
            qudits: member.qudits.clone(),
            dims: member.dims.clone(),
        }
    }

    fn dimension(&self, qudit: i64) -> Option<usize> {
        self.qudits
            .iter()
            .zip(&self.dims)
            .find_map(|(&carrier, &levels)| (carrier == qudit && levels != 0).then_some(levels))
    }
}

impl SweepResult {
    /// Assemble simulation results into a sweep in row-major order.
    ///
    /// # Errors
    ///
    /// Returns an error when the shape is too large or its size differs from the member count.
    pub fn from_members(members: Vec<SimulationResult>, shape: &[usize]) -> Result<Self, Error> {
        check_sweep_member_count(members.len(), shape)?;
        Ok(Self {
            shape: shape.to_vec(),
            members,
            empty_layout: None,
        })
    }

    /// Assemble a sweep, using the first result of its source sweep for empty metadata.
    ///
    /// An empty sweep keeps its source carriers and dimensions. A nonempty sweep
    /// takes them from its own first member.
    ///
    /// # Errors
    ///
    /// Returns an error when the shape is too large or its size differs from the member count.
    pub fn from_members_with_first(
        members: Vec<SimulationResult>,
        shape: &[usize],
        first: &SimulationResult,
    ) -> Result<Self, Error> {
        let mut sweep = Self::from_members(members, shape)?;
        if sweep.members.is_empty() {
            sweep.empty_layout = Some(SweepLayout::from_member(first));
        }
        Ok(sweep)
    }

    /// Extent of each sweep axis.
    #[doc = include_str!("../python_links/SweepResult/shape.md")]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of simulation results in the sweep.
    #[doc = include_str!("../python_links/SweepResult/size.md")]
    pub fn size(&self) -> usize {
        self.members.len()
    }

    /// Number of axes in the sweep.
    #[doc = include_str!("../python_links/SweepResult/ndim.md")]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Carriers simulated at each sweep point, if known.
    #[doc = include_str!("../python_links/SweepResult/qudits.md")]
    pub fn qudits(&self) -> Option<&[i64]> {
        self.members
            .first()
            .map(|member| member.qudits.as_slice())
            .or_else(|| {
                self.empty_layout
                    .as_ref()
                    .map(|layout| layout.qudits.as_slice())
            })
    }

    /// Dimensions of the simulated carriers, if known.
    #[doc = include_str!("../python_links/SweepResult/dims.md")]
    pub fn dims(&self) -> Option<&[usize]> {
        self.members
            .first()
            .map(|member| member.dims.as_slice())
            .or_else(|| {
                self.empty_layout
                    .as_ref()
                    .map(|layout| layout.dims.as_slice())
            })
    }

    /// Results in the order arguments were supplied.
    pub fn members(&self) -> &[SimulationResult] {
        &self.members
    }

    /// Borrow each density matrix in row-major sweep order.
    #[doc = include_str!("../python_links/SweepResult/density_matrices.md")]
    pub fn density_matrices(&self) -> impl ExactSizeIterator<Item = &DensityResult> {
        self.members.iter().map(|member| &member.density)
    }

    /// One member by its index on each axis.
    pub fn get(&self, index: &[usize]) -> Option<&SimulationResult> {
        self.members.get(sweep_offset(&self.shape, index)?)
    }

    /// Copy the selected row-major member indices into a new sweep with the given shape.
    ///
    /// An empty selection retains the source sweep's carriers and dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape cannot hold the selection or an index is out of bounds.
    pub fn select(&self, indices: &[usize], shape: &[usize]) -> Result<Self, Error> {
        check_sweep_member_count(indices.len(), shape)?;
        let members = indices
            .iter()
            .map(|&index| {
                self.members
                    .get(index)
                    .cloned()
                    .ok_or_else(|| invalid(format!("sweep member index {index} is out of bounds")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let empty_layout = if members.is_empty() {
            self.members
                .first()
                .map(SweepLayout::from_member)
                .or_else(|| self.empty_layout.clone())
        } else {
            None
        };
        Ok(Self {
            shape: shape.to_vec(),
            members,
            empty_layout,
        })
    }

    /// Population of the selected carrier and level for all sweep points.
    #[doc = include_str!("../python_links/SweepResult/level_population.md")]
    pub fn level_population(&self, qudit: i64, level: usize) -> Option<Vec<f64>> {
        if let Some(layout) = &self.empty_layout {
            return (level < layout.dimension(qudit)?).then(Vec::new);
        }
        self.members
            .iter()
            .map(|member| member.level_population(qudit, level))
            .collect()
    }

    /// Populations of all levels of the selected carrier, in row-major sweep order.
    #[doc = include_str!("../python_links/SweepResult/level_populations.md")]
    pub fn level_populations(&self, qudit: i64) -> Option<Vec<Vec<f64>>> {
        if let Some(layout) = &self.empty_layout {
            layout.dimension(qudit)?;
        }
        self.members
            .iter()
            .map(|member| member.level_populations(qudit))
            .collect()
    }
}

pub(super) fn sweep_offset(shape: &[usize], index: &[usize]) -> Option<usize> {
    if index.len() != shape.len() {
        return None;
    }
    index
        .iter()
        .zip(shape)
        .try_fold(0, |flat, (&i, &dim)| (i < dim).then(|| flat * dim + i))
}

fn sweep_size(shape: &[usize]) -> Result<usize, Error> {
    shape
        .iter()
        .try_fold(1usize, |size, dim| size.checked_mul(*dim))
        .ok_or_else(|| invalid("sweep shape exceeds the supported range"))
}

fn check_sweep_member_count(count: usize, shape: &[usize]) -> Result<(), Error> {
    let expected = sweep_size(shape)?;
    if count != expected {
        return Err(invalid(format!("sweep shape requires {expected} members")));
    }
    Ok(())
}

pub(super) fn sweep_rows<A: AsRef<[Argument]>>(
    shape: &[usize],
    arguments: impl IntoIterator<Item = A>,
) -> Result<Vec<A>, Error> {
    let expected = sweep_size(shape)?;
    let rows: Vec<_> = arguments
        .into_iter()
        .take(expected.saturating_add(1))
        .collect();
    if rows.len() != expected {
        return Err(invalid(format!(
            "sweep shape requires {expected} argument rows"
        )));
    }
    for (row_index, row) in rows.iter().enumerate() {
        for (argument_index, &argument) in row.as_ref().iter().enumerate() {
            if let Argument::Float(value) = argument
                && !value.is_finite()
            {
                return Err(invalid(format!(
                    "sweep row {row_index} argument {argument_index} must be finite, got {value:?}"
                )));
            }
        }
    }
    Ok(rows)
}

/// Specialize and simulate each argument row using one compiled kernel.
#[doc = include_str!("../python_links/simulation/simulate_sweep.md")]
pub fn simulate_sweep<A: AsRef<[Argument]>>(
    program: &CompiledKernel,
    shape: &[usize],
    arguments: impl IntoIterator<Item = A>,
    options: &SimOptions<'_>,
) -> Result<SweepResult, CompileError> {
    validate_accuracy(options)?;
    validate_time_step(options)?;
    let options = SimOptions {
        accuracy: None,
        ..*options
    };
    let rows = sweep_rows(shape, arguments)?;
    let members = rows
        .into_iter()
        .map(|args| {
            let scheduled = program.lower(args.as_ref())?;
            Ok(simulate(&scheduled, &options)?)
        })
        .collect::<Result<_, CompileError>>()?;
    Ok(SweepResult {
        shape: shape.to_vec(),
        members,
        empty_layout: None,
    })
}

#[derive(Clone)]
struct Path {
    entries: Vec<Vec<i64>>,
    true_levels: Vec<i64>,
    iq_populations: Vec<Arc<[f64]>>,
    state: Arc<DensityResult>,
    module: Option<Arc<Module>>,
    pending_reply: Option<PendingReply>,
    calls: Vec<CallRecord>,
    time: f64,
    end: f64,
    probability: f64,
    shots: usize,
    shot_ids: Option<Arc<[usize]>>,
    next_expectation: usize,
    values: BTreeMap<i64, Complex64>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Readout(i64, Vec<i64>);

struct Operator<'a> {
    number: i64,
    time: f64,
    readouts_before: i64,
    modes: Vec<usize>,
    matrix: &'a [Complex64],
}

pub(super) fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

fn check_initial_vector(values: &[Complex64], dimension: usize) -> Result<(), Error> {
    if values.len() != dimension
        || values
            .iter()
            .any(|entry| !(entry.real.is_finite() && entry.imaginary.is_finite()))
    {
        return Err(invalid(
            "initial state vector must be finite and match the register",
        ));
    }
    let norm = values
        .iter()
        .map(|term| term.real * term.real + term.imaginary * term.imaginary)
        .sum::<f64>()
        .sqrt();
    if (norm - 1.0).abs() > 1e-9 {
        return Err(invalid("initial state vector must have norm 1"));
    }
    Ok(())
}

fn initial_vector(
    values: &[Complex64],
    dimension: usize,
    density: &mut Vec<Complex64>,
) -> Result<(), Error> {
    check_initial_vector(values, dimension)?;
    for row in values {
        density.extend(values.iter().map(|column| {
            Complex64::new(
                row.real * column.real + row.imaginary * column.imaginary,
                row.imaginary * column.real - row.real * column.imaginary,
            )
        }));
    }
    Ok(())
}

fn check_initial_density(initial: &[Complex64], dimension: usize) -> Result<(), Error> {
    if dimension.checked_mul(dimension) != Some(initial.len())
        || initial
            .iter()
            .any(|x| !x.real.is_finite() || !x.imaginary.is_finite())
    {
        return Err(invalid(
            "initial density must be finite and match the register",
        ));
    }
    let trace = initial
        .iter()
        .step_by(dimension + 1)
        .fold(Complex64::default(), |trace, entry| {
            Complex64::new(trace.real + entry.real, trace.imaginary + entry.imaginary)
        });
    if (trace.real - 1.0).hypot(trace.imaginary) > 1e-9 {
        return Err(invalid("initial density must have unit trace"));
    }
    for (row, entries) in initial.chunks_exact(dimension).enumerate() {
        for (column, value) in entries.iter().take(row).enumerate() {
            let other = initial[column * dimension + row];
            if (value.real - other.real).hypot(value.imaginary + other.imaginary) > 1e-9 {
                return Err(invalid("initial density must be Hermitian"));
            }
        }
        if entries[row].imaginary.abs() > 0.5e-9 {
            return Err(invalid("initial density must be Hermitian"));
        }
    }
    Ok(())
}

const DENSITY_EIGENVALUE_TOLERANCE: f64 = 1e-3;

// Test whether the Hermitian density shifted by the allowed negative
// eigenvalue tolerance admits a Cholesky factorization. The factor is needed
// only for validation and can overwrite the density's reserved output storage.
fn check_density_eigenvalues(
    initial: &[Complex64],
    dimension: usize,
    workspace: &mut Vec<Complex64>,
) -> Result<(), Error> {
    let negative_eigenvalue = || invalid("initial density must have no eigenvalue below -0.001");

    // The eigenvalues of a diagonal density are already available.
    if initial
        .chunks_exact(dimension)
        .enumerate()
        .all(|(row, entries)| {
            entries
                .iter()
                .enumerate()
                .all(|(column, value)| row == column || *value == Complex64::default())
        })
    {
        if initial
            .iter()
            .step_by(dimension + 1)
            .any(|entry| entry.real < -DENSITY_EIGENVALUE_TOLERANCE)
        {
            return Err(negative_eigenvalue());
        }
        return Ok(());
    }

    workspace.extend_from_slice(initial);
    // Include a roundoff allowance so that a matrix whose lowest eigenvalue
    // equals the bound can be factored with positive pivots.
    let shift = DENSITY_EIGENVALUE_TOLERANCE + f64::EPSILON * dimension as f64;
    for column in 0..dimension {
        let pivot = workspace[column * dimension + column].real + shift;
        if pivot <= 0.0 || !pivot.is_finite() {
            return Err(negative_eigenvalue());
        }
        let scale = pivot.sqrt().recip();
        for row in column + 1..dimension {
            let entry = &mut workspace[row * dimension + column];
            entry.real *= scale;
            entry.imaginary *= scale;
        }
        for row in column + 1..dimension {
            let left = workspace[row * dimension + column];
            for other in column + 1..=row {
                let right = workspace[other * dimension + column];
                let entry = &mut workspace[row * dimension + other];
                entry.real -= left.real * right.real + left.imaginary * right.imaginary;
                entry.imaginary -= left.imaginary * right.real - left.real * right.imaginary;
            }
        }
    }
    workspace.clear();
    Ok(())
}

fn mode(modes: &[i64], qudit: i64) -> Result<usize, Error> {
    modes.iter().position(|id| *id == qudit).ok_or_else(|| {
        invalid(format!(
            "physical carrier {qudit} is outside the simulation register"
        ))
    })
}

pub(super) fn dimensions(program: &CpuProgramOptions<'_>) -> Result<Vec<usize>, Error> {
    let mut dims = Vec::with_capacity(program.modes.len());
    for (index, qudit) in program.modes.iter().copied().enumerate() {
        if program.modes[..index].contains(&qudit) {
            return Err(invalid(format!("physical carrier {qudit} occurs twice")));
        }
        let count = usize::try_from(qudit)
            .ok()
            .and_then(|id| program.level_counts.get(id))
            .and_then(|count| usize::try_from(*count).ok())
            .filter(|count| *count >= 2)
            .ok_or_else(|| {
                invalid(format!(
                    "physical carrier {qudit} needs at least two levels"
                ))
            })?;
        dims.push(count);
    }
    if dims.is_empty() {
        return Err(invalid(
            "select the physical carriers in the simulation register",
        ));
    }
    Ok(dims)
}

fn operator<'a>(
    stop: ExpectationStop,
    clock: f64,
    dims: &[usize],
    options: &SimOptions<'a>,
) -> Result<Operator<'a>, Error> {
    if stop.start_cycles < 0 {
        return Err(invalid(format!(
            "expectation {} is not placed in time",
            stop.number
        )));
    }
    let modes = stop
        .qudits
        .iter()
        .map(|qudit| mode(options.program.modes, *qudit))
        .collect::<Result<Vec<_>, _>>()?;
    let matrix = options
        .expectations
        .iter()
        .find(|(number, _)| *number == stop.number)
        .map(|(_, matrix)| *matrix)
        .ok_or_else(|| {
            invalid(format!(
                "expectation {} ({}) needs an operator matrix",
                stop.number, stop.name
            ))
        })?;
    let dim: usize = modes.iter().map(|i| dims[*i]).product();
    if dim.checked_mul(dim) != Some(matrix.len())
        || matrix
            .iter()
            .any(|x| !x.real.is_finite() || !x.imaginary.is_finite())
    {
        return Err(invalid(format!(
            "expectation {} needs a finite {dim} × {dim} matrix",
            stop.number
        )));
    }
    Ok(Operator {
        number: stop.number,
        time: stop.start_cycles as f64 / clock,
        readouts_before: stop.readouts_before,
        modes,
        matrix,
    })
}

fn expectation(state: &DensityResult, dims: &[usize], op: &Operator<'_>) -> Complex64 {
    let strides: Vec<_> = dims
        .iter()
        .scan(1, |stride, dim| {
            let previous = *stride;
            *stride *= dim;
            Some(previous)
        })
        .collect();
    let coordinates = |basis: usize| -> (usize, usize) {
        // Matrix axes follow the statement's qudit order. The last axis varies fastest.
        let (index, reduced) = op.modes.iter().fold((0, basis), |(index, reduced), &m| {
            let level = basis / strides[m] % dims[m];
            (index * dims[m] + level, reduced - level * strides[m])
        });
        (index, reduced)
    };
    let width: usize = op.modes.iter().map(|i| dims[*i]).product();
    let mut value = Complex64::default();
    for (i, rho_row) in state.density.chunks_exact(state.dimension).enumerate() {
        let (row, other) = coordinates(i);
        for (j, rho) in rho_row.iter().enumerate() {
            let (column, remaining) = coordinates(j);
            if other == remaining {
                let entry = op.matrix[column * width + row];
                value.real += rho.real * entry.real - rho.imaginary * entry.imaginary;
                value.imaginary += rho.real * entry.imaginary + rho.imaginary * entry.real;
            }
        }
    }
    value
}

fn projections(
    state: &DensityResult,
    dims: &[usize],
    mode: usize,
) -> Vec<(f64, Arc<DensityResult>)> {
    let stride: usize = dims[..mode].iter().product();
    let level = |i: usize| i / stride % dims[mode];
    (0..dims[mode])
        .map(|outcome| {
            let weight = (0..state.dimension)
                .filter(|&i| level(i) == outcome)
                .map(|i| state.density[i * (state.dimension + 1)].real)
                .sum::<f64>()
                .max(0.0);
            let mut density = vec![Complex64::default(); state.density.len()];
            if weight > 0.0 {
                for (index, entry) in density.iter_mut().enumerate() {
                    if level(index / state.dimension) == outcome
                        && level(index % state.dimension) == outcome
                    {
                        let source = state.density[index];
                        *entry = Complex64::new(source.real / weight, source.imaginary / weight);
                    }
                }
            }
            (
                weight,
                Arc::new(DensityResult {
                    dimension: state.dimension,
                    density,
                }),
            )
        })
        .collect()
}

fn assignment_tables<'a>(
    assignments: &[ReadoutAssignment<'a>],
) -> Result<BTreeMap<i64, &'a [&'a [f64]]>, Error> {
    let mut tables = BTreeMap::new();
    for assignment in assignments {
        if assignment.qudit < 0
            || tables
                .insert(assignment.qudit, assignment.probabilities)
                .is_some()
        {
            return Err(invalid(
                "readout assignment carriers must be distinct and nonnegative",
            ));
        }
        let Some(first) = assignment.probabilities.first() else {
            return Err(invalid("readout assignment needs at least one true level"));
        };
        for row in assignment.probabilities {
            if row.is_empty() || row.len() != first.len() {
                return Err(invalid(
                    "readout assignment rows must have the same nonzero width",
                ));
            }
            if row.iter().any(|value| !(0.0..=1.0).contains(value))
                || (row.iter().sum::<f64>() - 1.0).abs() > 1e-9
            {
                return Err(invalid(
                    "readout assignment rows must be probability distributions",
                ));
            }
        }
    }
    Ok(tables)
}

struct Outcome {
    actual: usize,
    reported: usize,
    probability: f64,
}

fn outcomes(projected: &[(f64, Arc<DensityResult>)], assignment: &[&[f64]]) -> Vec<Outcome> {
    let mut outcomes = Vec::new();
    for (actual, (weight, _)) in projected.iter().enumerate() {
        if let Some(row) = assignment.get(actual) {
            for (reported, probability) in row.iter().enumerate() {
                if *probability > 0.0 {
                    outcomes.push(Outcome {
                        actual,
                        reported,
                        probability: weight * probability,
                    });
                }
            }
        } else {
            outcomes.push(Outcome {
                actual,
                reported: actual,
                probability: *weight,
            });
        }
    }
    outcomes
}

fn evolve(
    program: &Scheduled,
    options: &SimOptions<'_>,
    path: &mut Path,
    end: f64,
    on_cpu_failure: impl FnOnce(Error, Option<f64>) -> Error,
) -> Result<(), Error> {
    if end > path.time {
        let entries: Vec<_> = path.entries.iter().map(Vec::as_slice).collect();
        let steps = if let Some(dt_ns) = options.dt_ns {
            let count = ((end - path.time) / dt_ns).ceil();
            if count >= i64::MAX as f64 {
                return Err(invalid(
                    "integration step count exceeds the supported range",
                ));
            }
            count.max(1.0) as usize
        } else {
            options.program.steps
        };
        let settings = CpuProgramOptions {
            window_ns: Some([path.time, end]),
            path: &entries,
            steps,
            initial_density: &path.state.density,
            ..options.program
        };
        let state = match options.backend {
            SimulationBackend::Cpu => path
                .module
                .as_deref()
                .unwrap_or_else(|| program.simulation_module())
                .propagate_cpu_window(
                    &settings,
                    !options.handlers.is_empty()
                        || !options.handlers_with_history.is_empty()
                        || !program.random_indices().is_empty(),
                    program.pair_controls(),
                )
                .map_err(|error| {
                    let step = (steps != 0).then_some((end - path.time) / steps as f64);
                    on_cpu_failure(error, step)
                })?,
            SimulationBackend::Gpu(runtime) => program.propagate_gpu(runtime, &settings)?,
        };
        if state.dimension != path.state.dimension {
            return Err(Error::InvalidNativeOutput {
                operation: "simulation",
                reason: "register dimension changed during evolution",
            });
        }
        path.state = Arc::new(state);
        path.time = end;
    }
    Ok(())
}

fn started_before(cycles: Option<i64>, clock: f64, time: f64) -> bool {
    cycles.is_some_and(|cycles| (cycles as f64 / clock) < time)
}

fn check_evolved_prefix(before: &Detail, after: &Detail, time: f64) -> Result<(), Error> {
    fn pulses(
        detail: &Detail,
        time: f64,
    ) -> impl Iterator<Item = (&crate::Pulse, Option<&crate::export::Waveform>)> {
        detail
            .pulses
            .iter()
            .filter(move |pulse| started_before(pulse.start_cycles, detail.clock_ghz, time))
            .map(|pulse| {
                (
                    pulse,
                    pulse
                        .waveform
                        .and_then(|waveform| detail.waveform(waveform)),
                )
            })
    }
    fn acquisitions(
        detail: &Detail,
        time: f64,
    ) -> impl Iterator<Item = (&crate::Acquisition, Option<&crate::export::Waveform>)> {
        detail
            .acquisitions
            .iter()
            .filter(move |acquisition| {
                started_before(acquisition.window_start_cycles, detail.clock_ghz, time)
            })
            .map(|acquisition| (acquisition, detail.waveform(acquisition.weights)))
    }
    if before.lines == after.lines
        && pulses(before, time).eq(pulses(after, time))
        && acquisitions(before, time).eq(acquisitions(after, time))
    {
        Ok(())
    } else {
        Err(invalid(
            "a classical reply rescheduled a pulse or acquisition that already started",
        ))
    }
}

struct CallPoint {
    offset: usize,
    measurement: usize,
    model: CallbackPoint,
}

fn prepare_call_points(
    module: &Module,
    path: &Path,
    call: &ClassicalIqCall,
    models: &BTreeMap<i64, &IqCallbackModel<'_>>,
    clock: f64,
) -> Result<Vec<CallPoint>, Error> {
    if call.iq_inputs.is_empty() {
        return Ok(Vec::new());
    }
    let entries: Vec<_> = path.entries.iter().map(Vec::as_slice).collect();
    let signals = module.readout_signals(&entries)?;
    call.iq_inputs
        .iter()
        .map(|source| {
            let signal = signals
                .iter()
                .find(|signal| {
                    signal.readout == source.readout && signal.iteration == source.iteration
                })
                .ok_or_else(|| invalid("IQ callback source was not played on this path"))?;
            let model = signal
                .qudit
                .and_then(|qudit| models.get(&qudit))
                .ok_or_else(|| invalid("IQ callback source has no carrier model"))?;
            let position = entries
                .iter()
                .position(|entry| {
                    entry[0] == source.readout && entry[1..entry.len() - 1] == source.iteration
                })
                .ok_or_else(|| invalid("IQ callback source was not measured on this path"))?;
            let level = path.true_levels[position] as usize;
            let model = model.point(signal, clock, level, &path.iq_populations[position])?;
            Ok(CallPoint {
                offset: source.value_offset,
                measurement: position,
                model,
            })
        })
        .collect()
}

#[derive(Clone)]
struct CallbackReply {
    values: Vec<f64>,
    record: CallRecord,
}

struct ReplyGroup {
    reply: CallbackReply,
    probability: f64,
    draws: usize,
    shot_ids: Vec<usize>,
}

#[derive(Clone)]
struct PendingReply {
    submit: i64,
    reply: CallbackReply,
}

#[derive(Clone)]
struct FedIq {
    sample: CallbackIqSample,
    draw: DrawnIq,
}

fn call_answers(
    call: &ClassicalIqCall,
    handler: Handler<'_>,
    points: &[CallPoint],
    path: &Path,
    mut retained: Option<&mut [Vec<FedIq>]>,
    random: &mut Sampler,
    group_by_arguments: bool,
) -> Result<Vec<ReplyGroup>, Error> {
    let mut groups = BTreeMap::new();
    let mut replies: Vec<ReplyGroup> = Vec::new();
    let mut input = call.input_values.clone();
    let schema = ClassicalStop::schema(call)?;
    let draws = if points.is_empty() { 1 } else { path.shots };
    let shot_ids = path.shot_ids.as_deref().filter(|_| !points.is_empty());
    for draw in 0..draws {
        let id = shot_ids.map(|ids| ids[draw]);
        for point in points {
            let mut drawn = point.model.sample(random);
            input[point.offset] = drawn.point.real;
            input[point.offset + 1] = drawn.point.imaginary;
            if let Some((retained, id)) = retained.as_deref_mut().zip(id) {
                let wire = [drawn.point.real as f32, drawn.point.imaginary as f32];
                drawn.point = Complex64::new(f64::from(wire[0]), f64::from(wire[1]));
                retained[id].push(FedIq {
                    sample: CallbackIqSample {
                        measurement: point.measurement,
                        call: path.calls.len(),
                        value_offset: point.offset,
                        point: wire,
                    },
                    draw: drawn,
                });
            }
        }
        let decoded = ClassicalStop::decode(&schema, &input)?;
        let answer = handler.call(&decoded.arguments, &path.calls)?;
        let values = decoded.answer(&call.function, &answer)?;
        let value_key: Vec<_> = values
            .iter()
            .map(|value| if *value == 0.0 { 0 } else { value.to_bits() })
            .collect();
        // A later callback can distinguish two IQ draws whose replies agree.
        // Keep those calls on distinct histories when a handler reads history.
        let argument_key = if group_by_arguments {
            let fields = decoded
                .arguments
                .iter()
                .map(crate::wire::Value::as_field)
                .collect::<Vec<_>>();
            schema.pack(crate::wire::Part::Arguments, &fields)?
        } else {
            Vec::new()
        };
        let group = *groups.entry((value_key, argument_key)).or_insert_with(|| {
            let index = replies.len();
            replies.push(ReplyGroup {
                reply: CallbackReply {
                    values,
                    record: CallRecord {
                        function: call.function.clone(),
                        start_ns: call.start_ns,
                        timing: call.timing,
                        in_time: true,
                        arguments: decoded.arguments,
                        answer,
                    },
                },
                probability: 1.0,
                draws: 0,
                shot_ids: Vec::new(),
            });
            index
        });
        let group = &mut replies[group];
        group.draws += 1;
        if let Some(id) = id {
            group.shot_ids.push(id);
        }
    }
    Ok(replies)
}

fn random_replies(
    call: &ClassicalIqCall,
    count: i64,
    path: &Path,
    sampled: bool,
    random: &mut Sampler,
) -> Result<Vec<ReplyGroup>, Error> {
    let reply = |value, draws, shot_ids| ReplyGroup {
        reply: CallbackReply {
            values: vec![value as f64],
            record: CallRecord {
                function: call.function.clone(),
                start_ns: call.start_ns,
                timing: call.timing,
                in_time: true,
                arguments: Vec::new(),
                answer: vec![Value::I64(vec![value])],
            },
        },
        probability: 1.0 / count as f64,
        draws,
        shot_ids,
    };
    if sampled {
        let mut drawn = BTreeMap::<i64, (usize, Vec<usize>)>::new();
        for shot in 0..path.shots {
            let (draws, ids) = drawn.entry(random.index(count)).or_default();
            *draws += 1;
            if let Some(shot_ids) = &path.shot_ids {
                ids.push(shot_ids[shot]);
            }
        }
        return Ok(drawn
            .into_iter()
            .map(|(v, (n, ids))| reply(v, n, ids))
            .collect());
    }
    let limit = usize::try_from(count)
        .map_err(|_| invalid("the random source has too many exact branches"))?;
    let mut replies = Vec::new();
    replies
        .try_reserve_exact(limit)
        .map_err(|_| invalid("the random source has too many exact branches"))?;
    replies.extend((0..count).map(|value| reply(value, 0, Vec::new())));
    Ok(replies)
}

fn reply_paths(
    path: &Path,
    call: &ClassicalIqCall,
    replies: Vec<ReplyGroup>,
    options: &SimOptions<'_>,
    sampled: bool,
    split_shots: bool,
    random: &mut Sampler,
) -> Vec<Path> {
    let timeout = call.timing.timeout_ns;
    let total_shots = options.shots_count.unwrap_or_default();
    let in_time_probability = match timeout {
        Some(timeout) if !options.latency_branching && total_shots == 0 => {
            f64::from(u8::from(call.timing.nominal_ns <= timeout))
        }
        _ => call.timing.in_time_probability(),
    };
    let mut paths = Vec::new();
    for group in replies.into_iter().rev() {
        let draws = if split_shots { group.draws } else { path.shots };
        let mut ids = path.shot_ids.as_ref().map(|ids| {
            if split_shots {
                group.shot_ids.into()
            } else {
                Arc::clone(ids)
            }
        });
        let mut split = None;
        let received = if sampled && in_time_probability > 0.0 && in_time_probability < 1.0 {
            split = ids.as_ref().map(|_| [Vec::new(), Vec::new()]);
            let mut received = 0;
            for draw in 0..draws {
                let in_time = usize::from(random.unit() < in_time_probability);
                received += in_time;
                if let Some((ids, split)) = ids.as_ref().zip(split.as_mut()) {
                    split[in_time].push(ids[draw]);
                }
            }
            received
        } else {
            draws * usize::from(in_time_probability == 1.0)
        };
        for (in_time, probability, count) in [
            (false, 1.0 - in_time_probability, draws - received),
            (true, in_time_probability, received),
        ] {
            let weight = if sampled {
                count as f64 / total_shots as f64
            } else {
                path.probability * group.probability * probability
            };
            if weight <= NEGLIGIBLE {
                continue;
            }
            let mut next = path.clone();
            next.probability = weight;
            next.shots = count;
            next.shot_ids = match &mut split {
                Some(split) => Some(std::mem::take(&mut split[usize::from(in_time)]).into()),
                None => ids.take(),
            };
            let mut reply = group.reply.clone();
            if timeout.is_some() {
                reply.values.insert(0, f64::from(u8::from(in_time)));
                if !in_time {
                    reply.record.in_time = false;
                    reply.record.answer.clear();
                }
            }
            next.pending_reply = Some(PendingReply {
                submit: call.index,
                reply,
            });
            paths.push(next);
        }
    }
    paths
}

pub(crate) struct Sampler(pub(crate) u64);

impl Sampler {
    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(crate) fn unit(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub(crate) fn index(&mut self, count: i64) -> i64 {
        let count = count as u64;
        let limit = u64::MAX - u64::MAX % count;
        loop {
            let draw = self.word();
            if draw < limit {
                return (draw % count) as i64;
            }
        }
    }

    fn draw(&mut self, weights: &[f64]) -> usize {
        let mut draw = self.unit() * weights.iter().sum::<f64>();
        let mut last = 0;
        for (index, weight) in weights.iter().copied().enumerate() {
            if weight > 0.0 {
                last = index;
                if draw < weight {
                    return index;
                }
                draw -= weight;
            }
        }
        last
    }
}

/// Evolve a scheduled program, following measurements and evaluating its expectations.
///
/// Rust-recorded loops with host callbacks use a separate schedule with a
/// submit site for each iteration. Imported schedules and schedules edited
/// with idle fills require a distinct submit site per callback execution.
///
/// Leave the modes empty to use the program's physical carriers in increasing
/// order. With inferred modes, missing or zero level counts use the target's
/// model, and an unspecified initial state uses its thermal populations.
/// Typed targets also supply scalar T1 and Ramsey T2*, measured exchange
/// couplings and static ZZ terms when the corresponding options are empty.
/// Transition-resolved decay and dephasing use local collapse operators.
/// Targets loaded from compiler-only JSON supply two levels and zero thermal
/// population when the document has no quantum-system model data.
///
/// A nonfinite dense CPU result returns [Error::SimulationDiverged] with
/// timestep guidance and the native diagnostic as its error source.
#[doc = include_str!("../python_links/simulate.md")]
pub fn simulate(program: &Scheduled, options: &SimOptions<'_>) -> Result<SimulationResult, Error> {
    simulate_with_grid(program, options, true)
}

pub(super) fn simulate_with_grid(
    program: &Scheduled,
    options: &SimOptions<'_>,
    adapt_large: bool,
) -> Result<SimulationResult, Error> {
    validate_accuracy(options)?;
    if matches!(options.backend, SimulationBackend::Cpu)
        && let Some(integrator) = options.integrator
        && integrator != SimulationIntegrator::Rk4
    {
        return Err(invalid(format!(
            "integrator='{}' is for backend='gpu': the CPU backend integrates with RK4; \
             leave integrator out, or pass backend='gpu'",
            integrator.native_name()
        )));
    }
    if options.shots_count == Some(0) {
        return Err(invalid("shots_count must be a positive int, got 0"));
    }
    let infer_timestep = options.program.modes.is_empty() || options.quantum_system.is_some();
    with_simulation_options(
        program,
        options,
        |program, options, cat, warning, operator_timing| {
            let mut result = simulate_resolved(
                program,
                options,
                infer_timestep,
                adapt_large,
                cat,
                operator_timing,
            )?;
            result.dressed_layout_warning = warning;
            Ok(result)
        },
    )
}

pub(super) fn validate_accuracy(options: &SimOptions<'_>) -> Result<(), Error> {
    if let Some(accuracy) = options.accuracy {
        if !accuracy.is_finite() || accuracy <= 0.0 {
            return Err(invalid("accuracy must be a positive finite number"));
        }
        if options.dt_ns.is_some() {
            return Err(invalid(
                "simulate() got both dt_ns and accuracy: a step passed as dt_ns is the step; \
                 pass one of them",
            ));
        }
        if options.program.steps != 0 {
            return Err(invalid("choose accuracy or a fixed step count"));
        }
    }
    Ok(())
}

pub(super) fn validate_time_step(options: &SimOptions<'_>) -> Result<(), Error> {
    if options
        .dt_ns
        .is_some_and(|step| !(step.is_finite() && step > 0.0))
    {
        return Err(invalid("dt_ns must be finite and positive"));
    }
    if options.dt_ns.is_some() && options.program.steps != 0 {
        return Err(invalid("choose dt_ns or a fixed step count"));
    }
    Ok(())
}

pub(super) fn simulate_resolved(
    program: &Scheduled,
    options: &SimOptions<'_>,
    infer_timestep: bool,
    adapt_large: bool,
    cat: Option<&CatModel>,
    operator_timing: super::coupling_operator::OperatorTiming,
) -> Result<SimulationResult, Error> {
    if !options.program.path.is_empty() {
        return Err(invalid(
            "the ensemble determines measurement paths from the schedule",
        ));
    }
    validate_time_step(options)?;
    let mut handlers = BTreeMap::new();
    let plain = options
        .handlers
        .iter()
        .map(|item| (item.function, Handler::Plain(item.handle)));
    let stateful = options
        .handlers_with_history
        .iter()
        .map(|item| (item.function, Handler::WithHistory(item.handle)));
    for (function, handler) in plain.chain(stateful) {
        if function.is_empty() || handlers.insert(function, handler).is_some() {
            return Err(invalid(
                "classical handler names must be unique and nonempty",
            ));
        }
    }
    let mut iq_models = BTreeMap::new();
    for model in options.iq_callbacks {
        if model.qudit < 0 || iq_models.insert(model.qudit, model).is_some() {
            return Err(invalid(
                "IQ callback models need distinct physical carriers",
            ));
        }
    }
    let has_classical = !handlers.is_empty() || !program.random_indices().is_empty();
    if matches!(options.backend, SimulationBackend::Gpu(_)) {
        program.check_gpu_support()?;
        if has_classical {
            return Err(invalid("classical host callbacks require CPU simulation"));
        }
    }
    let integrated = if matches!(options.backend, SimulationBackend::Gpu(_)) {
        options
            .integrator
            .map(|integrator| program.with_gpu_integrator(integrator.native_name()))
            .transpose()?
    } else {
        None
    };
    let program = integrated.as_ref().unwrap_or(program);
    let assignments = assignment_tables(options.readout_assignments)?;
    let thermal = options.program.thermal_populations;
    if thermal
        .iter()
        .any(|population| !(0.0..=1.0).contains(population))
    {
        return Err(invalid("thermal populations must be in [0, 1]"));
    }
    let all_modes = options.program.modes;
    let eliminated_cat = cat.filter(|cat| cat.buffer() == CatBuffer::Eliminated);
    let mut cat_modes = Vec::new();
    let mut reduced_modes = Vec::new();
    if let Some(cat) = eliminated_cat {
        let refuse = |reason: &str| {
            invalid(format!(
                "CatModel(buffer=\"eliminated\") does not simulate {reason}; simulate it with the buffer modeled"
            ))
        };
        if !matches!(options.backend, SimulationBackend::Cpu) {
            return Err(refuse("on the GPU backend"));
        }
        if options.shots_count.is_some() {
            return Err(refuse("shots"));
        }
        if options.readout != ReadoutMode::Ideal || !options.readout_assignments.is_empty() {
            return Err(refuse("readout errors"));
        }
        if has_classical
            || program
                .simulation_module()
                .next_classical_call_with_iq(&[])?
                .is_some()
        {
            return Err(refuse("a program with classical calls"));
        }
        if program.simulation_module().next_measurement(&[])?.is_some() {
            return Err(refuse("a program that measures"));
        }
        if !program
            .simulation_module()
            .expectation_stops()?
            .1
            .is_empty()
        {
            return Err(refuse("a program that records expectations"));
        }
        for (&storage, &buffer) in cat.cats() {
            if let Some(buffer_index) = all_modes.iter().position(|&qudit| qudit == buffer) {
                let storage_index = all_modes.iter().position(|&qudit| qudit == storage).ok_or_else(|| {
                    invalid(format!(
                        "the program drives buffer {buffer} without its storage {storage}, so nothing is left of it once the buffer is left out"
                    ))
                })?;
                cat_modes.extend([storage_index.to_string(), buffer_index.to_string()]);
            }
        }
        reduced_modes.extend(
            all_modes
                .iter()
                .copied()
                .filter(|mode| !cat.cats().values().any(|buffer| buffer == mode)),
        );
    }
    let output_modes = eliminated_cat.map_or(all_modes, |_| reduced_modes.as_slice());
    let dims = dimensions(&CpuProgramOptions {
        modes: output_modes,
        ..options.program
    })?;
    let prepared = if has_classical {
        program.prepare_classical_loops()?
    } else {
        None
    };
    let program = prepared.as_ref().unwrap_or(program);
    let modeled = program.simulation_with_system_crosstalk(options.program.modes)?;
    let program = modeled.as_ref().unwrap_or(program);
    let dimension = dims
        .iter()
        .try_fold(1usize, |n, dim| n.checked_mul(*dim))
        .ok_or_else(|| invalid("register dimension exceeds the supported range"))?;
    if let Some(cat) = eliminated_cat
        && dimension > cat.dense_up_to()
    {
        return Err(invalid(format!(
            "CatModel(buffer=\"eliminated\") simulates at most dense_up_to={} levels without the buffers, got {dimension}",
            cat.dense_up_to()
        )));
    }
    let takes_trajectories =
        cat.is_some_and(|cat| cat.buffer() == CatBuffer::Modeled && dimension > cat.dense_up_to());
    if takes_trajectories && dimension > MAX_TRAJECTORY_DIMENSION {
        return Err(invalid(format!(
            "this CPU trajectory solver supports at most {MAX_TRAJECTORY_DIMENSION} register levels"
        )));
    }
    if !takes_trajectories
        && matches!(options.backend, SimulationBackend::Cpu)
        && dimension > MAX_PROGRAM_DIMENSION
    {
        return Err(invalid(format!(
            "the CPU propagator supports at most {MAX_PROGRAM_DIMENSION} register levels",
        )));
    }
    let cells = if takes_trajectories {
        0
    } else {
        dimension
            .checked_mul(dimension)
            .ok_or_else(|| invalid("density matrix size exceeds the supported range"))?
    };
    let mut density = Vec::new();
    if !takes_trajectories {
        density
            .try_reserve_exact(cells)
            .map_err(|_| invalid("density matrix exceeds the available storage"))?;
        let initial = options.program.initial_density;
        if let Some(vector) = options.initial_state_vector {
            if !initial.is_empty() {
                return Err(invalid(
                    "specify an initial state vector or a density matrix",
                ));
            }
            initial_vector(vector, dimension, &mut density)?;
        } else if initial.is_empty() {
            density.resize(cells, Complex64::default());
            if thermal.is_empty() {
                density[0].real = 1.0;
            } else {
                let mode_weights: Vec<_> = dims
                    .iter()
                    .zip(output_modes)
                    .map(|(&levels, &qudit)| {
                        thermal_weights(levels, thermal.get(qudit as usize).copied().unwrap_or(0.0))
                    })
                    .collect();
                for (basis, entry) in density.iter_mut().step_by(dimension + 1).enumerate() {
                    let mut index = basis;
                    let mut weight = 1.0;
                    for weights in &mode_weights {
                        weight *= weights[index % weights.len()];
                        index /= weights.len();
                    }
                    entry.real = weight;
                }
            }
        } else {
            check_initial_density(initial, dimension)?;
            check_density_eigenvalues(initial, dimension, &mut density)?;
            density.extend_from_slice(initial);
        }
    }
    let (clock, stops) = program.simulation_module().expectation_stops()?;
    let has_expectations = !stops.is_empty();
    if has_expectations && options.iq && !takes_trajectories {
        return Err(Error::UnsupportedFeature(
            "simulate(iq=True): a program that takes expectations keeps no IQ points \
             for result.iq; simulate it without iq=True",
        ));
    }
    if has_expectations && matches!(options.backend, SimulationBackend::Gpu(_)) {
        return Err(Error::UnsupportedFeature(
            "a program that takes an expectation is not simulated on the GPU (backend='gpu') yet",
        ));
    }
    if has_expectations && has_classical {
        return Err(Error::UnsupportedFeature(
            "a program that takes an expectation is not simulated with classical calls yet",
        ));
    }
    let sampled = options.branches == BranchCoverage::Sampled;
    if has_expectations && sampled && !takes_trajectories {
        return Err(Error::UnsupportedFeature(
            "a program that takes an expectation is not simulated with branches='sampled' yet",
        ));
    }
    let reduced = if cat_modes.is_empty() {
        None
    } else {
        Some(program.with_simulation_physics(&format!(
            "{{qop.eliminated_cat_modes = array<i64: {}>, qop.eliminated_cat_cycle_ns = {:.17e} : f64}}",
            cat_modes.join(", "),
            clock.recip()
        ))?)
    };
    let program = reduced.as_ref().unwrap_or(program);
    let explicit_timestep = options.dt_ns;
    let rotation = operator_timing.rotation;
    // Explicit accuracy also uses a schedule grid on small CPU registers.
    // Callers with explicit modes or coupling drives can let the native
    // interval choose its own grid.
    let cpu_accuracy = dimension <= 4
        && options.accuracy.is_some()
        && matches!(options.backend, SimulationBackend::Cpu);
    let automatic_timestep = ((infer_timestep || cpu_accuracy || rotation.is_some())
        && eliminated_cat.is_none()
        && explicit_timestep.is_none()
        && options.program.steps == 0
        && options.program.flux_tunings.is_empty()
        && !operator_timing.native_steps
        && options.program.two_photon_couplings.is_empty())
    .then(|| {
        default_timestep(
            clock,
            &options.program,
            program.target().qudit_frequencies_hz(),
            program.is_neutral_atom_model(),
            rotation,
        )
    });
    let options_with_timestep = SimOptions {
        dt_ns: explicit_timestep.or(automatic_timestep),
        ..*options
    };
    let options = &options_with_timestep;
    let adaptive_waits = has_classical
        && program
            .simulation_module()
            .timing()?
            .breaks
            .iter()
            .any(|point| point.cause == "wait");
    let times = match options.program.window_ns {
        Some(times) => times,
        None => [0.0, program.duration_cycles()? as f64 / clock],
    };
    if times.iter().any(|time| !time.is_finite()) || times[1] < times[0] {
        return Err(invalid("the simulation window must be finite and ordered"));
    }
    let proportional_accuracy = options
        .accuracy
        .filter(|_| times[1] > times[0])
        .map(|accuracy| accuracy / (times[1] - times[0]))
        .filter(|accuracy| *accuracy > 0.0 && accuracy.is_finite());
    let adapted = if takes_trajectories || !matches!(options.backend, SimulationBackend::Cpu) {
        None
    } else if dimension > 4 {
        if adapt_large && automatic_timestep.is_some() {
            Some(program.with_cpu_adaptive_grid(clock.recip())?)
        } else {
            None
        }
    } else if cpu_accuracy
        && let Some(schedule_step) = automatic_timestep
        && let Some(tolerance_per_ns) = proportional_accuracy
    {
        let maximum_step = coarsest_timestep(
            clock,
            &options.program,
            program.target().qudit_frequencies_hz(),
            schedule_step,
            rotation,
        );
        Some(program.with_cpu_accuracy(tolerance_per_ns, maximum_step, clock.recip())?)
    } else {
        None
    };
    let program = adapted.as_ref().unwrap_or(program);
    let evolve_path = |path: &mut Path, end| {
        evolve(program, options, path, end, |failure, step| {
            // The C API groups the dense RK4 overflow with invalid values.
            // Only its specific diagnostic is an integration failure.
            match failure {
                Error::Native(error)
                    if error.status == cudaq_pulse_sys::CQP_ERR_INVALID_VALUE
                        && error.code == cudaq_pulse_sys::CQP_CODE_WRONG_ARGUMENT
                        && error.message.as_deref()
                            == Some("CPU simulation diverged; use smaller time steps") =>
                {
                    let message = divergence_message(
                        explicit_timestep,
                        step.filter(|_| eliminated_cat.is_none()),
                        clock,
                        &options.program,
                        program.target().qudit_frequencies_hz(),
                        rotation,
                    );
                    Error::SimulationDiverged { message, error }
                }
                error => error,
            }
        })
    };
    let mut operators = stops
        .into_iter()
        .map(|stop| operator(stop, clock, &dims, options))
        .collect::<Result<Vec<_>, _>>()?;
    operators.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| (a.readouts_before, a.number).cmp(&(b.readouts_before, b.number)))
    });
    operators.retain(|op| op.time <= times[1]);
    if takes_trajectories {
        return trajectory::simulate(program, options, dims, operators, times);
    }
    let shots = options.shots_count.unwrap_or_default();
    if options.iq && shots == 0 {
        return Err(invalid("IQ results require positive shots"));
    }
    if options.retain_callback_iq && (!sampled || shots == 0) {
        return Err(invalid(
            "retaining callback IQ requires sampled branches and positive shots",
        ));
    }
    if sampled && shots == 0 {
        return Err(invalid("sampled branches require positive shots"));
    }
    let mut sampler = Sampler(options.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    }));
    let result_iq_seed = sampler.0;
    let mut iq_random = Sampler(sampler.0 ^ 0x7c50_4598_4531_d3b5);
    let mut latency_random = Sampler(sampler.0 ^ 0xca24_621d_54a8_ea61);
    let mut index_random = Sampler(sampler.0 ^ 0x81b2_3d6c_088b_6c21);
    let mut seen = BTreeMap::new();
    let mut leaves = Vec::new();
    let mut retained = (options.retain_callback_iq
        || options.iq && sampled && !handlers.is_empty())
    .then(|| vec![Vec::new(); shots]);
    let mut pending = vec![Path {
        entries: Vec::new(),
        true_levels: Vec::new(),
        iq_populations: Vec::new(),
        state: Arc::new(DensityResult { dimension, density }),
        module: None,
        pending_reply: None,
        calls: Vec::new(),
        time: times[0],
        end: times[1],
        probability: 1.0,
        shots,
        shot_ids: retained.as_ref().map(|_| (0..shots).collect()),
        next_expectation: 0,
        values: BTreeMap::new(),
    }];
    while let Some(mut path) = pending.pop() {
        // Distinct answers can number in the thousands. Schedule the next one
        // only as its branch is entered, keeping the other branches on shared IR.
        if let Some(PendingReply { submit, reply }) = path.pending_reply.take() {
            let module = path
                .module
                .as_deref()
                .unwrap_or_else(|| program.simulation_module());
            let bound = module.bind_classical_call(submit, &reply.values)?;
            if adaptive_waits {
                bound.schedule(program.simulation_schedule())?;
                check_evolved_prefix(&module.detail()?, &bound.detail()?, path.time)?;
                if options.program.window_ns.is_none() {
                    path.end = bound.duration_cycles()? as f64 / clock;
                }
            }
            path.module = Some(Arc::new(bound));
            path.calls.push(reply.record);
        }
        let entries: Vec<_> = path.entries.iter().map(Vec::as_slice).collect();
        let module = path
            .module
            .as_deref()
            .unwrap_or_else(|| program.simulation_module());
        let measurement = module
            .next_measurement(&entries)?
            .filter(|stop| stop.measurement.end_ns <= path.end);
        let next_call = if has_classical {
            module.next_classical_call_with_iq(&entries)?
        } else {
            None
        };
        if let Some(call) = next_call.filter(|call| {
            call.start_ns <= path.end
                && measurement
                    .as_ref()
                    .is_none_or(|stop| call.start_ns < stop.measurement.end_ns)
        }) {
            if call.start_ns < path.time {
                return Err(invalid(
                    "classical call starts before its simulation interval",
                ));
            }
            if let Some(&count) = program.random_indices().get(call.function.as_str()) {
                evolve_path(&mut path, call.start_ns)?;
                let replies = random_replies(&call, count, &path, sampled, &mut index_random)?;
                pending.extend(reply_paths(
                    &path,
                    &call,
                    replies,
                    options,
                    sampled,
                    true,
                    &mut latency_random,
                ));
                continue;
            }
            let name = call.function.as_str();
            let handler = handlers
                .get(name)
                .or_else(|| handlers.get(base_name(name)))
                .ok_or_else(|| invalid(format!("classical function {name:?} has no handler")))?;
            if !call.iq_inputs.is_empty() && !sampled {
                return Err(invalid(
                    "IQ callbacks require sampled branches and positive shots",
                ));
            }
            let points = prepare_call_points(module, &path, &call, &iq_models, clock)?;
            evolve_path(&mut path, call.start_ns)?;
            let replies = call_answers(
                &call,
                *handler,
                &points,
                &path,
                retained.as_deref_mut(),
                &mut iq_random,
                !points.is_empty() && !options.handlers_with_history.is_empty(),
            )?;
            pending.extend(reply_paths(
                &path,
                &call,
                replies,
                options,
                sampled,
                !points.is_empty(),
                &mut latency_random,
            ));
            continue;
        }
        while let Some(op) = operators.get(path.next_expectation) {
            if measurement
                .as_ref()
                .is_some_and(|stop| after_readout(op, stop))
            {
                break;
            }
            evolve_path(&mut path, op.time)?;
            path.values
                .insert(op.number, expectation(&path.state, &dims, op));
            path.next_expectation += 1;
        }
        let Some(stop) = measurement else {
            let end = path.end;
            evolve_path(&mut path, end)?;
            leaves.push(path);
            continue;
        };
        let carrier = stop.measurement.qudit;
        let m = mode(options.program.modes, carrier)?;
        evolve_path(&mut path, stop.measurement.end_ns)?;
        let earliest = seen
            .entry(Readout(stop.index, stop.iteration.clone()))
            .or_insert_with(|| stop.measurement.clone());
        if stop.measurement.end_ns < earliest.end_ns {
            *earliest = stop.measurement;
        }
        let projected = projections(&path.state, &dims, m);
        let iq_population: Option<Arc<[f64]>> = (!iq_models.is_empty()).then(|| {
            projected
                .iter()
                .map(|(probability, _)| *probability)
                .collect::<Vec<_>>()
                .into()
        });
        let outcomes = outcomes(
            &projected,
            assignments.get(&carrier).copied().unwrap_or(&[]),
        );
        let mut counts = vec![0; outcomes.len()];
        let mut shot_ids = path
            .shot_ids
            .as_ref()
            .map(|_| vec![Vec::new(); outcomes.len()]);
        if sampled {
            let weights: Vec<_> = outcomes
                .iter()
                .map(|outcome| {
                    if outcome.probability > NEGLIGIBLE {
                        outcome.probability
                    } else {
                        0.0
                    }
                })
                .collect();
            for draw in 0..path.shots {
                let outcome = sampler.draw(&weights);
                counts[outcome] += 1;
                if let Some((ids, partitions)) = path.shot_ids.as_ref().zip(shot_ids.as_mut()) {
                    partitions[outcome].push(ids[draw]);
                }
            }
        }
        for (index, outcome) in outcomes.into_iter().enumerate().rev() {
            let probability = if sampled {
                counts[index] as f64 / shots as f64
            } else {
                path.probability * outcome.probability
            };
            if probability <= NEGLIGIBLE || outcome.probability <= NEGLIGIBLE && sampled {
                continue;
            }
            let mut entries = path.entries.clone();
            let mut entry = Vec::with_capacity(stop.iteration.len() + 2);
            entry.push(stop.index);
            entry.extend(&stop.iteration);
            entry.push(outcome.reported as i64);
            entries.push(entry);
            let mut true_levels = path.true_levels.clone();
            true_levels.push(outcome.actual as i64);
            let mut iq_populations = path.iq_populations.clone();
            if let Some(population) = &iq_population {
                iq_populations.push(Arc::clone(population));
            }
            pending.push(Path {
                entries,
                true_levels,
                iq_populations,
                state: Arc::clone(&projected[outcome.actual].1),
                module: path.module.clone(),
                pending_reply: None,
                calls: path.calls.clone(),
                time: path.time,
                end: path.end,
                probability,
                shots: counts[index],
                shot_ids: shot_ids
                    .as_mut()
                    .map(|partitions| std::mem::take(&mut partitions[index]).into()),
                next_expectation: path.next_expectation,
                values: path.values.clone(),
            });
        }
    }

    let mut columns: Vec<_> = seen.into_iter().collect();
    columns.sort_by(|(key_a, a), (key_b, b)| {
        a.end_ns
            .total_cmp(&b.end_ns)
            .then_with(|| (a.readout, &a.iteration, key_a).cmp(&(b.readout, &b.iteration, key_b)))
    });
    let mut measurements = Vec::new();
    let mut kernel_columns = BTreeMap::new();
    let mut index = BTreeMap::new();
    for (key, measurement) in columns {
        let identity = Readout(measurement.readout, measurement.iteration.clone());
        let column = *kernel_columns.entry(identity).or_insert_with(|| {
            measurements.push(measurement);
            measurements.len() - 1
        });
        index.insert(key, column);
    }
    let mut density = vec![Complex64::default(); cells];
    let mut branches = Vec::new();
    let mut counts = Vec::new();
    let mut callback_iq = options
        .retain_callback_iq
        .then(|| Vec::with_capacity(shots));
    let mut fed_iq = retained
        .as_ref()
        .filter(|_| options.iq)
        .map(|_| Vec::with_capacity(shots));
    let mut iq_sources = options.iq.then(IqSources::default);
    let mut iq_paths = options.iq.then(Vec::new);
    let end = leaves.iter().map(|path| path.end).fold(times[0], f64::max);
    for path in leaves {
        add_density(&mut density, &path.state, path.probability);
        let mut levels = vec![-1; measurements.len()];
        let mut true_levels = vec![-1; measurements.len()];
        let mut path_columns = path
            .shot_ids
            .as_ref()
            .map(|_| Vec::with_capacity(path.entries.len()));
        let mut iq_windows = options.iq.then(|| vec![None; measurements.len()]);
        let signals = if options.iq && !path.entries.is_empty() {
            let entries: Vec<_> = path.entries.iter().map(Vec::as_slice).collect();
            path.module
                .as_deref()
                .unwrap_or_else(|| program.simulation_module())
                .readout_signals(&entries)?
        } else {
            Vec::new()
        };
        for (position, (entry, actual)) in
            path.entries.into_iter().zip(path.true_levels).enumerate()
        {
            let iteration = &entry[1..entry.len() - 1];
            let column = index[&Readout(entry[0], iteration.to_vec())];
            levels[column] = entry[entry.len() - 1];
            true_levels[column] = actual;
            if let Some(columns) = &mut path_columns {
                columns.push(column);
            }
            if let Some((windows, sources)) = iq_windows.as_mut().zip(iq_sources.as_mut()) {
                let signal = signals
                    .iter()
                    .find(|signal| signal.readout == entry[0] && signal.iteration == iteration)
                    .ok_or_else(|| {
                        invalid("a measured IQ source has no readout signal on its path")
                    })?;
                let model = iq_models
                    .get(&measurements[column].qudit)
                    .ok_or_else(|| invalid("a measured carrier has no IQ model"))?;
                windows[column] = Some(sources.point(
                    signal,
                    model,
                    clock,
                    actual as usize,
                    &path.iq_populations[position],
                )?);
            }
        }
        if let Some((paths, windows)) = iq_paths.as_mut().zip(iq_windows) {
            paths.push(windows);
        }
        if let Some((retained, (columns, ids))) =
            retained.as_mut().zip(path_columns.zip(path.shot_ids))
        {
            for &id in ids.iter() {
                let mut samples = std::mem::take(&mut retained[id]);
                for fed in &mut samples {
                    fed.sample.measurement = columns[fed.sample.measurement];
                }
                if let Some(rows) = &mut fed_iq {
                    rows.push(
                        samples
                            .iter()
                            .map(|fed| (fed.sample.measurement, fed.draw.clone()))
                            .collect(),
                    );
                }
                if let Some(rows) = &mut callback_iq {
                    rows.push(CallbackIqShot {
                        branch: branches.len(),
                        samples: samples.into_iter().map(|fed| fed.sample).collect(),
                    });
                }
            }
        }
        branches.push(Branch {
            levels,
            true_levels,
            probability: path.probability,
            calls: path.calls,
            values: path.values,
            state: path.state,
        });
        counts.push(path.shots);
    }
    drop(iq_sources);
    if branches.is_empty() {
        return Err(invalid("no measurement branch retained probability"));
    }
    let shot_outcomes = options.shots_count.map(|count| {
        let mut rows = Vec::with_capacity(count);
        if sampled {
            for (branch, shots) in counts.into_iter().enumerate() {
                rows.extend(std::iter::repeat_n(branch, shots));
            }
            for i in (1..rows.len()).rev() {
                let j = (sampler.unit() * (i + 1) as f64) as usize;
                rows.swap(i, j);
                if let Some(iq) = &mut callback_iq {
                    iq.swap(i, j);
                }
                if let Some(iq) = &mut fed_iq {
                    iq.swap(i, j);
                }
            }
        } else {
            let probabilities: Vec<_> = branches.iter().map(|branch| branch.probability).collect();
            rows.extend((0..count).map(|_| sampler.draw(&probabilities)));
        }
        rows
    });
    let records = shot_outcomes.as_ref().map(|outcomes| {
        outcomes
            .iter()
            .map(|&index| branches[index].levels.clone())
            .collect()
    });
    let expectation_shots = shot_outcomes
        .as_ref()
        .filter(|_| !options.expectations.is_empty())
        .map(|outcomes| {
            let mut counts = vec![0; branches.len()];
            for &index in outcomes {
                counts[index] += 1;
            }
            counts
        });
    let iq = iq_paths
        .zip(shot_outcomes.as_deref())
        .map(|(paths, outcomes)| {
            IqResult::new(result_iq_seed, measurements.len(), paths, outcomes, fed_iq)
        });
    let true_records = shot_outcomes
        .filter(|_| !assignments.is_empty())
        .map(|outcomes| {
            outcomes
                .into_iter()
                .map(|index| branches[index].true_levels.clone())
                .collect()
        });
    Ok(SimulationResult {
        density: DensityResult { dimension, density },
        dims,
        qudits: output_modes.to_vec(),
        measurements,
        branches,
        records,
        expectation_shots,
        trajectory: None,
        true_records,
        callback_iq,
        iq,
        times_ns: [times[0], end],
        acceptance: 1.0,
        dressed_layout_warning: None,
        coarse_step_warning: explicit_timestep.and_then(|step| {
            if program.is_neutral_atom_model() {
                CoarseStepWarning::neutral_atom(
                    step,
                    clock,
                    options.program.modes,
                    options.program.residual_zz,
                )
            } else {
                CoarseStepWarning::oscillator(
                    step,
                    clock,
                    &options.program,
                    program.target().qudit_frequencies_hz(),
                    rotation,
                )
            }
        }),
    })
}

pub(super) fn thermal_weights(levels: usize, excited: f64) -> Vec<f64> {
    // Use powers of the smaller ratio so highly excited registers stay finite.
    let reverse = excited > 0.5;
    let cold = excited.min(1.0 - excited);
    let ratio = cold / (1.0 - cold);
    let mut weights = vec![1.0; levels];
    for level in 1..levels {
        weights[level] = weights[level - 1] * ratio;
    }
    let norm: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= norm;
    }
    if reverse {
        weights.reverse();
    }
    weights
}

fn after_readout(op: &Operator<'_>, stop: &MeasurementStop) -> bool {
    op.time > stop.measurement.end_ns
        || (op.time == stop.measurement.end_ns && op.readouts_before > stop.index)
}

#[cfg(test)]
mod tests {

    use super::{ClassicalHandler, CpuProgramOptions, SimOptions, check_evolved_prefix, simulate};
    use crate::{
        ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions,
        Kernel, Target, compile, wire::Value,
    };

    fn callback_target() -> Target {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../docs/rust/targets/t_state_injection.json"
        ))
        .unwrap();
        let mut target: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/parity/targets/transmon_surface17.json"
        ))
        .unwrap();
        target["control_system"] = reference["control_system"].clone();
        Target::from_json(target.to_string()).unwrap()
    }

    #[test]
    fn reply_driven_wait_changes_the_next_readout_and_branch_end() {
        let target = callback_target();
        let kernel = Kernel::new("reschedule_prefix", &target, |builder| {
            let mut choose_wait = ClassicalFunction::new("choose_wait", 5.0);
            choose_wait.args = vec![ClassicalType::Bits(1)];
            choose_wait.results = vec![ClassicalType::F64];
            let q0 = builder.qudit(0)?;
            let mut d0 = builder.drive_line(&q0)?;
            let mut r0 = builder.readout_line(&q0)?;
            let kick = builder.square(40, 0.05)?;
            let probe = builder.square(20, 0.05)?;
            builder.drive(&mut d0, kick)?;
            builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
            let first = builder.readout(&mut r0, probe)?;
            let mut call = builder
                .submit_classical(&choose_wait, &[ClassicalArgument::Measurements(&[first])])?;
            let reply = builder.wait_classical(&mut call, None)?;
            let [ClassicalAnswer::Number(duration)] = reply.answers.as_slice() else {
                unreachable!("the callback returns a number")
            };
            builder.variable_wait(&mut d0, duration.clone(), 20, Some(500))?;
            builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
            builder.readout(&mut r0, probe)?;
            Ok(())
        })
        .unwrap();
        let program = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let choose_wait = |_: &[Value]| Ok(vec![Value::F64(vec![500.0])]);
        let original_end = program.duration().unwrap().as_nanoseconds();
        let original = program.simulation_module();
        let bound = original.bind_classical_call(0, &[500.0]).unwrap();
        bound.schedule(program.simulation_schedule()).unwrap();
        let before = original.detail().unwrap();
        let after = bound.detail().unwrap();
        assert!(check_evolved_prefix(&before, &after, 30.0).is_ok());
        let error = check_evolved_prefix(&before, &after, original_end).unwrap_err();
        assert!(error.to_string().contains("already started"), "{error}");
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    ..Default::default()
                },
                handlers: &[ClassicalHandler {
                    function: "choose_wait",
                    handle: &choose_wait,
                }],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(result.measurements.len(), 2);
        assert_eq!(result.times_ns[1] - original_end, 240.0);
        assert_eq!(result.times_ns[1], result.measurements[1].end_ns);
        assert!(result.branches.iter().all(|branch| branch.calls.len() == 1));
    }
}
