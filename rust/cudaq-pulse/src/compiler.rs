// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, VecDeque},
    ffi::CStr,
    fmt,
    panic::Location,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use cudaq_pulse_sys::packed_schema as packed;

use crate::controller::acquisition::AcquisitionTiming;
use crate::module::TargetControllerLimits;
use crate::simulation::SystemReadoutCrosstalk;
use crate::{
    BuildInputs, Error, ErrorCode, ErrorKind, EventTable, IrLevel, Kernel, Module, NumericType,
    PackedParameter, ParameterInfo, ScheduleOptions, SpecializationWarning, Target, Time,
    UnitWarning,
};

mod idle;
mod load;
mod schedule_usage;
mod shot;
mod static_cache;

pub use idle::{
    IdleAlign, IdleColour, IdleFill, IdleOutcome, IdleReplacement, IdleReplacementError,
    IdleWindow, IdleWindowStatus, StaggeredIdleFill, StaggeredIdleReplacement,
};
pub use load::{load, load_with_classical};
pub use schedule_usage::{FlatScheduleUsage, LaneUsage, LineUsage};
pub(crate) use shot::ShotHardware;
pub use shot::{ShotReset, ShotTiming, ShotTimingOptions};
pub use static_cache::{Static, StaticCompileError, StaticKernelCache};

/// The native scheduling policy used to place the program's operations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Schedule {
    /// Place operations as early as their dependencies allow.
    Asap,
    /// Place operations as late as their successors allow.
    #[default]
    Alap,
    /// Place operations as early as dependencies and lane availability allow.
    Rcp,
    /// Place operations as late as dependencies and lane availability allow.
    AlapRcp,
}

impl Schedule {
    /// Policy name accepted by the native scheduler.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Asap => "asap",
            Self::Alap => "alap",
            Self::Rcp => "rcp",
            Self::AlapRcp => "alap_rcp",
        }
    }
}

/// A pass in the Pulse optimization pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc = include_str!("python_links/compiler/Pass.md")]
pub enum Pass {
    /// Verify Pulse operations and their constraints.
    Verify,
    /// Evaluate constant expressions and merge equal constants.
    FoldConstants,
    /// Remove dead operations, unreachable blocks, and unused block arguments.
    RemoveUnused,
    /// Combine consecutive constant waits on the same line.
    MergeWaits,
    /// Simplify redundant syncs, blocks, branches, and loops.
    SimplifyControlFlow,
    /// Fold constant frame changes into the next drive's phase attributes.
    FoldPhases,
    /// Combine adjacent square drives with matching amplitude when they can fuse.
    FusePulses,
    /// Move loop-invariant operations out of the loop body.
    HoistLoopInvariants,
}

impl fmt::Display for Pass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Verify => "verify",
            Self::FoldConstants => "fold_constants",
            Self::RemoveUnused => "remove_unused",
            Self::MergeWaits => "merge_waits",
            Self::SimplifyControlFlow => "simplify_control_flow",
            Self::FoldPhases => "fold_phases",
            Self::FusePulses => "fuse_pulses",
            Self::HoistLoopInvariants => "hoist_loop_invariants",
        })
    }
}

impl Pass {
    /// Pass name accepted by the native optimization pipeline.
    pub const fn as_str(self) -> &'static str {
        match std::str::from_utf8(self.as_c_str().to_bytes()) {
            Ok(name) => name,
            Err(_) => unreachable!(),
        }
    }

    const fn as_c_str(self) -> &'static CStr {
        match self {
            Self::Verify => c"pulse-verify",
            Self::FoldConstants => c"pulse-fold-constants",
            Self::RemoveUnused => c"pulse-remove-unused",
            Self::MergeWaits => c"pulse-merge-waits",
            Self::SimplifyControlFlow => c"pulse-simplify-control-flow",
            Self::FoldPhases => c"pulse-fold-phases",
            Self::FusePulses => c"pulse-fuse-pulses",
            Self::HoistLoopInvariants => c"pulse-hoist-loop-invariants",
        }
    }
}

/// Optimization passes selected by the default [`CompileOptions`].
pub const DEFAULT_PASSES: &[Pass] = &[
    Pass::Verify,
    Pass::FoldConstants,
    Pass::RemoveUnused,
    Pass::FoldPhases,
    Pass::FusePulses,
];

/// Scheduling and optimization for a Rust kernel's compile target.
#[derive(Clone, Copy, Debug)]
pub struct CompileOptions<'a> {
    /// Policy the native scheduler uses to place operations.
    pub schedule: Schedule,
    /// Passes to apply, in pipeline order.
    pub passes: &'a [Pass],
    /// Select kinds to hold for the controller when the target can evaluate them.
    pub runtime_selects: &'a [&'a str],
    /// Whether to check the attached program limits after scheduling.
    pub check_program_limits: bool,
}

impl Default for CompileOptions<'_> {
    fn default() -> Self {
        Self {
            schedule: Schedule::default(),
            passes: DEFAULT_PASSES,
            runtime_selects: &["amplitude", "phase", "frequency"],
            check_program_limits: true,
        }
    }
}

/// Numeric arguments supplied in the kernel's parameter order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Argument {
    /// A floating-point parameter value.
    Float(f64),
    /// A signed integer parameter value.
    Integer(i64),
}

/// A failure during compilation or when binding arguments to a compiled kernel.
#[derive(Debug)]
#[non_exhaustive]
pub enum CompileError {
    /// An underlying Pulse error, with a source location when available.
    Native {
        /// Diagnostic returned by the underlying operation.
        error: Error,
        /// Recorded Rust source location associated with the diagnostic.
        location: Option<&'static Location<'static>>,
    },
    /// The number of numeric arguments differs from the kernel signature.
    ArgumentCount {
        /// Number of numeric arguments required by the kernel.
        expected: usize,
        /// Number of arguments supplied by the caller.
        found: usize,
    },
    /// A numeric argument has the wrong scalar type for its parameter.
    ArgumentType {
        /// Name of the parameter receiving the argument.
        name: String,
        /// Numeric type declared for that parameter.
        expected: NumericType,
    },
    /// The number of physical carriers differs from the runtime slot count.
    CarrierCount {
        /// Number of runtime qudit slots to bind.
        expected: usize,
        /// Number of physical carrier IDs supplied by the caller.
        found: usize,
    },
    /// A runtime qudit slot was bound to a carrier outside the compile target.
    InvalidCarrier {
        /// Index of the runtime qudit slot.
        slot: usize,
        /// Physical carrier ID supplied for that slot.
        carrier: i64,
    },
    /// Two runtime qudit slots were bound to the same physical carrier.
    #[doc = include_str!("python_links/CompileError/DuplicateCarrier.md")]
    DuplicateCarrier {
        /// Index of the first runtime qudit slot using this carrier.
        first: usize,
        /// Index of the second runtime qudit slot using this carrier.
        second: usize,
        /// Physical carrier ID supplied for both slots.
        carrier: i64,
    },
}

impl CompileError {
    /// Return the category of a compile or kernel argument failure.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Native { error, .. } => error.kind(),
            Self::ArgumentCount { .. }
            | Self::ArgumentType { .. }
            | Self::CarrierCount { .. }
            | Self::DuplicateCarrier { .. } => ErrorKind::InvalidType,
            Self::InvalidCarrier { .. } => ErrorKind::InvalidValue,
        }
    }

    /// Return the stable diagnostic code, when one was assigned.
    #[doc = include_str!("python_links/CompileError/error_code.md")]
    pub fn error_code(&self) -> Option<ErrorCode> {
        match self {
            Self::Native { error, .. } => error.error_code(),
            _ => None,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native {
                error,
                location: Some(location),
            } => write!(f, "{location}: {error}"),
            Self::Native {
                error,
                location: None,
            } => error.fmt(f),
            Self::ArgumentCount { expected, found } => {
                write!(f, "kernel needs {expected} arguments, received {found}")
            }
            Self::ArgumentType { name, expected } => {
                write!(f, "kernel argument {name:?} needs {}", expected.name())
            }
            Self::CarrierCount { expected, found } => {
                write!(
                    f,
                    "kernel needs {expected} runtime qudit carriers, received {found}"
                )
            }
            Self::InvalidCarrier { slot, carrier } => {
                write!(
                    f,
                    "carrier {carrier} for runtime qudit slot {slot} is not on the compile target"
                )
            }
            Self::DuplicateCarrier {
                first,
                second,
                carrier,
            } => write!(
                f,
                "kernel got carrier {carrier} for runtime qudit slots {first} and {second}; each argument needs a distinct qudit"
            ),
        }
    }
}

impl std::error::Error for CompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl From<Error> for CompileError {
    fn from(error: Error) -> Self {
        Self::Native {
            error,
            location: None,
        }
    }
}

/// Operation and parameter counts for a recorded or loaded program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc = include_str!("python_links/compiler/CompileMetrics.md")]
pub struct CompileMetrics {
    /// Operation count from the recorded kernel or the loaded program.
    pub op_count: usize,
    /// Number of numeric parameters tracked for the program.
    pub parameter_count: usize,
}

#[derive(Debug, Eq, PartialEq)]
enum ArgumentKey {
    Float(u64),
    Integer(i64),
    Carrier(i64),
}

fn matches_call(key: &[ArgumentKey], arguments: &[Argument], carriers: &[i64]) -> bool {
    let (values, slots) = key.split_at(arguments.len());
    values
        .iter()
        .zip(arguments)
        .all(|(key, argument)| match (key, argument) {
            (ArgumentKey::Float(bits), Argument::Float(value)) => *bits == value.to_bits(),
            (ArgumentKey::Integer(expected), Argument::Integer(value)) => expected == value,
            _ => false,
        })
        && slots
            .iter()
            .zip(carriers)
            .all(|(key, &carrier)| *key == ArgumentKey::Carrier(carrier))
}

#[derive(Clone, Debug)]
struct ConcreteSchedule {
    module: Arc<Module>,
    callback_source: Option<Arc<Module>>,
}

type CachedCall = (Vec<ArgumentKey>, ConcreteSchedule);
const CACHE_CAPACITY: usize = 8;

/// Statistics for cached kernel specializations or concrete schedules.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheInfo {
    /// The number of entries currently held.
    pub size: usize,
    /// Calls that reused a cached entry.
    pub hits: usize,
    /// Specializations built successfully on cache misses.
    pub misses: usize,
    /// Entries removed to make space for more recent calls.
    pub evictions: usize,
    /// The maximum number of entries held.
    pub capacity: usize,
}

#[derive(Debug, Default)]
struct SpecializationCache {
    calls: VecDeque<CachedCall>,
    placed_source: Option<(Vec<i64>, Module)>,
    // None until the native source has been checked.
    amplitude_argument: Option<Option<(usize, usize)>>,
    hits: usize,
    misses: usize,
    evictions: usize,
}

/// An owned native module with concrete arguments and scheduling applied.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/compiler/Scheduled.md")]
pub struct Scheduled {
    module: Arc<Module>,
    callback_source: Option<Arc<Module>>,
    metrics: CompileMetrics,
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    target: Arc<ScheduleTarget>,
    cpu_only_model: Option<&'static str>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    acquisition_timing: AcquisitionTiming,
    shot_hardware: Option<Arc<ShotHardware>>,
    shot_qudits: Option<Arc<[i64]>>,
    loaded: Option<Arc<load::LoadedRequest>>,
}

impl Scheduled {
    pub(crate) fn simulation_module(&self) -> &Module {
        &self.module
    }

    pub(crate) fn prepare_classical_loops(&self) -> Result<Option<Self>, Error> {
        let Some(source) = &self.callback_source else {
            return Ok(None);
        };
        let module = source.bind_values(&[])?;
        module.run_passes(&["pulse-unroll-classical-loops"])?;
        module.schedule(&self.schedule)?;
        let mut prepared = self.clone();
        prepared.module = Arc::new(module);
        prepared.callback_source = None;
        Ok(Some(prepared))
    }

    pub(crate) fn link_names(&self) -> &BTreeMap<i64, String> {
        &self.target.link_names
    }

    pub(crate) fn random_indices(&self) -> &BTreeMap<String, i64> {
        &self.target.random_indices
    }

    fn target(&self) -> &Target {
        &self.target.target
    }

    pub(crate) fn simulation_schedule(&self) -> &ScheduleOptions<'static> {
        &self.schedule
    }

    /// Write canonical controller /2 bytes for this concrete program.
    #[doc = include_str!("python_links/Scheduled/export_v2.md")]
    pub fn export_v2(&self, options: &crate::export::ExportOptions<'_>) -> Result<Vec<u8>, Error> {
        let bytes = self
            .module
            .export_with_schedule(options, self.schedule.policy)?;
        crate::export::metadata::random_indices(bytes, &self.target.random_indices)
    }

    /// Write canonical controller /1 bytes, with each loop iteration listed.
    pub fn export_v1(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        let bytes = self.module.export_flat_with_schedule(
            options,
            self.schedule.policy,
            controller,
            None,
        )?;
        crate::export::metadata::random_indices(bytes, &self.target.random_indices)
    }

    /// Write the timed events, segments, and call manifest for a controller emulator.
    #[doc = include_str!("python_links/Scheduled/export_emulator.md")]
    pub fn export_emulator(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        let bytes = self.module.export_emulator(options, controller)?;
        crate::export::metadata::random_indices(bytes, &self.target.random_indices)
    }

    /// Write /1 with the symbolic provenance of this specialization.
    pub fn export_v1_with_role(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
        role: &crate::export::ExportRole<'_>,
    ) -> Result<Vec<u8>, Error> {
        let bytes = self.module.export_flat_with_schedule(
            options,
            self.schedule.policy,
            controller,
            Some(role),
        )?;
        crate::export::metadata::random_indices(bytes, &self.target.random_indices)
    }

    #[doc = include_str!("python_links/compiler/Scheduled/mlir.md")]
    pub fn mlir(&self, level: IrLevel) -> Result<String, Error> {
        self.module.print(level)
    }

    /// Read the scheduled event table. A negative limit retains loops, and a
    /// nonnegative limit bounds loop expansion.
    pub fn events(&self, inline_limit: i64) -> Result<EventTable, Error> {
        self.module.events(inline_limit)
    }

    pub(crate) fn minimum_pulse_events(&self) -> Result<EventTable, Error> {
        crate::controller::minimum_pulse_events(&self.module)
    }

    /// Read scheduled sites with the concrete phase and frequency updates.
    pub fn backend_tree(&self) -> Result<crate::BackendTree, Error> {
        self.module.backend_tree()
    }

    /// Copy the scheduled module with coupling operations omitted.
    pub fn without_coupling_lines(&self) -> Result<Option<Module>, Error> {
        self.module.without_coupling_lines()
    }

    /// Read each acquisition at the detector input, keeping its loops compact.
    pub fn acquisition_windows(&self) -> Result<Vec<crate::AcquisitionWindow>, Error> {
        let mut windows = self.module.acquisition_windows()?;
        for window in &mut windows {
            window.end_cycles = self.acquisition_timing.shift_window_cycle(
                window.end_cycles,
                window.qudit,
                self.clock_ghz,
            )?;
        }
        Ok(windows)
    }

    /// The last acquisition's completion in program cycles, including the
    /// longest acquisition-stop tail declared by the controllers.
    ///
    /// Targets read from compile-target JSON specify a zero stop tail. Returns
    /// `None` for a program without acquisition windows.
    pub fn acquisition_end_cycles(&self) -> Result<Option<i64>, Error> {
        let mut latest = None;
        for window in self.acquisition_windows()? {
            let end = window.latest_end_cycles()?;
            latest = Some(latest.map_or(end, |previous: i64| previous.max(end)));
        }
        latest
            .map(|end| self.acquisition_timing.stop_after(end))
            .transpose()
    }

    /// Read the scheduled pulses, envelope trees and acquisition windows.
    #[doc = include_str!("python_links/compiler/Scheduled/detail.md")]
    pub fn detail(&self) -> Result<crate::Detail, Error> {
        let mut detail = self.module.detail()?;
        for acquisition in &mut detail.acquisitions {
            let probe = &detail.pulses[acquisition.probe];
            if let Some(detectors) = &self.detectors {
                acquisition.detector = probe.qudit.and_then(|qudit| detectors.get(&qudit).copied());
            }
            if let Some(start) = acquisition.window_start_cycles {
                acquisition.window_start_cycles =
                    Some(self.acquisition_timing.shift_window_cycle(
                        start,
                        probe.qudit,
                        self.clock_ghz,
                    )?);
            }
        }
        Ok(detail)
    }

    /// Serialize the scheduled module as native Pulse MLIR bytecode.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        self.module.serialize()
    }

    /// Evolve the density through one interval along the specified measurement path.
    pub fn propagate_cpu(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::CpuSimulationResult, Error> {
        let modeled = self.simulation_with_system_crosstalk(options.modes)?;
        modeled
            .as_ref()
            .unwrap_or(self)
            .module
            .propagate_cpu(options)
    }

    /// Check the target's model before opening a GPU runtime.
    pub fn check_gpu_support(&self) -> Result<(), Error> {
        self.cpu_only_model
            .map_or(Ok(()), |model| Err(Error::CpuOnlySimulationModel(model)))
    }

    pub(crate) fn is_neutral_atom_model(&self) -> bool {
        self.cpu_only_model == Some("NeutralAtomModel")
    }

    /// Evolve the density through one interval using the loaded GPU runtime.
    pub fn propagate_gpu(
        &self,
        runtime: &crate::gpu::GpuRuntime,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::DensityResult, Error> {
        self.check_gpu_support()?;
        let modeled = self.simulation_with_system_crosstalk(options.modes)?;
        modeled
            .as_ref()
            .unwrap_or(self)
            .module
            .propagate_gpu(runtime, options)
    }

    /// Read the latest scheduled end across both arms of every branch.
    pub fn duration_cycles(&self) -> Result<i64, Error> {
        self.module.duration_cycles()
    }

    /// Convert the scheduled duration exactly from the program clock.
    #[doc = include_str!("python_links/compiler/Scheduled/duration.md")]
    pub fn duration(&self) -> Result<Time, Error> {
        let cycles = self.duration_cycles()?;
        Time::from_program_cycles(cycles, self.clock_ghz).map_err(|_| Error::InvalidNativeOutput {
            operation: "read program duration",
            reason: "duration cannot be represented as a finite time",
        })
    }

    /// Read timing information for the concrete program.
    #[doc = include_str!("python_links/compiler/Scheduled/timing.md")]
    pub fn timing(&self) -> Result<crate::Timing, Error> {
        self.module.timing()
    }

    /// Report scheduled classical calls, link usage, and observed function costs.
    /// Observation paths can come from an instrumented callback or replay.
    pub fn controller_usage(
        &self,
        observations: &[crate::controller::OperationObservations<'_>],
    ) -> Result<crate::controller::ControllerUsage, Error> {
        self.controller_usage_with_costs(observations, &[])
    }

    /// Evaluate static cost summaries for scheduled functions assigned to processors.
    /// Names identify functions in the call manifest. Each summary states the costs
    /// for a function's body as supplied by the language implementing that function.
    pub fn controller_usage_with_costs(
        &self,
        observations: &[crate::controller::OperationObservations<'_>],
        costs: &[crate::controller::FunctionCost],
    ) -> Result<crate::controller::ControllerUsage, Error> {
        crate::controller::report_usage(self, self.target(), observations, costs)
    }

    /// Read drive, readout, coupling and idle exposure without expanding loops.
    #[doc = include_str!("python_links/compiler/Scheduled/exposure.md")]
    pub fn exposure(
        &self,
        coherence: &BTreeMap<i64, crate::exposure::CoherenceTimes>,
    ) -> Result<crate::exposure::Exposure, Error> {
        crate::exposure::Exposure::from_sites(&self.module.site_tree()?, self.clock_ghz, coherence)
    }

    /// Read pulse-free stretches of a fixed, flat schedule, including its edges.
    pub fn flat_idle_intervals(
        &self,
        min_cycles: i64,
        qudits: Option<&[i64]>,
    ) -> Result<Vec<crate::exposure::IdleInterval>, Error> {
        crate::exposure::flat_idle_intervals(&self.module.site_tree()?, min_cycles, qudits)
    }

    /// Set the modeled shifts caused by readout photons on a copy of this schedule.
    pub fn with_readout_crosstalk(
        &self,
        shifts: &[crate::simulation::ReadoutCrosstalk<'_>],
    ) -> Result<Self, Error> {
        let attributes = crate::simulation::readout_crosstalk_attributes(shifts)?;
        let mut copy = self.with_crosstalk_attributes(&attributes)?;
        copy.loaded = None;
        Ok(copy)
    }

    pub(crate) fn simulation_with_system_crosstalk(
        &self,
        modes: &[i64],
    ) -> Result<Option<Self>, Error> {
        let Some(model) = &self.system_readout_crosstalk else {
            return Ok(None);
        };
        model
            .simulation_attributes(&self.module, modes)?
            .map(|attributes| self.with_crosstalk_attributes(&attributes))
            .transpose()
    }

    fn with_crosstalk_attributes(&self, attributes: &str) -> Result<Self, Error> {
        let module = Module::read(&self.serialize()?, &crate::ReadOptions::default())?;
        module.set_attributes(attributes)?;
        let mut copy = self.clone();
        copy.module = Arc::new(module);
        if let Some(source) = &self.callback_source {
            let source = source.bind_values(&[])?;
            source.set_attributes(attributes)?;
            copy.callback_source = Some(Arc::new(source));
        }
        copy.system_readout_crosstalk = None;
        Ok(copy)
    }

    /// Return the longest run time in cycles, or `None` for an unbounded wait.
    #[doc = include_str!("python_links/Scheduled/latest_end_cycles.md")]
    pub fn latest_end_cycles(&self) -> Result<Option<i64>, Error> {
        self.timing()?.latest_end_cycles(self.duration_cycles()?)
    }

    /// Read the schedule segments opened by variable and blocking waits.
    #[doc = include_str!("python_links/compiler/Scheduled/segments.md")]
    pub fn segments(&self) -> Result<Vec<crate::Segment>, Error> {
        self.module.segments()
    }

    /// Check this program against a controller's hardware limits.
    pub fn check_limits(
        &self,
        limits: &crate::ControllerLimits<'_>,
    ) -> Result<crate::ControllerLimitReport, Error> {
        if !limits
            .detectors
            .iter()
            .any(|&(qudit, _)| self.acquisition_timing.has_return(qudit))
        {
            return self.module.check_controller(limits);
        }
        let delays = self.acquisition_timing.detector_delays(
            limits.detectors,
            limits.detector_delays,
            self.clock_ghz,
        )?;
        self.module.check_controller(&crate::ControllerLimits {
            detector_delays: &delays,
            ..*limits
        })
    }

    /// Return the operation and parameter counts inherited from the compiled kernel.
    pub const fn metrics(&self) -> CompileMetrics {
        self.metrics
    }
}

#[derive(Debug)]
struct ScheduleTarget {
    target: Target,
    link_names: BTreeMap<i64, String>,
    random_indices: BTreeMap<String, i64>,
}

impl ScheduleTarget {
    fn new(target: &Target, random_indices: BTreeMap<String, i64>) -> Arc<Self> {
        let link_names = target.export_control_system()["links"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|link| Some((link["id"].as_i64()?, link["name"].as_str()?.to_owned())))
            .collect();
        Arc::new(Self {
            target: target.clone(),
            link_names,
            random_indices,
        })
    }
}

#[derive(Debug)]
struct RuntimeQudits {
    count: usize,
    carrier_ids: Vec<i64>,
    drive_frequencies_hz: Vec<f64>,
    readout_frequencies_hz: Vec<f64>,
}

/// The native module before specialization and its recently lowered calls.
#[derive(Debug)]
#[doc = include_str!("python_links/compiler/CompiledKernel.md")]
pub struct CompiledKernel {
    source: Arc<Module>,
    callback_source: Option<Arc<Module>>,
    has_rolled_classical_calls: bool,
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    target: Arc<ScheduleTarget>,
    cpu_only_model: Option<&'static str>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    acquisition_timing: AcquisitionTiming,
    shot_hardware: Option<Arc<ShotHardware>>,
    shot_qudits: Option<Arc<[i64]>>,
    passes: Vec<&'static CStr>,
    bind_placed_values: bool,
    reuse_amplitude: bool,
    parameters: Vec<ParameterInfo>,
    unit_warnings: Vec<UnitWarning>,
    warnings: Option<Arc<[SpecializationWarning]>>,
    runtime_qudits: Option<RuntimeQudits>,
    metrics: CompileMetrics,
    check_program_limits: bool,
    controller_limits: Option<TargetControllerLimits>,
    cache: Mutex<SpecializationCache>,
}

fn check_schedule(
    module: &Module,
    readout_latency: i64,
    limits: Option<&TargetControllerLimits>,
) -> Result<(), Error> {
    module.check_program_limits(readout_latency)?;
    if let Some(limits) = limits {
        limits.check(module)?;
    }
    Ok(())
}

fn optimize_and_schedule(
    module: &Module,
    passes: &[&CStr],
    schedule: &ScheduleOptions<'_>,
    checks: bool,
    controller_limits: Option<&TargetControllerLimits>,
    retain_callback_source: bool,
) -> Result<Option<Arc<Module>>, Error> {
    if !passes.is_empty() {
        module.run_prepared_passes(passes)?;
    }
    // Scheduling may inline blocks and reshape loops. Keep a concrete copy
    // for the separate schedule in which each callback has its own submit.
    let callback_source = retain_callback_source
        .then(|| module.bind_values(&[]).map(Arc::new))
        .transpose()?;
    module.schedule(schedule)?;
    if checks {
        check_schedule(module, schedule.readout_latency, controller_limits)?;
    }
    Ok(callback_source)
}

fn binding_needs_pulse_rewrites(kernel: &Kernel<'_>) -> bool {
    if !kernel.broadcast_drive_lines.is_empty() {
        return true;
    }
    let mut drive_count = 0;
    let mut square = None;
    let mut square_drives = 0;
    let mut multiple_squares = false;
    for &(start, _) in &kernel.sources {
        match kernel.words[start] & packed::OPCODE_MASK {
            packed::OP_DRIVE => {
                drive_count += 1;
                // The drive's second payload word is the waveform ID.
                if square == Some(kernel.words[start + 2]) {
                    square_drives += 1;
                }
            }
            packed::OP_WF_SQUARE => {
                // The square's first payload word is its result ID.
                multiple_squares |= square.replace(kernel.words[start + 1]).is_some();
            }
            packed::OP_ALLOC_DRIVE
            | packed::OP_ALLOC_READOUT
            | packed::OP_WF_GAUSSIAN
            | packed::OP_READOUT
            | packed::OP_SYNC
            | packed::OP_WAIT
            | packed::OP_VARIABLE_WAIT
            | packed::OP_PARAM
            | packed::OP_NUM_CONST
            | packed::OP_NUM_BINARY
            | packed::OP_NUM_CAST => {}
            _ => return true,
        }
        if square_drives > 1 || (multiple_squares && drive_count > 1) {
            return true;
        }
    }
    false
}

/// Decode a recorded Rust kernel and configure the shared compiler.
#[doc = include_str!("python_links/compiler/compile.md")]
pub fn compile(
    kernel: &Kernel<'_>,
    options: &CompileOptions<'_>,
) -> Result<CompiledKernel, CompileError> {
    let parameters = kernel
        .parameters()
        .iter()
        .map(|param| PackedParameter {
            name: &param.name,
            ty: param.dtype.name(),
        })
        .collect::<Vec<_>>();
    let inputs = BuildInputs {
        parameters: &parameters,
        slot_count: kernel.slot_count,
        allow_definition_calls: kernel.has_definition_calls,
        ..BuildInputs::for_target(kernel.target, kernel.qudit_count)
    };
    let module = Module::from_recorded(kernel.packed_words(), &inputs, kernel.name.as_deref())
        .map_err(|error| {
            let location = match &error {
                Error::Native(error) => error.packed_word.and_then(|word| kernel.source_at(word)),
                _ => None,
            };
            CompileError::Native { error, location }
        })?;
    module.apply_target(
        kernel.target,
        kernel.max_duration_cycles,
        &kernel.used_links,
    )?;
    if !kernel.broadcast_drive_lines.is_empty() {
        let lines: Vec<_> = kernel
            .broadcast_drive_lines
            .iter()
            .map(|(qudits, (number, frequency))| {
                format!("{{qudits = {qudits:?}, line = {number} : i64, frequency_hz = {frequency:?} : f64}}")
            })
            .collect();
        module.set_attributes(&format!(
            "{{pulse.broadcast_lines = [{}]}}",
            lines.join(", ")
        ))?;
        module.run_passes(&["pulse-broadcast-lines"])?;
    }
    if kernel.has_definition_calls {
        module.resolve_definitions(&crate::ReadOptions {
            definitions: Some(kernel.target.calibration_definitions()),
            ..crate::ReadOptions::default()
        })?;
    }
    if kernel.has_selects {
        module.lower_selects(options.runtime_selects)?;
    }

    let schedule = ScheduleOptions {
        policy: options.schedule.as_str(),
        ..ScheduleOptions::for_target(kernel.target)
    };
    let specialize = !parameters.is_empty() || kernel.slot_count > 0;
    // Specialization already folds and erases unused operations. A straight
    // line program with no phase changes and at most one square drive
    // cannot match the remaining default Pulse rewrites after that
    // canonicalization.
    let simple_binding =
        specialize && options.passes == DEFAULT_PASSES && !binding_needs_pulse_rewrites(kernel);
    let selected_passes = if simple_binding {
        &[Pass::Verify]
    } else {
        options.passes
    };
    let passes = selected_passes
        .iter()
        .map(|pass| pass.as_c_str())
        .collect::<Vec<_>>();
    let runtime_qudits = (kernel.slot_count > 0).then(|| RuntimeQudits {
        count: kernel.slot_count as usize,
        carrier_ids: kernel.target.carrier_ids().to_vec(),
        drive_frequencies_hz: kernel.target.qudit_frequencies_hz().to_vec(),
        readout_frequencies_hz: kernel.target.readout_frequencies_hz().to_vec(),
    });
    let controller_limits = options
        .check_program_limits
        .then(|| TargetControllerLimits::for_target(kernel.target))
        .flatten();
    let callback_source = if specialize {
        None
    } else {
        optimize_and_schedule(
            &module,
            &passes,
            &schedule,
            options.check_program_limits,
            controller_limits.as_ref(),
            kernel.has_rolled_classical_calls,
        )?
    };
    let metrics = CompileMetrics {
        op_count: kernel.op_count,
        parameter_count: parameters.len(),
    };
    Ok(CompiledKernel {
        source: Arc::new(module),
        callback_source,
        has_rolled_classical_calls: kernel.has_rolled_classical_calls,
        schedule,
        clock_ghz: kernel.target.clock_ghz(),
        detectors: kernel.target.single_controller_detectors().map(Arc::new),
        target: ScheduleTarget::new(kernel.target, kernel.random_indices.clone()),
        cpu_only_model: kernel.target.cpu_only_model(),
        system_readout_crosstalk: kernel.target.system_readout_crosstalk(),
        acquisition_timing: kernel.target.acquisition_timing.clone(),
        shot_hardware: kernel.target.shot_hardware.clone(),
        shot_qudits: (!kernel.shot_qudits.is_empty())
            .then(|| Arc::from(kernel.shot_qudits.as_slice())),
        passes,
        bind_placed_values: simple_binding
            && kernel.slot_count > 0
            && !kernel.parameters().is_empty()
            && kernel
                .parameters()
                .iter()
                .all(|parameter| parameter.dtype == NumericType::F64),
        reuse_amplitude: simple_binding && kernel.slot_count == 0,
        parameters: kernel.parameters().to_vec(),
        unit_warnings: kernel.unit_warnings().to_vec(),
        warnings: kernel.warnings.clone(),
        runtime_qudits,
        metrics,
        check_program_limits: options.check_program_limits,
        controller_limits,
        cache: Mutex::default(),
    })
}

impl CompiledKernel {
    /// Unit warnings captured during Rust kernel recording.
    pub fn unit_warnings(&self) -> &[UnitWarning] {
        &self.unit_warnings
    }

    /// Explicit specialization warnings from the recorded Rust kernel.
    pub fn warnings(&self) -> &[SpecializationWarning] {
        self.warnings.as_deref().unwrap_or_default()
    }

    #[doc = include_str!("python_links/compiler/CompiledKernel/parameters.md")]
    pub fn parameters(&self) -> &[ParameterInfo] {
        &self.parameters
    }

    /// Return the operation and parameter counts captured during compilation.
    pub const fn metrics(&self) -> CompileMetrics {
        self.metrics
    }

    /// Return a snapshot of the bounded cache keyed by numeric arguments and
    /// physical carrier IDs. Calls that reuse the original concrete module
    /// directly bypass the cache.
    #[doc = include_str!("python_links/compiler/CompiledKernel/cache_info.md")]
    pub fn cache_info(&self) -> CacheInfo {
        let cache = self.specialization_cache();
        CacheInfo {
            size: cache.calls.len(),
            hits: cache.hits,
            misses: cache.misses,
            evictions: cache.evictions,
            capacity: CACHE_CAPACITY,
        }
    }

    /// Drop cached schedules and carrier placement. Counters are cumulative,
    /// and previously returned schedules retain their native modules.
    pub fn cache_clear(&self) {
        let mut cache = self.specialization_cache();
        cache.calls.clear();
        cache.placed_source = None;
    }

    /// Write a calibration definition that uses the kernel's runtime qudits.
    ///
    /// Give every integer argument a positive default duration in cycles.
    /// The returned measurements are selected by zero-based readout number.
    pub fn calibration_definition(
        &self,
        name: &str,
        returned_readouts: &[i64],
        length_defaults: &[(&str, i64)],
    ) -> Result<String, Error> {
        self.source
            .definition_from_kernel(name, returned_readouts, length_defaults, &self.schedule)
    }

    fn specialization_cache(&self) -> MutexGuard<'_, SpecializationCache> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lower_placed_values(
        &self,
        slots: &RuntimeQudits,
        carriers: &[i64],
        values: &[f64],
        cache: &mut SpecializationCache,
    ) -> Result<ConcreteSchedule, Error> {
        if cache
            .placed_source
            .as_ref()
            .is_none_or(|(previous, _)| previous.as_slice() != carriers)
        {
            let placed = self.source.place_qudits(
                carriers,
                &slots.drive_frequencies_hz,
                &slots.readout_frequencies_hz,
            )?;
            cache.placed_source = Some((carriers.to_vec(), placed));
        }
        let (_, placed) = cache.placed_source.as_ref().expect("placed binding source");
        let module = placed.bind_values(values)?;
        let callback_source = optimize_and_schedule(
            &module,
            &[Pass::FoldConstants.as_c_str(), Pass::Verify.as_c_str()],
            &self.schedule,
            self.check_program_limits,
            self.controller_limits.as_ref(),
            self.has_rolled_classical_calls,
        )?;
        Ok(ConcreteSchedule {
            module: Arc::new(module),
            callback_source,
        })
    }

    fn lower_reused_amplitude(
        &self,
        key: &[ArgumentKey],
        cache: &mut SpecializationCache,
    ) -> Option<ConcreteSchedule> {
        if !self.reuse_amplitude || cache.calls.is_empty() {
            return None;
        }
        let (index, uses) = (*cache
            .amplitude_argument
            .get_or_insert_with(|| self.source.amplitude_argument().ok().flatten()))?;
        let ArgumentKey::Float(replacement) = *key.get(index)? else {
            return None;
        };
        let (previous_key, concrete) = cache.calls.iter().find(|(previous, _)| {
            key[..index] == previous[..index] && key[index + 1..] == previous[index + 1..]
        })?;
        let ArgumentKey::Float(previous) = previous_key[index] else {
            return None;
        };
        let module = concrete
            .module
            .rebind_amplitude(f64::from_bits(previous), f64::from_bits(replacement), uses)
            .ok()
            .flatten()?;
        if self.check_program_limits {
            check_schedule(
                &module,
                self.schedule.readout_latency,
                self.controller_limits.as_ref(),
            )
            .ok()?;
        }
        Some(ConcreteSchedule {
            module: Arc::new(module),
            callback_source: None,
        })
    }

    /// Print the generic Pulse IR before binding numeric arguments.
    #[doc = include_str!("python_links/compiler/CompiledKernel/mlir.md")]
    pub fn mlir(&self) -> Result<String, Error> {
        self.source.print(IrLevel::Pulse)
    }

    /// Bind and schedule a call without runtime qudits.
    #[doc = include_str!("python_links/compiler/CompiledKernel/lower.md")]
    pub fn lower(&self, arguments: &[Argument]) -> Result<Scheduled, CompileError> {
        self.lower_placed(arguments, &[])
    }

    /// Bind runtime qudits to physical carrier IDs in slot order, bind numeric
    /// arguments and schedule the call. Each slot must use a distinct carrier.
    /// Repeated calls reuse the native module.
    pub fn lower_placed(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<Scheduled, CompileError> {
        if arguments.len() != self.parameters.len() {
            return Err(CompileError::ArgumentCount {
                expected: self.parameters.len(),
                found: arguments.len(),
            });
        }
        let expected = self.runtime_qudits.as_ref().map_or(0, |slots| slots.count);
        if carriers.len() != expected {
            return Err(CompileError::CarrierCount {
                expected,
                found: carriers.len(),
            });
        }
        if let Some(slots) = &self.runtime_qudits {
            for (slot, carrier) in carriers.iter().copied().enumerate() {
                if slots.carrier_ids.binary_search(&carrier).is_err() {
                    return Err(CompileError::InvalidCarrier { slot, carrier });
                }
            }
        }
        if arguments.is_empty() && carriers.is_empty() {
            return Ok(Scheduled {
                module: Arc::clone(&self.source),
                callback_source: self.callback_source.clone(),
                metrics: self.metrics,
                schedule: self.schedule,
                clock_ghz: self.clock_ghz,
                detectors: self.detectors.clone(),
                target: Arc::clone(&self.target),
                cpu_only_model: self.cpu_only_model,
                system_readout_crosstalk: self.system_readout_crosstalk.clone(),
                acquisition_timing: self.acquisition_timing.clone(),
                shot_hardware: self.shot_hardware.clone(),
                shot_qudits: self.shot_qudits.clone(),
                loaded: None,
            });
        }

        let mut cache = self.specialization_cache();
        // Cached argument values have already been validated for this kernel.
        let cached_index = cache
            .calls
            .iter()
            .position(|(key, _)| matches_call(key, arguments, carriers));
        let concrete = if let Some(index) = cached_index {
            cache.hits = cache.hits.saturating_add(1);
            if index == 0 {
                cache.calls[0].1.clone()
            } else {
                let entry = cache.calls.remove(index).expect("cached index in range");
                let concrete = entry.1.clone();
                cache.calls.push_front(entry);
                concrete
            }
        } else {
            for (second, &carrier) in carriers.iter().enumerate().skip(1) {
                if let Some(first) = carriers[..second]
                    .iter()
                    .position(|&prior| prior == carrier)
                {
                    return Err(CompileError::DuplicateCarrier {
                        first,
                        second,
                        carrier,
                    });
                }
            }
            let mut key = Vec::with_capacity(arguments.len() + carriers.len());
            let mut floats = Vec::new();
            let mut integers = Vec::new();
            for (argument, param) in arguments.iter().zip(&self.parameters) {
                match (*argument, param.dtype) {
                    (Argument::Float(value), NumericType::F64) if !value.is_nan() => {
                        floats.push(value);
                        key.push(ArgumentKey::Float(value.to_bits()));
                    }
                    (Argument::Integer(value), NumericType::I64) => {
                        integers.push(value);
                        key.push(ArgumentKey::Integer(value));
                    }
                    _ => {
                        return Err(CompileError::ArgumentType {
                            name: param.name.to_string(),
                            expected: param.dtype,
                        });
                    }
                }
            }
            key.extend(carriers.iter().copied().map(ArgumentKey::Carrier));
            let specialized = if let Some(bound) = self.lower_reused_amplitude(&key, &mut cache) {
                bound
            } else if self.bind_placed_values
                && floats.iter().all(|value| value.is_finite())
                && let Some(slots) = &self.runtime_qudits
                && let Ok(bound) = self.lower_placed_values(slots, carriers, &floats, &mut cache)
            {
                bound
            } else {
                // The generic specialization preserves diagnostics if folding or
                // scheduling a bound copy fails.
                let module = match &self.runtime_qudits {
                    Some(slots) => self.source.specialize_placed(
                        &floats,
                        &integers,
                        carriers,
                        &slots.drive_frequencies_hz,
                        &slots.readout_frequencies_hz,
                    )?,
                    None => self.source.specialize(&floats, &integers)?,
                };
                let callback_source = optimize_and_schedule(
                    &module,
                    &self.passes,
                    &self.schedule,
                    self.check_program_limits,
                    self.controller_limits.as_ref(),
                    self.has_rolled_classical_calls,
                )?;
                ConcreteSchedule {
                    module: Arc::new(module),
                    callback_source,
                }
            };
            cache.misses = cache.misses.saturating_add(1);
            if cache.calls.len() == CACHE_CAPACITY {
                cache.calls.pop_back();
                cache.evictions = cache.evictions.saturating_add(1);
            }
            cache.calls.push_front((key, specialized.clone()));
            specialized
        };
        Ok(Scheduled {
            module: concrete.module,
            callback_source: concrete.callback_source,
            metrics: self.metrics,
            schedule: self.schedule,
            clock_ghz: self.clock_ghz,
            detectors: self.detectors.clone(),
            target: Arc::clone(&self.target),
            cpu_only_model: self.cpu_only_model,
            system_readout_crosstalk: self.system_readout_crosstalk.clone(),
            acquisition_timing: self.acquisition_timing.clone(),
            shot_hardware: self.shot_hardware.clone(),
            shot_qudits: if carriers.is_empty()
                || !self
                    .shot_hardware
                    .as_ref()
                    .is_some_and(|hardware| hardware.has_relaxation())
            {
                self.shot_qudits.clone()
            } else {
                let fixed = self.shot_qudits.as_deref().unwrap_or_default();
                Some([fixed, carriers].concat().into())
            },
            loaded: None,
        })
    }
}
