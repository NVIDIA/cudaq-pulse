// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    ffi::CStr,
    fmt,
    panic::Location,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    time::{Duration, Instant},
};

use cudaq_pulse_sys::packed_schema as packed;

use crate::builder::ProgramQudits;
use crate::controller::{ControllerUsage, FunctionCost};
use crate::formatting::PythonString;
use crate::module::TargetControllerLimits;
use crate::simulation::SystemReadoutCrosstalk;
use crate::{
    BuildInputs, Context, Error, ErrorCode, ErrorKind, EventTable, IrLevel, Kernel, Module,
    NumericType, PackedParameter, ParameterInfo, ScheduleOptions, SpecializationWarning, Target,
    Time, TimingProblem, UnitWarning, builder::KernelSignature,
};

mod backend_limits;
mod backend_readiness;
mod clocks;
mod idle;
mod load;
mod retime;
mod schedule_events;
mod schedule_summary;
pub(crate) use schedule_summary::limits::error_entries as controller_limit_entries;
mod schedule_usage;
mod scheduled_lines;
mod shot;
mod split;
mod static_cache;
mod timings;

pub use clocks::{ClockPlan, ClockPlanError, ControllerClock};
pub use idle::{
    IdleAlign, IdleBoundary, IdleColour, IdleFill, IdleOutcome, IdleReplacement,
    IdleReplacementDisplay, IdleReplacementError, IdleWindow, IdleWindowStatus, IdleWindows,
    StaggeredIdleFill, StaggeredIdleReplacement, compile_for_idle,
};
pub use load::{GenericSchedule, load, load_with_classical};
pub use schedule_events::ScheduleEvents;
pub use schedule_summary::{
    DetectorUsage, LaneSummary, ScheduleLimitValue, ScheduleLimitViolation, ScheduleLoopUsage,
    ScheduleProgramUsage, ScheduleSummary, compile_summary,
};
pub(crate) use schedule_summary::{
    RolledSliding, SlidingLaneLimits, rolled_shared_tone_violation, sliding_shared_tone_violation,
};
pub(crate) use schedule_usage::waveform_samples;
pub use schedule_usage::{
    ConfiguredControllerLimitReport, FlatScheduleUsage, LaneUsage, LineUsage,
};
pub use scheduled_lines::{ScheduledLine, ScheduledLineComponent};
pub(crate) use shot::ShotHardware;
pub use shot::{ShotReset, ShotTiming, ShotTimingOptions};
pub(crate) use split::{
    check_line_instructions, check_total_instructions, has_limits as has_instruction_limits,
};
pub use static_cache::{Static, StaticCompileError, StaticKernelCache};
pub use timings::{CompileReport, CompileTimings};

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
#[doc = include_str!("python_links/compiler/DEFAULT_PASSES.md")]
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
    /// Schedule all nested blocks with their caller. Blocks with a declared
    /// duration limit must keep their own policy.
    pub flatten_schedules: bool,
    /// Passes to apply, in pipeline order.
    pub passes: &'a [Pass],
    /// Select kinds to hold for the controller when the target can evaluate them.
    pub runtime_selects: &'a [&'a str],
    /// Whether to check the attached program limits after scheduling.
    pub check_program_limits: bool,
    /// Let a backend adjust readout-result timing during
    /// [`CompiledKernel::lower_placed_with_backend`].
    pub backend_result_ready: bool,
}

impl Default for CompileOptions<'_> {
    fn default() -> Self {
        Self {
            schedule: Schedule::default(),
            flatten_schedules: false,
            passes: DEFAULT_PASSES,
            runtime_selects: &["amplitude", "phase", "frequency"],
            check_program_limits: true,
            backend_result_ready: false,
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
    /// An authored operation cannot be compiled in its current context.
    UnsupportedConstruct {
        /// Explanation of the unsupported operation.
        message: String,
        /// The operation's location in the recorded Rust kernel.
        location: &'static Location<'static>,
    },
    /// A nested block cannot retain its own duration limit when flattened.
    ScheduleBlockBudget {
        /// Name of the block whose limit would be lost.
        callee: String,
        /// Location of the block in the recorded kernel.
        location: Option<&'static Location<'static>>,
    },
    /// Classical traffic or supplied static costs exceed controller limits.
    ControllerUsageLimit {
        /// Usage assessed for the rejected schedule, including numeric limit records.
        usage: Box<ControllerUsage>,
        /// Ordered diagnostic messages from the report.
        violations: Vec<String>,
    },
    /// A controller limit failure with caller-supplied grouped entries.
    ControllerLimitWithEntries {
        /// Diagnostics for the controller limits that were exceeded.
        violations: Vec<String>,
        /// Whether the limit applies to the whole control system.
        system: bool,
        /// Entries to return in the supplied order.
        entries: Vec<ScheduleLimitViolation>,
    },
    /// One or more processor functions have no supplied static cost summary.
    MissingClassicalCosts {
        /// Manifest names for which a summary is required.
        functions: Vec<String>,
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
    fn from_schedule(
        error: Error,
        source_at: impl FnOnce(u64) -> Option<&'static Location<'static>>,
    ) -> Self {
        let location = match &error {
            Error::Compilation {
                error,
                code: ErrorCode::Timing,
            } => error.packed_word.and_then(source_at),
            _ => None,
        };
        Self::Native { error, location }
    }

    /// Location of the recorded Rust operation that triggered the diagnostic.
    #[doc = include_str!("python_links/CompileError/location.md")]
    pub const fn location(&self) -> Option<&'static Location<'static>> {
        match self {
            Self::Native { location, .. } | Self::ScheduleBlockBudget { location, .. } => *location,
            Self::UnsupportedConstruct { location, .. } => Some(*location),
            _ => None,
        }
    }

    /// Caller-supplied diagnostic metadata, when available.
    pub fn diagnostic(&self) -> Option<&crate::FrontendDiagnostic> {
        match self {
            Self::Native { error, .. } => error.diagnostic(),
            _ => None,
        }
    }

    /// The first attached problem with source coordinates.
    pub fn located_problem(&self) -> Option<&crate::DiagnosticProblem> {
        self.diagnostic()
            .and_then(crate::FrontendDiagnostic::located_problem)
    }

    /// Structured problems reported by the compiler, when it supplied them.
    #[doc = include_str!("python_links/CompileError/problems.md")]
    pub fn problems(&self) -> impl Iterator<Item = crate::system::Problem> + '_ {
        match self {
            Self::Native { error, .. } => Some(error),
            _ => None,
        }
        .into_iter()
        .flat_map(Error::problems)
    }

    /// Structured problems for declared kernel duration failures.
    pub fn timing_problems(&self) -> impl Iterator<Item = TimingProblem<'_>> {
        match self {
            Self::Native { error, .. } => Some(error),
            _ => None,
        }
        .into_iter()
        .flat_map(Error::timing_problems)
    }

    /// Structured usage for a schedule rejected by the classical processor checks.
    pub fn controller_usage(&self) -> Option<&ControllerUsage> {
        match self {
            Self::ControllerUsageLimit { usage, .. } => Some(usage),
            _ => None,
        }
    }

    /// Controller limit violations grouped by location, limit, and schedule line.
    ///
    /// A rolled pulse-length check reports the full counts from its compact
    /// summary. Diagnostics without a recognized limit contribute count-only
    /// entries. [`Self::ControllerLimitWithEntries`] returns the supplied entries.
    /// Other compilation failures return an empty list.
    #[doc = include_str!("python_links/CompileError/controller_limits_exceeded.md")]
    pub fn controller_limits_exceeded(&self) -> Result<Vec<ScheduleLimitViolation>, Error> {
        match self {
            Self::Native { error, .. } => Ok(error.controller_limits_exceeded()),
            Self::ControllerUsageLimit { usage, violations } => {
                schedule_summary::limits::usage_entries(usage, violations)
            }
            Self::ControllerLimitWithEntries { entries, .. } => Ok(entries.clone()),
            _ => Ok(Vec::new()),
        }
    }

    /// Return the category of a compile or kernel argument failure.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Native { error, .. } => error.kind(),
            Self::UnsupportedConstruct { .. } | Self::ScheduleBlockBudget { .. } => {
                ErrorKind::Compilation
            }
            Self::ControllerUsageLimit { .. } | Self::ControllerLimitWithEntries { .. } => {
                ErrorKind::ControllerLimit
            }
            Self::ArgumentCount { .. }
            | Self::ArgumentType { .. }
            | Self::CarrierCount { .. }
            | Self::DuplicateCarrier { .. } => ErrorKind::InvalidType,
            Self::InvalidCarrier { .. } | Self::MissingClassicalCosts { .. } => {
                ErrorKind::InvalidValue
            }
        }
    }

    /// Return the stable diagnostic code, when one was assigned.
    #[doc = include_str!("python_links/CompileError/error_code.md")]
    pub fn error_code(&self) -> Option<ErrorCode> {
        match self {
            Self::Native { error, .. } => error.error_code(),
            Self::UnsupportedConstruct { .. } => Some(ErrorCode::UnsupportedConstruct),
            Self::ScheduleBlockBudget { .. } => Some(ErrorCode::ScheduleBlock),
            Self::ControllerUsageLimit { .. } | Self::ControllerLimitWithEntries { .. } => {
                Some(ErrorCode::ControllerLimit)
            }
            _ => None,
        }
    }

    /// A suggested correction for a rejected scheduling option.
    /// Declared timing failures list corrections with their [`Self::timing_problems`].
    pub fn fix(&self) -> Option<&'static str> {
        match self {
            Self::ScheduleBlockBudget { .. } => Some("compile without flatten_schedules"),
            error if error.error_code() == Some(ErrorCode::ScheduleBlock) => Some(
                "remove schedule= from the called kernels, or compile with flatten_schedules=True",
            ),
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
            } if error.located_problem().is_none() => write!(f, "{location}: {error}"),
            Self::Native { error, .. } => error.fmt(f),
            Self::UnsupportedConstruct { message, .. } => f.write_str(message),
            Self::ScheduleBlockBudget { callee, .. } => write!(
                f,
                "flatten_schedules=True schedules {callee}() with its caller, so its \
                 max_duration_cycles cannot hold; compile without flatten_schedules"
            ),
            Self::ControllerUsageLimit { usage, violations } => {
                crate::controller::write_limit_error(f, true, violations, violations.len() as u64)?;
                f.write_str("\n")?;
                usage.write_usage(f, false)
            }
            Self::ControllerLimitWithEntries {
                violations, system, ..
            } => crate::controller::write_limit_error(
                f,
                *system,
                violations,
                violations.len() as u64,
            ),
            Self::MissingClassicalCosts { functions } => write!(
                f,
                "missing static classical costs for processor functions: {}",
                functions.join(", ")
            ),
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
    #[doc = include_str!("python_links/compiler/CompileMetrics/op_count.md")]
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

// Callback loops and retained idle replacement use the same pre-placement
// module. The cached and returned schedules only need one optional pointer.
#[derive(Debug)]
struct PreparedScheduleSource {
    module: Module,
    callback_loops: bool,
    idle_placement: Option<Weak<Module>>,
}

impl PreparedScheduleSource {
    fn for_placement(
        module: Module,
        placed: &Arc<Module>,
        callback_loops: bool,
        keep_idle_source: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            module,
            callback_loops,
            idle_placement: keep_idle_source.then(|| Arc::downgrade(placed)),
        })
    }

    fn for_callbacks(module: Module) -> Arc<Self> {
        Arc::new(Self {
            module,
            callback_loops: true,
            idle_placement: None,
        })
    }
}

#[derive(Debug)]
struct ConcreteSchedule {
    module: Arc<Module>,
    prepared_source: Option<Arc<PreparedScheduleSource>>,
    carriers: Option<Arc<[i64]>>,
    shot_qudits: Option<Arc<[i64]>>,
}

#[derive(Debug)]
struct BindingKey(Vec<ArgumentKey>);

type CachedCall = (Arc<BindingKey>, ConcreteSchedule);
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
    // Least recently used first so a hit on the newest call reads the tail.
    calls: Vec<CachedCall>,
    placed_source: Option<(Arc<[i64]>, Module)>,
    // None until the native source has been checked.
    amplitude_argument: Option<Option<(usize, usize)>>,
    hits: usize,
    misses: usize,
    evictions: usize,
}

/// Durations and waveform widths checked when binding floating-point kernel arguments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaitRequirements {
    /// One or more waits or pulses use a float argument to compute their duration.
    pub durations: bool,
    /// One or more waveform sigmas depend on a float argument.
    pub sigmas: bool,
}

/// An owned native module with concrete arguments and scheduling applied.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/compiler/Scheduled.md")]
pub struct Scheduled {
    module: Arc<Module>,
    prepared_source: Option<Arc<PreparedScheduleSource>>,
    carriers: Option<Arc<[i64]>>,
    metrics: CompileMetrics,
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    target: Arc<ScheduleTarget>,
    cpu_only_model: Option<&'static str>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    shot_qudits: Option<Arc<[i64]>>,
    loaded: Option<Arc<load::LoadedRequest>>,
    binding_arguments: Option<Arc<BindingKey>>,
}

impl fmt::Display for Scheduled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_display(f, &[])
    }
}

impl Scheduled {
    fn write_display(&self, f: &mut fmt::Formatter<'_>, parameters: &[&str]) -> fmt::Result {
        write!(
            f,
            "<ScheduledKernel {} ops on {}",
            self.metrics.op_count,
            self.quantum_system_name()
        )?;
        if let Some((first, rest)) = parameters.split_first() {
            write!(f, ", parameters=[{}", PythonString(first))?;
            for name in rest {
                write!(f, ", {}", PythonString(name))?;
            }
            f.write_str("]")?;
        }
        f.write_str(">")
    }

    /// Physical carrier IDs in runtime qudit slot order.
    ///
    /// A program without runtime kernel qudits has an empty slice.
    #[doc = include_str!("python_links/Scheduled/carriers.md")]
    pub fn carriers(&self) -> &[i64] {
        self.carriers.as_deref().unwrap_or_default()
    }

    /// The physical qudits controlled by this program, in increasing order.
    ///
    /// Compiled kernels use the carriers they acquire a drive or readout line
    /// on, or every allocation if they acquire no such lines. Loaded programs
    /// report the carriers given to the loader.
    pub fn qudits(&self) -> Vec<i64> {
        let carriers = self.carriers();
        let mut qudits = match &self.target.program_qudits {
            ProgramQudits::Lines(lines) => lines
                .iter()
                .map(|&qudit| {
                    if qudit < 0 {
                        carriers[(-1 - qudit) as usize]
                    } else {
                        qudit
                    }
                })
                .collect(),
            ProgramQudits::Allocated(allocated) => [allocated.as_ref(), carriers].concat(),
        };
        qudits.sort_unstable();
        qudits.dedup();
        qudits
    }

    pub(crate) fn simulation_module(&self) -> &Module {
        &self.module
    }

    pub(crate) fn pair_controls(&self) -> Option<&crate::simulation::PreparedPairControls> {
        self.target.pair_controls.as_deref()
    }

    pub(crate) fn with_pair_controls(
        &self,
        controls: Vec<crate::system::PairControlCallback>,
    ) -> Self {
        let mut program = self.clone();
        Arc::make_mut(&mut program.target).pair_controls = Some(Arc::new(
            crate::simulation::PreparedPairControls::new(controls),
        ));
        program
    }

    pub(crate) fn simulation_carriers(&self) -> Result<Vec<i64>, Error> {
        let mut carriers = self.module.events(-1)?.qudits_by_line;
        carriers.retain(|carrier| *carrier >= 0);
        if !self.target().export_coupling_lines().is_empty() {
            carriers.extend(
                self.module
                    .allocated_lines()?
                    .into_iter()
                    .filter(|line| line.role == crate::export::LineRole::Coupling)
                    .flat_map(|line| line.qudits)
                    .filter(|carrier| *carrier >= 0),
            );
        }
        if carriers.is_empty() {
            carriers.extend_from_slice(self.shot_qudits.as_deref().unwrap_or_default());
        }
        carriers.sort_unstable();
        carriers.dedup();
        Ok(carriers)
    }

    fn callback_source(&self) -> Option<&Module> {
        self.prepared_source
            .as_deref()
            .filter(|source| source.callback_loops)
            .map(|source| &source.module)
    }

    pub(crate) fn prepare_classical_loops(&self) -> Result<Option<Self>, Error> {
        let Some(source) = self.callback_source() else {
            return Ok(None);
        };
        let module = source.bind_values(&[])?;
        module.run_passes(&["pulse-unroll-classical-loops"])?;
        module.schedule(&self.schedule)?;
        let mut prepared = self.clone();
        prepared.module = Arc::new(module);
        prepared.prepared_source = None;
        Ok(Some(prepared))
    }

    pub(crate) fn link_names(&self) -> &BTreeMap<i64, String> {
        &self.target.link_names
    }

    pub(crate) fn random_indices(&self) -> &BTreeMap<String, i64> {
        &self.target.random_indices
    }

    pub(crate) fn target(&self) -> &Target {
        &self.target.target
    }

    /// Whether float arguments supplied an operation's duration when lowering
    /// this call. Cached calls retain the provenance of their schedule.
    #[doc = include_str!("python_links/compiler/Scheduled/rescheduled.md")]
    pub fn rescheduled(&self) -> bool {
        self.target.properties.uses_float_duration
    }

    /// Whether the generic source can be scheduled before binding the call.
    pub fn scheduled(&self) -> Result<bool, Error> {
        self.generic().scheduled()
    }

    /// The timing checks that depend on float arguments in the recorded kernel.
    /// A concrete call keeps the checks of its generic source.
    pub fn waits(&self) -> Option<WaitRequirements> {
        let properties = self.target.properties;
        (properties.uses_float_duration || properties.uses_float_sigma).then_some(
            WaitRequirements {
                durations: properties.uses_float_duration,
                sigmas: properties.uses_float_sigma,
            },
        )
    }

    pub(crate) fn with_simulation_target(&self, target: &Target) -> Result<Self, Error> {
        let mut program = self.with_simulation_attributes(
            "{pulse.quantum_system = #pulse.quantum_system<>, \
              pulse.thermal_populations = array<f64>, pulse.collapse_operators = array<f64>, \
              pulse.operator_terms = array<f64>, qop.coupling_control_tables = array<f64>, \
              pulse.coupling_pairs = array<i64>, \
              pulse.coupling_strength_hz = array<f64>, pulse.crosstalk_pairs = array<i64>, \
              pulse.crosstalk_chi_hz = array<f64>, pulse.readout_resonators = array<f64>}",
        )?;
        program.cpu_only_model = target.cpu_only_model();
        program.system_readout_crosstalk = target.system_readout_crosstalk();
        Ok(program)
    }

    /// The output fine delay in nanoseconds by line role and physical carrier.
    ///
    /// A declared delay that resolves to whole cycles has a zero entry. Returns
    /// `None` when the target declares or applies no line delays.
    #[doc = include_str!("python_links/compiler/Scheduled/fine_delays.md")]
    pub fn fine_delays(&self) -> Option<BTreeMap<(crate::LineRole, i64), f64>> {
        let target = self.target();
        let mut delays: BTreeMap<_, _> = target.native_control().line_fine_delays().collect();
        for line in target.declared_delay_lines() {
            delays.entry(line).or_insert(0.0);
        }
        (!delays.is_empty()).then_some(delays)
    }

    pub(crate) fn simulation_schedule(&self) -> &ScheduleOptions<'static> {
        &self.schedule
    }

    /// Write canonical controller /2 bytes for this concrete program.
    #[doc = include_str!("python_links/Scheduled/export_v2.md")]
    pub fn export_v2(&self, options: &crate::export::ExportOptions<'_>) -> Result<Vec<u8>, Error> {
        let bytes = self
            .module
            .export_with_schedule(options, self.schedule.policy, None)?;
        crate::export::metadata::random_indices(bytes, &self.target.random_indices)
    }

    /// Write controller /2 with the symbolic provenance of this specialization.
    pub fn export_v2_with_role(
        &self,
        options: &crate::export::ExportOptions<'_>,
        role: &crate::export::ExportRole<'_>,
    ) -> Result<Vec<u8>, Error> {
        let bytes = self
            .module
            .export_with_schedule(options, self.schedule.policy, Some(role))?;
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

    /// Read the wire manifest of every classical function the program calls.
    ///
    /// The manifest contains dispatch keys, payload schemas, deadlines, and link capacity.
    #[doc = include_str!("python_links/compiler/Scheduled/classical_manifest.md")]
    pub fn classical_manifest(&self) -> Result<serde_json::Value, Error> {
        let metadata = self.module.classical_metadata()?;
        crate::export::metadata::classical_manifest(
            &metadata,
            self.target(),
            &self.target.random_indices,
        )
    }

    /// Read the scheduled instances of classical calls in program order.
    ///
    /// Each occurrence includes its request dispatch key, iteration and timing.
    #[doc = include_str!("python_links/Scheduled/classical_report.md")]
    pub fn classical_report(&self) -> Result<Vec<crate::export::ClassicalReportEntry>, Error> {
        let mut report = self
            .module
            .classical_report(self.target().readout_depletion_ns())?;
        for row in &mut report {
            if row.call.link_name.is_none() {
                row.call.link_name = self.link_names().get(&row.call.link).cloned();
            }
        }
        Ok(report)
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

    pub(crate) fn pulse_length_events(&self) -> Result<EventTable, Error> {
        crate::controller::pulse_length_events(&self.module)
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
        let timing = &self.target().acquisition_timing;
        for window in &mut windows {
            window.end_cycles =
                timing.shift_window_cycle(window.end_cycles, window.qudit, self.clock_ghz)?;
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
            .map(|end| self.target().acquisition_timing.stop_after(end))
            .transpose()
    }

    /// Read the scheduled pulses, waits, tone changes, and acquisition windows.
    #[doc = include_str!("python_links/compiler/Scheduled/detail.md")]
    pub fn detail(&self) -> Result<crate::Detail, Error> {
        // The flat writer and the detailed walk use the same target tables.
        // The typed walk also covers probe windows and multi-controller programs.
        let detail = self.detail_with_line_metadata()?;
        self.detail_with_acquisition_timing(detail, self.detectors.as_deref())
    }

    /// Read one controller's detail in its own clock cycles. Event and line
    /// numbers still identify their positions in the whole program.
    pub fn detail_for_controller(&self, controller: usize) -> Result<crate::Detail, Error> {
        let projection = self.module.controller_detail_part(controller)?;
        let detail = self
            .detail_with_line_metadata()?
            .select_controller(projection.bytes()?)?;
        let detectors = self.target().controller_detectors(controller);
        self.detail_with_acquisition_timing(detail, detectors.as_ref())
    }

    fn detail_with_line_metadata(&self) -> Result<crate::Detail, Error> {
        let options = crate::export::ExportOptions::new(self.quantum_system_name(), self.target());
        self.module
            .detail()?
            .with_line_metadata(&options, self.fine_delays())
            .with_broadcast_lines(self.module.allocated_lines()?)
    }

    fn detail_with_acquisition_timing(
        &self,
        mut detail: crate::Detail,
        detectors: Option<&BTreeMap<i64, i64>>,
    ) -> Result<crate::Detail, Error> {
        let timing = &self.target().acquisition_timing;
        for acquisition in &mut detail.acquisitions {
            let probe = &detail.pulses[acquisition.probe];
            if let Some(detectors) = detectors {
                acquisition.detector = probe.qudit.and_then(|qudit| detectors.get(&qudit).copied());
            }
            if let Some(start) = acquisition.window_start_cycles {
                acquisition.window_start_cycles =
                    Some(timing.shift_window_cycle(start, probe.qudit, detail.clock_ghz)?);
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

    pub(crate) fn with_gpu_integrator(&self, integrator: &str) -> Result<Self, Error> {
        let attributes = format!("{{qop.integrator = \"{integrator}\"}}");
        let mut copy = self.with_simulation_attributes(&attributes)?;
        copy.system_readout_crosstalk = self.system_readout_crosstalk.clone();
        Ok(copy)
    }

    pub(crate) fn with_cpu_accuracy(
        &self,
        tolerance_per_ns: f64,
        maximum_step_ns: f64,
        cycle_ns: f64,
    ) -> Result<Self, Error> {
        self.with_simulation_attributes(&format!(
            "{{qop.cpu_tolerance_per_ns = {tolerance_per_ns:.17e} : f64, \
              qop.cpu_maximum_step_ns = {maximum_step_ns:.17e} : f64, \
              qop.cpu_cycle_ns = {cycle_ns:.17e} : f64}}"
        ))
    }

    pub(crate) fn with_cpu_adaptive_grid(&self, cycle_ns: f64) -> Result<Self, Error> {
        self.with_simulation_attributes(&format!(
            "{{qop.cpu_adaptive_cycle_ns = {cycle_ns:.17e} : f64}}"
        ))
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
        crate::units::time_from_program_cycles(cycles, self.clock_ghz).map_err(|_| {
            Error::InvalidNativeOutput {
                operation: "read program duration",
                reason: "duration cannot be represented as a finite time",
            }
        })
    }

    /// Read timing information for the concrete program.
    #[doc = include_str!("python_links/compiler/Scheduled/timing.md")]
    pub fn timing(&self) -> Result<crate::Timing, Error> {
        self.module.timing()
    }

    pub(crate) fn timing_break_source(&self, site: i64) -> Option<(&'static str, u32)> {
        let index = usize::try_from(site).ok()?;
        self.target.timing_break_sources.get(index).copied()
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
    #[doc = include_str!("python_links/compiler/Scheduled/controller_usage_with_costs.md")]
    pub fn controller_usage_with_costs(
        &self,
        observations: &[crate::controller::OperationObservations<'_>],
        costs: &[crate::controller::FunctionCost],
    ) -> Result<crate::controller::ControllerUsage, Error> {
        crate::controller::report_usage(self, self.target(), observations, costs)
    }

    /// Check the schedule's classical traffic and the supplied static function costs.
    /// Every processor function needs a summary. Known violations are returned
    /// with the ordered controller report, including when some summaries are missing.
    pub fn check_controller_costs(&self, costs: &[FunctionCost]) -> Result<(), CompileError> {
        let usage = self.controller_usage_with_costs(&[], costs)?;
        let violations = usage.violations()?;
        if !violations.is_empty() {
            return Err(CompileError::ControllerUsageLimit {
                usage: Box::new(usage),
                violations,
            });
        }
        let mut missing: Vec<_> = usage
            .processors
            .iter()
            .flat_map(|processor| &processor.functions)
            .filter(|function| function.static_cost.is_none())
            .map(|function| function.function.clone())
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();
        Err(CompileError::MissingClassicalCosts { functions: missing })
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
        let mut copy = self.with_simulation_attributes(&attributes)?;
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
            .map(|attributes| self.with_simulation_attributes(&attributes))
            .transpose()
    }

    pub(crate) fn with_simulation_physics(&self, attributes: &str) -> Result<Self, Error> {
        let mut copy = self.with_simulation_attributes(attributes)?;
        copy.system_readout_crosstalk = self.system_readout_crosstalk.clone();
        Ok(copy)
    }

    fn with_simulation_attributes(&self, attributes: &str) -> Result<Self, Error> {
        let module = Module::read(&self.serialize()?, &crate::ReadOptions::default())?;
        module.set_attributes(attributes)?;
        let mut copy = self.clone();
        copy.module = Arc::new(module);
        copy.clear_compiled_binding();
        copy.prepared_source = if let Some(source) = self.callback_source() {
            let source = source.bind_values(&[])?;
            source.set_attributes(attributes)?;
            Some(PreparedScheduleSource::for_callbacks(source))
        } else {
            None
        };
        copy.system_readout_crosstalk = None;
        Ok(copy)
    }

    /// Return the longest run time in cycles, or `None` for an unbounded wait.
    #[doc = include_str!("python_links/Scheduled/latest_end_cycles.md")]
    pub fn latest_end_cycles(&self) -> Result<Option<i64>, Error> {
        self.timing()?.latest_end_cycles(self)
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
        self.check_limits_with_pulse_diagnostics(
            limits,
            |_| crate::controller::PULSE_LENGTH_SAMPLE_LIMIT,
            None,
        )
    }

    pub(crate) fn check_limits_with_pulse_diagnostics(
        &self,
        limits: &crate::ControllerLimits<'_>,
        diagnostic_limit: fn(u64) -> usize,
        mut index: Option<&mut Option<crate::controller::IndexedPulseLengths>>,
    ) -> Result<crate::ControllerLimitReport, Error> {
        let target = self.target();
        let timing = &target.acquisition_timing;
        let delays = limits
            .detectors
            .iter()
            .any(|&(qudit, _)| timing.has_return(qudit))
            .then(|| {
                timing.detector_delays(limits.detectors, limits.detector_delays, self.clock_ghz)
            })
            .transpose()?;
        let mut report = self.module.check_controller_with_pulse_diagnostics(
            &crate::ControllerLimits {
                detector_delays: delays.as_deref().unwrap_or(limits.detector_delays),
                analog_lines: None,
                shared_output_lines: None,
                ..*limits
            },
            diagnostic_limit,
            index.as_deref_mut(),
        )?;
        if let Some(configuration) = limits.shared_output_lines {
            let mut shared = self.module.check_shared_output_capacity(
                configuration,
                self.clock_ghz,
                target.has_own_carrier(),
            )?;
            if let Some(index) = index.and_then(Option::as_mut) {
                index.prepend(shared.violations.len());
            }
            report.violation_count = report
                .violation_count
                .saturating_add(shared.violation_count);
            shared.violations.append(&mut report.violations);
            report.violations = shared.violations;
            report.unresolved.extend(shared.unresolved);
            // A native sampled walk can decline before looking at its limits.
            // After shared output checking, only keep that retry if a native
            // check can still affect the result. The site tree stays compact
            // and protects the automatic acquisition and spacing checks.
            if report.needs_summary
                && !shared.needs_summary
                && !limits.has_native_constraints()
                && self.module.site_tree().is_ok_and(|tree| {
                    tree.sites.iter().all(|site| match site.operation.as_str() {
                        "probe" => false,
                        "drive" | "readout" => {
                            site.duration_cycles.is_some_and(|cycles| cycles > 0)
                        }
                        _ => true,
                    })
                })
            {
                report.needs_summary = false;
            }
            report.needs_summary |= shared.needs_summary;
        }
        if let Some(configuration) = limits.analog_lines {
            let analog = self.module.check_drive_analog(
                configuration,
                self.clock_ghz,
                target.qudit_frequencies_hz(),
            )?;
            report.violation_count = report
                .violation_count
                .saturating_add(analog.violation_count);
            report.violations.extend(analog.violations);
            report.unresolved.extend(analog.unresolved);
            report.needs_summary |= analog.needs_summary;
        }
        Ok(report)
    }

    /// Return the operation and parameter counts inherited from the compiled kernel.
    pub const fn metrics(&self) -> CompileMetrics {
        self.metrics
    }

    fn clear_compiled_binding(&mut self) {
        self.binding_arguments = None;
        if self.target.compiled_source.is_some() {
            Arc::make_mut(&mut self.target).compiled_source = None;
        }
    }
}

#[derive(Clone, Debug)]
struct ScheduleTarget {
    target: Target,
    link_names: BTreeMap<i64, String>,
    random_indices: BTreeMap<String, i64>,
    timing_break_sources: Vec<(&'static str, u32)>,
    idle_sites: Option<Arc<idle::IdleSources>>,
    program_qudits: ProgramQudits,
    properties: ScheduleProperties,
    split_programs: Option<Arc<split::ProgramSplit>>,
    compiled_source: Option<Arc<CompiledState>>,
    pair_controls: Option<Arc<crate::simulation::PreparedPairControls>>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScheduleProperties {
    timings: CompileTimings,
    uses_float_duration: bool,
    uses_float_sigma: bool,
    reused_trace_for_line_delays: bool,
}

impl ScheduleTarget {
    fn new(
        target: &Target,
        random_indices: BTreeMap<String, i64>,
        timing_break_sources: Vec<(&'static str, u32)>,
        program_qudits: ProgramQudits,
        properties: ScheduleProperties,
        idle_sites: Option<Arc<idle::IdleSources>>,
        compiled_source: Option<Arc<CompiledState>>,
    ) -> Arc<Self> {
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
            timing_break_sources,
            idle_sites,
            program_qudits,
            properties,
            split_programs: None,
            compiled_source,
            pair_controls: None,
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

#[derive(Debug)]
enum BackendTimingSource {
    Concrete(Arc<Module>),
    NeedsBinding,
}

/// The native module before specialization and its recently lowered calls.
#[derive(Debug)]
#[doc = include_str!("python_links/compiler/CompiledKernel.md")]
pub struct CompiledKernel {
    state: Arc<CompiledState>,
    metrics: CompileMetrics,
    call_target: Arc<ScheduleTarget>,
}

impl fmt::Display for CompiledKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<compiled pulse kernel {}>", self.state.signature)
    }
}

#[derive(Debug)]
struct CompiledState {
    signature: KernelSignature,
    source: Arc<Module>,
    prepared_source: Option<Arc<PreparedScheduleSource>>,
    keep_idle_source: bool,
    backend_timing_source: Option<BackendTimingSource>,
    has_rolled_classical_calls: bool,
    timing_origins: Box<[(usize, &'static Location<'static>)]>,
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    cpu_only_model: Option<&'static str>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    has_shot_relaxation: bool,
    shot_qudits: Option<Arc<[i64]>>,
    passes: Vec<&'static CStr>,
    bind_placed_values: bool,
    reuse_amplitude: bool,
    parameters: Vec<ParameterInfo>,
    unit_warnings: Vec<UnitWarning>,
    warnings: Option<Arc<[SpecializationWarning]>>,
    runtime_qudits: Option<RuntimeQudits>,
    check_program_limits: bool,
    check_instruction_limits: bool,
    controller_limits: Option<TargetControllerLimits>,
    cache: Mutex<SpecializationCache>,
}

fn check_schedule(
    module: &Module,
    readout_latency: i64,
    target: &Target,
    limits: Option<&TargetControllerLimits>,
) -> Result<(), Error> {
    module.check_target_program_limits(readout_latency, target)?;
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
    target: &Target,
    controller_limits: Option<&TargetControllerLimits>,
    retain_prepared_source: bool,
) -> Result<Option<Module>, Error> {
    let prepared_source = prepare_for_schedule(module, passes, retain_prepared_source)?;
    place_and_check(module, schedule, checks, target, controller_limits)?;
    Ok(prepared_source)
}

fn prepare_for_schedule(
    module: &Module,
    passes: &[&CStr],
    retain_prepared_source: bool,
) -> Result<Option<Module>, Error> {
    if !passes.is_empty() {
        module.run_prepared_passes(passes)?;
    }
    // Scheduling may inline blocks and reshape loops. Keep the authored
    // structure for callback lowering and retained idle replacement.
    retain_prepared_source
        .then(|| module.bind_values(&[]))
        .transpose()
}

fn place_and_check(
    module: &Module,
    schedule: &ScheduleOptions<'_>,
    checks: bool,
    target: &Target,
    controller_limits: Option<&TargetControllerLimits>,
) -> Result<(), Error> {
    module.schedule(schedule)?;
    if checks {
        check_schedule(module, schedule.readout_latency, target, controller_limits)?;
    }
    Ok(())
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
    compile_recorded(kernel, options, None, None)
}

impl Context {
    /// Compile a recorded kernel in this context. The compiled kernel retains the context.
    pub fn compile(
        &self,
        kernel: &Kernel<'_>,
        options: &CompileOptions<'_>,
    ) -> Result<CompiledKernel, CompileError> {
        compile_recorded(kernel, options, None, Some(self))
    }
}

struct FlattenedBlocks {
    words: Vec<i64>,
    removed: Vec<(usize, usize)>,
}

fn packed_payload_bounds(words: &[i64], offset: usize) -> (usize, usize) {
    let length = ((words[offset] >> packed::PAYLOAD_LEN_SHIFT) & packed::PAYLOAD_LEN_MASK) as usize;
    if length == packed::EXTENDED_PAYLOAD {
        (offset + 2, offset + 2 + words[offset + 1] as usize)
    } else {
        (offset + 1, offset + 1 + length)
    }
}

impl FlattenedBlocks {
    fn from_words(
        words: &[i64],
        source_at: impl Fn(u64) -> Option<&'static Location<'static>>,
    ) -> Result<Self, CompileError> {
        let mut flattened = Self {
            words: Vec::with_capacity(words.len()),
            removed: Vec::new(),
        };
        let mut offset = 0;
        while offset < words.len() {
            let header = words[offset];
            let (payload, end) = packed_payload_bounds(words, offset);
            match header & packed::OPCODE_MASK {
                packed::OP_BLOCK_BEGIN => {
                    let name_len = words[payload + 1] as usize;
                    let name = &words[payload + 2..payload + 2 + name_len.div_ceil(8)];
                    if end - payload == 3 + name.len() {
                        let bytes: Vec<u8> =
                            name.iter().flat_map(|word| word.to_ne_bytes()).collect();
                        let callee = String::from_utf8_lossy(&bytes[..name_len]).into_owned();
                        return Err(CompileError::ScheduleBlockBudget {
                            callee,
                            location: source_at(offset as u64),
                        });
                    }
                    flattened.removed.push((flattened.words.len(), end));
                }
                packed::OP_BLOCK_END => flattened.removed.push((flattened.words.len(), end)),
                _ => flattened.words.extend_from_slice(&words[offset..end]),
            }
            offset = end;
        }
        Ok(flattened)
    }

    fn original_offset(&self, word: u64) -> u64 {
        let index = self
            .removed
            .partition_point(|&(output, _)| output as u64 <= word);
        if let Some(&(output, input)) = index.checked_sub(1).and_then(|i| self.removed.get(i)) {
            return word + (input - output) as u64;
        }
        word
    }
}

fn compile_recorded(
    kernel: &Kernel<'_>,
    options: &CompileOptions<'_>,
    idle: Option<idle::IdleRecording>,
    context: Option<&Context>,
) -> Result<CompiledKernel, CompileError> {
    let ffi_started = Instant::now();
    let keep_idle_source = idle.is_some()
        && kernel
            .sources
            .iter()
            .any(|&(offset, _)| kernel.words[offset] & packed::OPCODE_MASK == packed::OP_FOR_BEGIN);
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
    let words = idle
        .as_ref()
        .map_or(kernel.packed_words(), |recording| recording.words());
    let source_at = |word| match &idle {
        Some(recording) => recording.source_at(word),
        None => kernel.source_at(word),
    };
    let flattened = options
        .flatten_schedules
        .then(|| FlattenedBlocks::from_words(words, source_at))
        .transpose()?;
    let words = flattened
        .as_ref()
        .map_or(words, |input| input.words.as_slice());
    let decoded_source_at = |word| {
        source_at(
            flattened
                .as_ref()
                .map_or(word, |input| input.original_offset(word)),
        )
    };
    let module = Module::from_recorded(words, &inputs, kernel.name.as_deref(), context).map_err(
        |error| {
            let Error::Native(native) = error else {
                return CompileError::Native {
                    error,
                    location: None,
                };
            };
            let location = native.packed_word.and_then(decoded_source_at);
            CompileError::Native {
                error: Error::Native(native),
                location,
            }
        },
    )?;
    module.apply_target(
        kernel.target,
        kernel.max_duration_cycles,
        &kernel.used_links,
    )?;
    let passes_started = Instant::now();
    let ffi = passes_started.duration_since(ffi_started);
    if !kernel.broadcast_drive_lines.is_empty() {
        let lines: Vec<_> = kernel
            .broadcast_drive_lines
            .iter()
            .map(|((qudits, number), frequency)| {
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
    let backend_timing_source = if !options.backend_result_ready {
        None
    } else if specialize {
        Some(BackendTimingSource::NeedsBinding)
    } else {
        if !passes.is_empty() {
            module.run_prepared_passes(&passes)?;
        }
        Some(BackendTimingSource::Concrete(Arc::new(
            module.bind_values(&[])?,
        )))
    };
    let prepared_source = if specialize {
        None
    } else {
        let passes = if backend_timing_source.is_some() {
            &[]
        } else {
            passes.as_slice()
        };
        prepare_for_schedule(
            &module,
            passes,
            kernel.has_rolled_classical_calls || keep_idle_source,
        )?
    };
    let passes_finished = Instant::now();
    let passes_duration = passes_finished.duration_since(passes_started);
    let scheduling = if specialize {
        Duration::ZERO
    } else {
        place_and_check(
            &module,
            &schedule,
            options.check_program_limits,
            kernel.target,
            controller_limits.as_ref(),
        )
        .map_err(|error| {
            // A loaded calibration can contribute operations from its own
            // packed stream. Its offsets do not identify sites in this kernel.
            CompileError::from_schedule(error, |word| {
                (!kernel.has_definition_calls)
                    .then(|| decoded_source_at(word))
                    .flatten()
            })
        })?;
        passes_finished.elapsed()
    };
    let mut timing_origins = Vec::new();
    if specialize && kernel.has_classical_timing_limits && !kernel.has_definition_calls {
        let mut offset = 0;
        while offset < words.len() {
            if words[offset] & packed::OPCODE_MASK == packed::OP_CLASSICAL_SUBMIT
                && let Some(location) = decoded_source_at(offset as u64)
            {
                timing_origins.push((offset, location));
            }
            offset = packed_payload_bounds(words, offset).1;
        }
    }
    let metrics = CompileMetrics {
        op_count: kernel.op_count,
        parameter_count: parameters.len(),
    };
    let source = Arc::new(module);
    let prepared_source = prepared_source.map(|prepared| {
        PreparedScheduleSource::for_placement(
            prepared,
            &source,
            kernel.has_rolled_classical_calls,
            keep_idle_source,
        )
    });
    let state = Arc::new(CompiledState {
        signature: kernel.signature,
        source,
        prepared_source,
        keep_idle_source,
        backend_timing_source,
        has_rolled_classical_calls: kernel.has_rolled_classical_calls,
        timing_origins: timing_origins.into_boxed_slice(),
        schedule,
        clock_ghz: kernel.target.clock_ghz(),
        detectors: kernel.target.single_controller_detectors().map(Arc::new),
        cpu_only_model: kernel.target.cpu_only_model(),
        system_readout_crosstalk: kernel.target.system_readout_crosstalk(),
        has_shot_relaxation: kernel
            .target
            .shot_hardware
            .as_ref()
            .is_some_and(|hardware| hardware.has_relaxation()),
        shot_qudits: (!kernel.shot_qudits.is_empty())
            .then(|| Arc::from(kernel.shot_qudits.as_slice())),
        passes,
        bind_placed_values: !keep_idle_source
            && simple_binding
            && kernel.slot_count > 0
            && !kernel.parameters().is_empty()
            && kernel
                .parameters()
                .iter()
                .all(|parameter| parameter.dtype == NumericType::F64),
        reuse_amplitude: !keep_idle_source && simple_binding && kernel.slot_count == 0,
        parameters: kernel.parameters().to_vec(),
        unit_warnings: kernel.unit_warnings().to_vec(),
        warnings: kernel.warnings.clone(),
        runtime_qudits,
        check_program_limits: options.check_program_limits,
        check_instruction_limits: options.check_program_limits
            && kernel.target.has_instruction_limits(),
        controller_limits,
        cache: Mutex::default(),
    });
    // Every bound call already keeps its target alive. Share the compilation
    // state there, outside its own cache.
    let compiled_source = (!state.parameters.is_empty()).then(|| Arc::clone(&state));
    let call_target = ScheduleTarget::new(
        kernel.target,
        kernel.random_indices.clone(),
        kernel.timing_break_sources.clone(),
        kernel.program_qudits.clone(),
        ScheduleProperties {
            timings: CompileTimings {
                trace: kernel.trace_duration,
                ffi,
                passes: passes_duration,
                schedule: scheduling,
            },
            uses_float_duration: kernel.uses_float_duration,
            uses_float_sigma: kernel.uses_float_sigma,
            reused_trace_for_line_delays: kernel.reused_trace_for_line_delays,
        },
        idle.map(idle::IdleRecording::into_sites),
        compiled_source,
    );
    Ok(CompiledKernel {
        state,
        metrics,
        call_target,
    })
}

impl CompiledKernel {
    /// Unit warnings captured during Rust kernel recording.
    pub fn unit_warnings(&self) -> &[UnitWarning] {
        &self.state.unit_warnings
    }

    /// Explicit specialization warnings from the recorded Rust kernel.
    pub fn warnings(&self) -> &[SpecializationWarning] {
        self.state.warnings.as_deref().unwrap_or_default()
    }

    #[doc = include_str!("python_links/compiler/CompiledKernel/parameters.md")]
    pub fn parameters(&self) -> &[ParameterInfo] {
        &self.state.parameters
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
        self.state.source.definition_from_kernel(
            name,
            returned_readouts,
            length_defaults,
            &self.state.schedule,
        )
    }

    fn specialization_cache(&self) -> MutexGuard<'_, SpecializationCache> {
        self.state
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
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
            .is_none_or(|(previous, _)| previous.as_ref() != carriers)
        {
            let placed = self.state.source.place_qudits(
                carriers,
                &slots.drive_frequencies_hz,
                &slots.readout_frequencies_hz,
            )?;
            cache.placed_source = Some((Arc::from(carriers), placed));
        }
        let (placed_carriers, placed) =
            cache.placed_source.as_ref().expect("placed binding source");
        let module = placed.bind_and_schedule(values, &self.state.schedule)?;
        if self.state.check_program_limits {
            check_schedule(
                &module,
                self.state.schedule.readout_latency,
                &self.call_target.target,
                self.state.controller_limits.as_ref(),
            )?;
        }
        Ok(ConcreteSchedule {
            module: Arc::new(module),
            prepared_source: None,
            carriers: Some(Arc::clone(placed_carriers)),
            shot_qudits: self.specialized_shot_qudits(carriers),
        })
    }

    fn lower_reused_amplitude(
        &self,
        key: &[ArgumentKey],
        cache: &mut SpecializationCache,
    ) -> Option<ConcreteSchedule> {
        if !self.state.reuse_amplitude || cache.calls.is_empty() {
            return None;
        }
        let (index, uses) = (*cache
            .amplitude_argument
            .get_or_insert_with(|| self.state.source.amplitude_argument().ok().flatten()))?;
        let ArgumentKey::Float(replacement) = *key.get(index)? else {
            return None;
        };
        let (previous_key, concrete) = cache.calls.iter().rev().find(|(previous, _)| {
            key[..index] == previous.0[..index] && key[index + 1..] == previous.0[index + 1..]
        })?;
        let ArgumentKey::Float(previous) = previous_key.0[index] else {
            return None;
        };
        let module = concrete
            .module
            .rebind_amplitude(f64::from_bits(previous), f64::from_bits(replacement), uses)
            .ok()
            .flatten()?;
        if self.state.check_program_limits {
            check_schedule(
                &module,
                self.state.schedule.readout_latency,
                &self.call_target.target,
                self.state.controller_limits.as_ref(),
            )
            .ok()?;
        }
        Some(ConcreteSchedule {
            module: Arc::new(module),
            prepared_source: None,
            carriers: None,
            shot_qudits: concrete.shot_qudits.clone(),
        })
    }

    /// Print the generic Pulse IR before binding numeric arguments.
    #[doc = include_str!("python_links/compiler/CompiledKernel/mlir.md")]
    pub fn mlir(&self) -> Result<String, Error> {
        self.mlir_at(IrLevel::Pulse)
    }

    /// Print the compiled module at the requested IR level. Lower a concrete
    /// call before requesting a level that needs runtime values or carriers.
    pub fn mlir_at(&self, level: IrLevel) -> Result<String, Error> {
        self.state.source.print(level)
    }

    /// Bind and schedule a call without runtime qudits.
    #[doc = include_str!("python_links/compiler/CompiledKernel/lower.md")]
    pub fn lower(&self, arguments: &[Argument]) -> Result<Scheduled, CompileError> {
        self.lower_placed(arguments, &[])
    }

    /// Lower a concrete call with the selected controller backend.
    ///
    /// With [`CompileOptions::backend_result_ready`], apply the backend's
    /// readout timing before checking its instruction counts.
    pub fn lower_placed_with_backend<B: crate::backends::Backend>(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
        controller: usize,
        backend: &B,
    ) -> Result<Scheduled, CompileError> {
        let mut scheduled = self.lower_placed_unchecked(arguments, carriers)?;
        if let Some(source) = &self.state.backend_timing_source {
            scheduled = backend_readiness::settle(scheduled, controller, backend, || {
                self.prepare_backend_timing_source(source, arguments, carriers)
            })?;
            if self.state.check_program_limits {
                check_schedule(
                    &scheduled.module,
                    self.state.schedule.readout_latency,
                    scheduled.target(),
                    self.state.controller_limits.as_ref(),
                )?;
            }
        }
        // Rebinding without the backend would bypass its timing and limit checks.
        scheduled.clear_compiled_binding();
        if self.state.check_program_limits {
            Ok(scheduled.apply_backend_instruction_limits(controller, backend)?)
        } else {
            Ok(scheduled)
        }
    }

    fn prepare_backend_timing_source(
        &self,
        source: &BackendTimingSource,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<Arc<Module>, Error> {
        if let BackendTimingSource::Concrete(module) = source {
            return Ok(Arc::clone(module));
        }
        let mut floats = Vec::new();
        let mut integers = Vec::new();
        for argument in arguments {
            match *argument {
                Argument::Float(value) => floats.push(value),
                Argument::Integer(value) => integers.push(value),
            }
        }
        let module = match &self.state.runtime_qudits {
            Some(slots) => self.state.source.specialize_placed(
                &floats,
                &integers,
                carriers,
                &slots.drive_frequencies_hz,
                &slots.readout_frequencies_hz,
            )?,
            None => self.state.source.specialize(&floats, &integers)?,
        };
        if !self.state.passes.is_empty() {
            module.run_prepared_passes(&self.state.passes)?;
        }
        Ok(Arc::new(module))
    }

    /// Lower a concrete call and check the classical limits using supplied costs.
    /// The additional check is enabled when `check_program_limits` is set.
    pub fn lower_with_controller_costs(
        &self,
        arguments: &[Argument],
        costs: &[FunctionCost],
    ) -> Result<Scheduled, CompileError> {
        self.lower_placed_with_controller_costs(arguments, &[], costs)
    }

    /// Bind runtime qudits and numeric arguments, schedule the call, and check
    /// its classical limits using supplied costs when program limits are enabled.
    pub fn lower_placed_with_controller_costs(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
        costs: &[FunctionCost],
    ) -> Result<Scheduled, CompileError> {
        let mut scheduled = self.lower_placed(arguments, carriers)?;
        if self.state.check_program_limits {
            scheduled.check_controller_costs(costs)?;
            scheduled.clear_compiled_binding();
        }
        Ok(scheduled)
    }

    /// Bind runtime qudits to physical carrier IDs in slot order, bind numeric
    /// arguments and schedule the call. Each slot must use a distinct carrier.
    /// Repeated calls reuse the native module.
    #[inline]
    pub fn lower_placed(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<Scheduled, CompileError> {
        if self.state.check_instruction_limits {
            return self.lower_placed_with_instruction_limits(arguments, carriers);
        }
        self.lower_placed_unchecked(arguments, carriers)
    }

    #[cold]
    fn lower_placed_with_instruction_limits(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<Scheduled, CompileError> {
        Ok(self
            .lower_placed_unchecked(arguments, carriers)?
            .apply_instruction_limits()?)
    }

    fn lower_placed_unchecked(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<Scheduled, CompileError> {
        self.lower_placed_inner(arguments, carriers, false)
    }

    // Keep validation and the newest-entry hit in the normal lowering path.
    // The schedule-summary retry shares those checks but is a cold caller.
    #[inline(always)]
    fn lower_placed_inner(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
        keep_refused: bool,
    ) -> Result<Scheduled, CompileError> {
        if arguments.len() != self.state.parameters.len() {
            return Err(CompileError::ArgumentCount {
                expected: self.state.parameters.len(),
                found: arguments.len(),
            });
        }
        let expected = self
            .state
            .runtime_qudits
            .as_ref()
            .map_or(0, |slots| slots.count);
        if carriers.len() != expected {
            return Err(CompileError::CarrierCount {
                expected,
                found: carriers.len(),
            });
        }
        if arguments.is_empty() && carriers.is_empty() {
            return Ok(Scheduled {
                module: Arc::clone(&self.state.source),
                prepared_source: self.state.prepared_source.clone(),
                carriers: None,
                metrics: self.metrics,
                schedule: self.state.schedule,
                clock_ghz: self.state.clock_ghz,
                detectors: self.state.detectors.clone(),
                target: Arc::clone(&self.call_target),
                cpu_only_model: self.state.cpu_only_model,
                system_readout_crosstalk: self.state.system_readout_crosstalk.clone(),
                shot_qudits: self.state.shot_qudits.clone(),
                loaded: None,
                binding_arguments: None,
            });
        }

        let mut cache = self.specialization_cache();
        // The newest entry has already validated these arguments and carriers.
        if let Some((key, concrete)) = cache.calls.last()
            && matches_call(&key.0, arguments, carriers)
        {
            let binding_arguments = carriers.is_empty().then(|| Arc::clone(key));
            let scheduled = self.finish_specialization(concrete, binding_arguments);
            cache.hits = cache.hits.saturating_add(1);
            return Ok(scheduled);
        }
        self.lower_older_or_new(arguments, carriers, cache, keep_refused)
    }

    #[cold]
    #[inline(never)]
    fn lower_older_or_new(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
        mut cache: MutexGuard<'_, SpecializationCache>,
        keep_refused: bool,
    ) -> Result<Scheduled, CompileError> {
        if let Some(index) = cache
            .calls
            .iter()
            .rev()
            .skip(1)
            .position(|(key, _)| matches_call(&key.0, arguments, carriers))
        {
            let position = cache.calls.len() - index - 2;
            let entry = cache.calls.remove(position);
            let binding_arguments = carriers.is_empty().then(|| Arc::clone(&entry.0));
            let scheduled = self.finish_specialization(&entry.1, binding_arguments);
            cache.calls.push(entry);
            cache.hits = cache.hits.saturating_add(1);
            return Ok(scheduled);
        }
        if let Some(slots) = &self.state.runtime_qudits {
            for (slot, carrier) in carriers.iter().copied().enumerate() {
                if slots.carrier_ids.binary_search(&carrier).is_err() {
                    return Err(CompileError::InvalidCarrier { slot, carrier });
                }
            }
        }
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
        for (argument, param) in arguments.iter().zip(&self.state.parameters) {
            match (*argument, param.dtype) {
                (Argument::Float(value), NumericType::F64) if value.is_nan() => {
                    return Err(Error::Diagnostic {
                        kind: ErrorKind::InvalidValue,
                        message: format!(
                            "kernel argument {:?} is NaN; a float argument must be a number",
                            param.name
                        ),
                        problems: Vec::new(),
                    }
                    .into());
                }
                (Argument::Float(value), NumericType::F64) => {
                    key.push(ArgumentKey::Float(value.to_bits()));
                }
                (Argument::Integer(value), NumericType::I64) => {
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
        let reused = (!keep_refused)
            .then(|| self.lower_reused_amplitude(&key, &mut cache))
            .flatten();
        let specialized = if let Some(bound) = reused {
            bound
        } else {
            // Reusing a scheduled amplitude only needs the validated key.
            let mut floats = Vec::new();
            let mut integers = Vec::new();
            for &argument in arguments {
                match argument {
                    Argument::Float(value) => floats.push(value),
                    Argument::Integer(value) => integers.push(value),
                }
            }
            if !keep_refused
                && self.state.bind_placed_values
                && !self.state.has_rolled_classical_calls
                && floats.iter().all(|value| value.is_finite())
                && let Some(slots) = &self.state.runtime_qudits
                && let Ok(bound) = self.lower_placed_values(slots, carriers, &floats, &mut cache)
            {
                bound
            } else {
                // The generic specialization preserves diagnostics if folding or
                // scheduling a bound copy fails.
                let module = match &self.state.runtime_qudits {
                    Some(slots) => self.state.source.specialize_placed(
                        &floats,
                        &integers,
                        carriers,
                        &slots.drive_frequencies_hz,
                        &slots.readout_frequencies_hz,
                    )?,
                    None => self.state.source.specialize(&floats, &integers)?,
                };
                let prepared_source = optimize_and_schedule(
                    &module,
                    &self.state.passes,
                    &self.state.schedule,
                    self.state.check_program_limits && !keep_refused,
                    &self.call_target.target,
                    self.state.controller_limits.as_ref(),
                    self.state.has_rolled_classical_calls || self.state.keep_idle_source,
                )
                .map_err(|error| {
                    CompileError::from_schedule(error, |word| {
                        let index = usize::try_from(word).ok()?;
                        let sites = &self.state.timing_origins;
                        let at = sites
                            .binary_search_by_key(&index, |(offset, _)| *offset)
                            .ok()?;
                        Some(sites[at].1)
                    })
                })?;
                let module = Arc::new(module);
                let prepared_source = prepared_source.map(|prepared| {
                    PreparedScheduleSource::for_placement(
                        prepared,
                        &module,
                        self.state.has_rolled_classical_calls,
                        self.state.keep_idle_source,
                    )
                });
                ConcreteSchedule {
                    module,
                    prepared_source,
                    carriers: (!carriers.is_empty()).then(|| Arc::from(carriers)),
                    shot_qudits: self.specialized_shot_qudits(carriers),
                }
            }
        };
        if keep_refused {
            // A refused placement must never satisfy a later call to lower().
            return Ok(self.finish_specialization(&specialized, None));
        }
        cache.misses = cache.misses.saturating_add(1);
        if cache.calls.len() == CACHE_CAPACITY {
            cache.calls.remove(0);
            cache.evictions = cache.evictions.saturating_add(1);
        }
        let key = Arc::new(BindingKey(key));
        let binding_arguments = carriers.is_empty().then(|| Arc::clone(&key));
        let scheduled = self.finish_specialization(&specialized, binding_arguments);
        cache.calls.push((key, specialized));
        Ok(scheduled)
    }

    fn specialized_shot_qudits(&self, carriers: &[i64]) -> Option<Arc<[i64]>> {
        if carriers.is_empty() || !self.state.has_shot_relaxation {
            return self.state.shot_qudits.clone();
        }
        let fixed = self.state.shot_qudits.as_deref().unwrap_or_default();
        Some([fixed, carriers].concat().into())
    }

    #[inline(always)]
    fn finish_specialization(
        &self,
        concrete: &ConcreteSchedule,
        binding_arguments: Option<Arc<BindingKey>>,
    ) -> Scheduled {
        Scheduled {
            module: Arc::clone(&concrete.module),
            prepared_source: concrete.prepared_source.clone(),
            carriers: concrete.carriers.clone(),
            metrics: self.metrics,
            schedule: self.state.schedule,
            clock_ghz: self.state.clock_ghz,
            detectors: self.state.detectors.clone(),
            target: Arc::clone(&self.call_target),
            cpu_only_model: self.state.cpu_only_model,
            system_readout_crosstalk: self.state.system_readout_crosstalk.clone(),
            shot_qudits: concrete.shot_qudits.clone(),
            loaded: None,
            binding_arguments,
        }
    }
}
