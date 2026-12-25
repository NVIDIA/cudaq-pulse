// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
    panic::Location,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use crate::module::TargetMemoryLimits;
use crate::{
    BuildInputs, Error, ErrorCode, ErrorKind, EventTable, IrLevel, Kernel, LoadOptions, LoadValue,
    LoadedArgumentKind, Module, NumericType, PackedParameter, ParameterInfo, ReadOptions,
    ScheduleOptions, Target, Time,
};

/// The native scheduling policy used to place the program's operations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Schedule {
    Asap,
    #[default]
    Alap,
    Rcp,
    AlapRcp,
}

impl Schedule {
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
pub enum Pass {
    Verify,
    FoldConstants,
    RemoveUnused,
    MergeWaits,
    SimplifyControlFlow,
    FoldPhases,
    FusePulses,
    HoistLoopInvariants,
}

impl Pass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verify => "pulse-verify",
            Self::FoldConstants => "pulse-fold-constants",
            Self::RemoveUnused => "pulse-remove-unused",
            Self::MergeWaits => "pulse-merge-waits",
            Self::SimplifyControlFlow => "pulse-simplify-control-flow",
            Self::FoldPhases => "pulse-fold-phases",
            Self::FusePulses => "pulse-fuse-pulses",
            Self::HoistLoopInvariants => "pulse-hoist-loop-invariants",
        }
    }
}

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
    pub schedule: Schedule,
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
    Float(f64),
    Integer(i64),
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CompileError {
    Native {
        error: Error,
        location: Option<&'static Location<'static>>,
    },
    ArgumentCount {
        expected: usize,
        found: usize,
    },
    ArgumentType {
        name: String,
        expected: NumericType,
    },
    CarrierCount {
        expected: usize,
        found: usize,
    },
    InvalidCarrier {
        slot: usize,
        carrier: i64,
    },
}

impl CompileError {
    /// Return the category of a compile or kernel argument failure.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Native { error, .. } => error.kind(),
            Self::ArgumentCount { .. } | Self::ArgumentType { .. } | Self::CarrierCount { .. } => {
                ErrorKind::InvalidType
            }
            Self::InvalidCarrier { .. } => ErrorKind::InvalidValue,
        }
    }

    /// Return the stable diagnostic code, when one was assigned.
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
    pub op_count: usize,
    pub parameter_count: usize,
}

#[derive(Debug, Eq, PartialEq)]
enum ArgumentKey {
    Float(u64),
    Integer(i64),
    Carrier(i64),
}

type CachedCall = (Vec<ArgumentKey>, Arc<Module>);
const CACHE_CAPACITY: usize = 8;

/// Statistics for the concrete schedules cached by a compiled Rust kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheInfo {
    /// The number of schedules currently held.
    pub size: usize,
    /// Calls that reused a cached schedule.
    pub hits: usize,
    /// Concrete specializations built successfully on cache misses.
    pub misses: usize,
    /// Schedules removed to make space for more recent calls.
    pub evictions: usize,
    /// The maximum number of schedules held.
    pub capacity: usize,
}

#[derive(Debug, Default)]
struct SpecializationCache {
    calls: VecDeque<CachedCall>,
    hits: usize,
    misses: usize,
    evictions: usize,
}

/// An owned native module with concrete arguments and scheduling applied.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/compiler/Scheduled.md")]
pub struct Scheduled {
    module: Arc<Module>,
    metrics: CompileMetrics,
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    link_names: Arc<BTreeMap<i64, String>>,
    cpu_only_model: Option<&'static str>,
}

impl Scheduled {
    pub(crate) fn simulation_module(&self) -> &Module {
        &self.module
    }

    pub(crate) fn link_names(&self) -> &BTreeMap<i64, String> {
        &self.link_names
    }

    pub(crate) fn simulation_schedule(&self) -> &ScheduleOptions<'static> {
        &self.schedule
    }

    /// Write canonical controller /2 bytes for this concrete program.
    #[doc = include_str!("python_links/Scheduled/export_v2.md")]
    pub fn export_v2(&self, options: &crate::export::ExportOptions<'_>) -> Result<Vec<u8>, Error> {
        self.module
            .export_with_schedule(options, self.schedule.policy)
    }

    /// Write canonical controller /1 bytes, with each loop iteration listed.
    pub fn export_v1(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        self.module
            .export_flat_with_schedule(options, self.schedule.policy, controller, None)
    }

    /// Write the timed events, segments, and call manifest for a controller emulator.
    #[doc = include_str!("python_links/Scheduled/export_emulator.md")]
    pub fn export_emulator(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        self.module.export_emulator(options, controller)
    }

    /// Write /1 with the symbolic provenance of this specialization.
    pub fn export_v1_with_role(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
        role: &crate::export::ExportRole<'_>,
    ) -> Result<Vec<u8>, Error> {
        self.module
            .export_flat_with_schedule(options, self.schedule.policy, controller, Some(role))
    }

    #[doc = include_str!("python_links/compiler/Scheduled/mlir.md")]
    pub fn mlir(&self, level: IrLevel) -> Result<String, Error> {
        self.module.print(level)
    }

    pub fn events(&self, inline_limit: i64) -> Result<EventTable, Error> {
        self.module.events(inline_limit)
    }

    /// Read the scheduled pulses, envelope trees and acquisition windows.
    #[doc = include_str!("python_links/compiler/Scheduled/detail.md")]
    pub fn detail(&self) -> Result<crate::Detail, Error> {
        let mut detail = self.module.detail()?;
        if let Some(detectors) = &self.detectors {
            for acquisition in &mut detail.acquisitions {
                let probe = &detail.pulses[acquisition.probe];
                acquisition.detector = probe.qudit.and_then(|qudit| detectors.get(&qudit).copied());
            }
        }
        Ok(detail)
    }

    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        self.module.serialize()
    }

    /// Evolve the density through one interval along the specified measurement path.
    pub fn propagate_cpu(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::CpuSimulationResult, Error> {
        self.module.propagate_cpu(options)
    }

    /// Check the target's model before opening a GPU runtime.
    pub fn check_gpu_support(&self) -> Result<(), Error> {
        self.cpu_only_model
            .map_or(Ok(()), |model| Err(Error::CpuOnlySimulationModel(model)))
    }

    /// Evolve the density through one interval using the loaded GPU runtime.
    pub fn propagate_gpu(
        &self,
        runtime: &crate::gpu::GpuRuntime,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::DensityResult, Error> {
        self.check_gpu_support()?;
        self.module.propagate_gpu(runtime, options)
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

    /// Return the longest run time in cycles, or `None` for an unbounded wait.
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
        self.module.check_controller(limits)
    }

    pub const fn metrics(&self) -> CompileMetrics {
        self.metrics
    }
}

/// Load a Pulse MLIR entry on the target's physical carrier IDs, in qudit
/// argument order. The input can be assembly or bytecode known to the native
/// dialects. With no requested policy a timed entry keeps its written times.
///
/// The clock and qudit count in the native load options must match the target
/// and placement. Supply the entry's named numeric arguments in the load
/// options. The loader folds lengths into the schedule and binds remaining
/// floating-point values by name. Classical link IDs and declaration
/// overrides can also be supplied explicitly.
#[doc = include_str!("python_links/compiler/load.md")]
pub fn load(
    bytes: &[u8],
    target: &Target,
    carriers: &[i64],
    options: &LoadOptions<'_>,
) -> Result<Scheduled, Error> {
    if carriers.is_empty() {
        return Err(Error::InvalidLoadInput("at least one carrier is required"));
    }
    if options.clock_ghz != target.clock_ghz() || options.qudit_count != carriers.len() as i64 {
        return Err(Error::InvalidLoadInput(
            "load options must match the target clock and number of placed carriers",
        ));
    }
    if carriers.iter().collect::<BTreeSet<_>>().len() != carriers.len() {
        return Err(Error::InvalidLoadInput("each carrier must be distinct"));
    }
    if carriers
        .iter()
        .any(|id| target.carrier_ids().binary_search(id).is_err())
    {
        return Err(Error::InvalidLoadInput(
            "a carrier is absent from the target",
        ));
    }
    let policy = match options.schedule {
        None => Schedule::default(),
        Some("asap") => Schedule::Asap,
        Some("alap") => Schedule::Alap,
        Some("rcp") => Schedule::Rcp,
        Some("alap_rcp") => Schedule::AlapRcp,
        Some(_) => return Err(Error::InvalidLoadInput("unknown schedule policy")),
    };
    let lines = target.native_control().line_availability(carriers);
    let read = ReadOptions {
        entry: Some(options.entry),
        definitions: Some(target.calibration_definitions()),
        lines: &lines,
    };
    let loaded = Module::read(bytes, &read)
        .and_then(|module| module.load_function(options))
        .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))?;
    let given = options.values.iter().copied().collect::<BTreeMap<_, _>>();
    let floats = loaded
        .loaded_arguments()?
        .into_iter()
        .map(|argument| {
            if argument.kind == LoadedArgumentKind::Waveform {
                return Err(Error::InvalidLoadInput(
                    "a retained waveform argument cannot be bound by this loader",
                ));
            }
            match given.get(argument.name.as_str()) {
                Some(LoadValue::Float(value)) if value.is_finite() => Ok(*value),
                Some(LoadValue::Integer(value)) => Ok(*value as f64),
                _ => Err(Error::InvalidLoadInput(
                    "a remaining argument requires a finite number",
                )),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let module = loaded.specialize_placed(
        &floats,
        &[],
        carriers,
        target.qudit_frequencies_hz(),
        target.readout_frequencies_hz(),
    )?;
    let used_links = options
        .link_ids
        .iter()
        .map(|&(_, id)| id)
        .collect::<Vec<_>>();
    module.apply_target(target, None, &used_links)?;
    let schedule = ScheduleOptions {
        policy: policy.as_str(),
        ..ScheduleOptions::for_target(target)
    };
    if options.schedule.is_some() {
        module.schedule(&schedule)?;
    } else if !used_links.is_empty() {
        module.run_passes(&["pulse-classical-check"])?;
    }
    module
        .run_passes(&["pulse-verify"])
        .map_err(|error| load_compilation_error(error, ErrorCode::Other))?;
    check_schedule(
        &module,
        schedule.readout_latency,
        TargetMemoryLimits::for_target(target).as_ref(),
    )?;
    let metrics = CompileMetrics {
        // A retained loop occupies one record followed by its body in this view.
        op_count: module.events(-1)?.root_events().len(),
        parameter_count: floats.len(),
    };
    Ok(Scheduled {
        module: Arc::new(module),
        metrics,
        schedule,
        clock_ghz: target.clock_ghz(),
        detectors: target.single_controller_detectors().map(Arc::new),
        link_names: link_names(target),
        cpu_only_model: target.cpu_only_model(),
    })
}

fn link_names(target: &Target) -> Arc<BTreeMap<i64, String>> {
    Arc::new(
        target.export_control_system()["links"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|link| Some((link["id"].as_i64()?, link["name"].as_str()?.to_owned())))
            .collect(),
    )
}

fn load_compilation_error(error: Error, code: ErrorCode) -> Error {
    match error {
        Error::Native(error)
            if matches!(
                error.kind(),
                ErrorKind::InvalidValue | ErrorKind::Compilation | ErrorKind::Internal
            ) =>
        {
            Error::Compilation { error, code }
        }
        error => error,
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
    schedule: ScheduleOptions<'static>,
    clock_ghz: f64,
    detectors: Option<Arc<BTreeMap<i64, i64>>>,
    link_names: Arc<BTreeMap<i64, String>>,
    cpu_only_model: Option<&'static str>,
    passes: Vec<&'static str>,
    parameters: Vec<ParameterInfo>,
    runtime_qudits: Option<RuntimeQudits>,
    metrics: CompileMetrics,
    check_program_limits: bool,
    memory_limits: Option<TargetMemoryLimits>,
    cache: Mutex<SpecializationCache>,
}

fn check_schedule(
    module: &Module,
    readout_latency: i64,
    limits: Option<&TargetMemoryLimits>,
) -> Result<(), Error> {
    module.check_program_limits(readout_latency)?;
    if let Some(limits) = limits {
        limits.check(module)?;
    }
    Ok(())
}

fn optimize_and_schedule(
    module: &Module,
    passes: &[&str],
    schedule: &ScheduleOptions<'_>,
    checks: bool,
    memory_limits: Option<&TargetMemoryLimits>,
) -> Result<(), Error> {
    if !passes.is_empty() {
        module.run_passes(passes)?;
    }
    module.schedule(schedule)?;
    if checks {
        check_schedule(module, schedule.readout_latency, memory_limits)?;
    }
    Ok(())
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
        name: Some(&kernel.name),
        parameters: &parameters,
        slot_count: kernel.slot_count,
        allow_definition_calls: kernel.has_definition_calls,
        ..BuildInputs::for_target(kernel.target, kernel.qudit_count)
    };
    let module = Module::from_packed(kernel.packed_words(), &inputs).map_err(|error| {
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
            .map(|(qudits, frequency)| {
                format!("{{qudits = {qudits:?}, frequency_hz = {frequency:?} : f64}}")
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
    let passes = options
        .passes
        .iter()
        .map(|pass| pass.as_str())
        .collect::<Vec<_>>();
    let runtime_qudits = (kernel.slot_count > 0).then(|| RuntimeQudits {
        count: kernel.slot_count as usize,
        carrier_ids: kernel.target.carrier_ids().to_vec(),
        drive_frequencies_hz: kernel.target.qudit_frequencies_hz().to_vec(),
        readout_frequencies_hz: kernel.target.readout_frequencies_hz().to_vec(),
    });
    let memory_limits = options
        .check_program_limits
        .then(|| TargetMemoryLimits::for_target(kernel.target))
        .flatten();
    if parameters.is_empty() && runtime_qudits.is_none() {
        optimize_and_schedule(
            &module,
            &passes,
            &schedule,
            options.check_program_limits,
            memory_limits.as_ref(),
        )?;
    }
    let metrics = CompileMetrics {
        op_count: kernel.op_count,
        parameter_count: parameters.len(),
    };
    Ok(CompiledKernel {
        source: Arc::new(module),
        schedule,
        clock_ghz: kernel.target.clock_ghz(),
        detectors: kernel.target.single_controller_detectors().map(Arc::new),
        link_names: link_names(kernel.target),
        cpu_only_model: kernel.target.cpu_only_model(),
        passes,
        parameters: kernel.parameters().to_vec(),
        runtime_qudits,
        metrics,
        check_program_limits: options.check_program_limits,
        memory_limits,
        cache: Mutex::default(),
    })
}

impl CompiledKernel {
    #[doc = include_str!("python_links/compiler/CompiledKernel/parameters.md")]
    pub fn parameters(&self) -> &[ParameterInfo] {
        &self.parameters
    }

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

    /// Drop cached schedules. Counters are cumulative, and previously returned
    /// schedules retain their native modules.
    pub fn cache_clear(&self) {
        self.specialization_cache().calls.clear();
    }

    fn specialization_cache(&self) -> MutexGuard<'_, SpecializationCache> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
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
    /// arguments and schedule the call. Repeated calls reuse the native module.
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
                metrics: self.metrics,
                schedule: self.schedule,
                clock_ghz: self.clock_ghz,
                detectors: self.detectors.clone(),
                link_names: Arc::clone(&self.link_names),
                cpu_only_model: self.cpu_only_model,
            });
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
        let mut cache = self.specialization_cache();
        let cached_index = cache.calls.iter().position(|(cached, _)| cached == &key);
        let module = if let Some(index) = cached_index {
            cache.hits = cache.hits.saturating_add(1);
            cache.calls.remove(index).expect("cached index in range").1
        } else {
            let specialized = match &self.runtime_qudits {
                Some(slots) => self.source.specialize_placed(
                    &floats,
                    &integers,
                    carriers,
                    &slots.drive_frequencies_hz,
                    &slots.readout_frequencies_hz,
                )?,
                None => self.source.specialize(&floats, &integers)?,
            };
            optimize_and_schedule(
                &specialized,
                &self.passes,
                &self.schedule,
                self.check_program_limits,
                self.memory_limits.as_ref(),
            )?;
            cache.misses = cache.misses.saturating_add(1);
            if cache.calls.len() == CACHE_CAPACITY {
                cache.calls.pop_back();
                cache.evictions = cache.evictions.saturating_add(1);
            }
            Arc::new(specialized)
        };
        cache.calls.push_front((key, Arc::clone(&module)));
        Ok(Scheduled {
            module,
            metrics: self.metrics,
            schedule: self.schedule,
            clock_ghz: self.clock_ghz,
            detectors: self.detectors.clone(),
            link_names: Arc::clone(&self.link_names),
            cpu_only_model: self.cpu_only_model,
        })
    }
}
