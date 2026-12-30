// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

use super::{
    Argument, ArgumentKey, CompileError, CompileMetrics, CompiledKernel, ProgramQudits, Schedule,
    ScheduleTarget, Scheduled, matches_call,
};
use crate::module::TargetControllerLimits;
use crate::{
    ClassicalFunction, ClassicalType, Error, ErrorCode, ErrorKind, IrLevel, LatencyMode,
    LoadOptions, LoadValue, LoadedArgument, LoadedArgumentKind, Module, NumericType, ParameterInfo,
    ReadOptions, ScheduleOptions, Target,
};

/// Load a Pulse MLIR entry on the target's physical carrier IDs, in qudit
/// argument order. The input can be assembly or bytecode known to the native
/// dialects. With no requested policy a timed entry uses its written times
/// before applying the target's line delays.
///
/// The clock and qudit count in the native load options must match the target
/// and placement. Supply the entry's named numeric and waveform arguments in
/// the load options. The loader folds lengths into the schedule and binds
/// remaining values by name. Pass waveform arguments with
/// [`LoadValue::WaveformSamples`], using one finite sample per cycle. Classical link IDs and declaration overrides can also be supplied
/// explicitly.
#[doc = include_str!("../python_links/compiler/load.md")]
pub fn load(
    bytes: &[u8],
    target: &Target,
    carriers: &[i64],
    options: &LoadOptions<'_>,
) -> Result<Scheduled, Error> {
    load_program(bytes, target, carriers, options, &[], BTreeMap::new())
}

/// Load an MLIR entry with typed overrides for named classical declarations.
///
/// Each override must match the compiled name, wire signature, latency mode
/// and submission policy. Its service latency replaces the MLIR's latency.
/// Explicit load options still provide link and dispatch-key routing. A
/// declaration made with [`classical::random_index`](crate::classical::random_index)
/// also restores the range for simulation, emulation, and controller export.
pub fn load_with_classical(
    bytes: &[u8],
    target: &Target,
    carriers: &[i64],
    options: &LoadOptions<'_>,
    classical: &[ClassicalFunction],
) -> Result<Scheduled, Error> {
    if classical.is_empty() {
        return load(bytes, target, carriers, options);
    }
    let mut latencies = options.latencies.to_vec();
    let mut named: BTreeSet<_> = latencies.iter().map(|&(name, _)| name).collect();
    let mut random_indices = BTreeMap::new();
    for function in classical {
        let name = function.name.as_str();
        if !named.insert(name) {
            return Err(Error::InvalidLoadInput(
                "a classical override was given twice",
            ));
        }
        let latency = [
            function.minimum_ns,
            function.nominal_ns,
            function.maximum_ns,
        ];
        latencies.push((name, latency));
        if let Some(count) = function.random_count {
            if !function.args.is_empty() || function.results.as_slice() != [ClassicalType::I64] {
                return Err(Error::InvalidLoadInput(
                    "a random index takes no arguments and returns one i64",
                ));
            }
            random_indices.insert(name.to_owned(), count);
        }
    }

    let options = LoadOptions {
        latencies: &latencies,
        ..*options
    };
    load_program(bytes, target, carriers, &options, classical, random_indices)
}

fn validate_classical_overrides(
    module: &Module,
    classical: &[ClassicalFunction],
) -> Result<(), Error> {
    let declarations = module.classical_declarations()?;
    let matches_signature = |stated: &[String], signature: &[ClassicalType]| {
        stated.len() == signature.len()
            && stated
                .iter()
                .zip(signature)
                .all(|(field, ty)| *field == ty.descriptor())
    };
    for given in classical {
        let stated = declarations
            .iter()
            .find(|entry| entry.name == given.name)
            .ok_or(Error::InvalidLoadInput(
                "the loaded program declares no classical function with this name",
            ))?;
        if !matches_signature(&stated.arguments, &given.args)
            || !matches_signature(&stated.results, &given.results)
        {
            return Err(Error::InvalidLoadInput(
                "the classical override has a different wire signature",
            ));
        }
        let mode = match given.mode {
            LatencyMode::Bounded => "bounded",
            LatencyMode::Timeout(_) => "timeout",
            LatencyMode::Blocking => "blocking",
        };
        let submit = if given.lazy_submit { "lazy" } else { "eager" };
        if stated.latency_mode != mode || stated.submission_policy != submit {
            return Err(Error::InvalidLoadInput(
                "the classical override has a different latency mode or submission policy",
            ));
        }
    }
    Ok(())
}

fn load_program(
    bytes: &[u8],
    target: &Target,
    carriers: &[i64],
    options: &LoadOptions<'_>,
    classical: &[ClassicalFunction],
    random_indices: BTreeMap<String, i64>,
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
        return Err(Error::DuplicateLoadCarrier);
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
    let lines = target.line_availability(carriers);
    let read = ReadOptions {
        entry: Some(options.entry),
        definitions: Some(target.calibration_definitions()),
        lines: &lines,
    };
    let parsed = Module::read(bytes, &read)
        .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))?;
    if !classical.is_empty() {
        validate_classical_overrides(&parsed, classical)?;
    }
    let schedule_target = ScheduleTarget::new(
        target,
        random_indices,
        Vec::new(),
        ProgramQudits::Allocated(Arc::from(carriers)),
        super::ScheduleProperties::default(),
        None,
        None,
    );
    let controller_limits = TargetControllerLimits::for_target(target).map(Box::new);
    let (mut program, bindings) = load_entry(
        &parsed,
        schedule_target,
        carriers,
        options,
        policy,
        controller_limits.as_deref(),
    )?;
    if !options.values.is_empty() || !target.calibration_definitions().is_empty() {
        let config = LoadConfig {
            entry: options.entry.to_owned(),
            policy,
            schedule: options.schedule.is_some(),
            copy_called_functions: options.copy_called_functions,
            latencies: options
                .latencies
                .iter()
                .map(|(name, value)| (name.to_string(), *value))
                .collect(),
            dispatch_keys: options
                .dispatch_keys
                .iter()
                .map(|(name, value)| (name.to_string(), *value))
                .collect(),
            link_ids: options.link_ids.to_vec(),
        };
        let source = ReadSource {
            target: target.clone(),
            carriers: carriers.to_vec(),
            available_lines: lines,
            config,
            controller_limits,
            recent_placement: Mutex::default(),
        };
        program.loaded = Some(Arc::new(LoadedRequest {
            source: Arc::new(source),
            parsed: Arc::new(ParsedLoad::new(parsed)),
            values: Arc::new(
                options
                    .values
                    .iter()
                    .map(|(name, value)| (Arc::from(*name), OwnedValue::from(*value)))
                    .collect(),
            ),
            definitions: BTreeMap::new(),
            bindings,
        }));
    }
    program.apply_instruction_limits()
}

fn load_entry(
    parsed: &Module,
    schedule_target: Arc<ScheduleTarget>,
    carriers: &[i64],
    options: &LoadOptions<'_>,
    policy: Schedule,
    controller_limits: Option<&TargetControllerLimits>,
) -> Result<(Scheduled, ArgumentBindings), Error> {
    let target = &schedule_target.target;
    let load_function = || {
        parsed
            .load_function(options)
            .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))
    };
    let loaded = load_function()?;
    let given = options.values.iter().copied().collect::<BTreeMap<_, _>>();
    let arguments = loaded.loaded_arguments()?;
    let inputs = argument_values(&arguments, |name| given.get(name).copied())?;
    let used_links = options
        .link_ids
        .iter()
        .map(|&(_, id)| id)
        .collect::<Vec<_>>();
    let schedule = ScheduleOptions {
        policy: policy.as_str(),
        ..ScheduleOptions::for_target(target)
    };
    let has_line_delays = target.native_control().has_line_delays();
    let keep_placed = !target.calibration_definitions().is_empty()
        && !options.copy_called_functions
        && !has_line_delays;
    let place_and_schedule = |module: Module| -> Result<(Module, Option<Module>), Error> {
        module.apply_target(target, None, &used_links)?;
        if options.schedule.is_some() {
            module.schedule_owned(&schedule, keep_placed)
        } else {
            Ok((module, None))
        }
    };
    let drive = target.qudit_frequencies_hz();
    let readout = target.readout_frequencies_hz();
    let scheduled = loaded
        .place_qudits_owned(carriers, drive, readout)
        .and_then(place_and_schedule);
    let (module, symbolic, placed) = if arguments.is_empty() {
        let (concrete, placed) = scheduled?;
        (concrete, None, placed)
    } else {
        match scheduled {
            Ok((symbolic, placed)) => (inputs.bind(&symbolic)?, Some(Arc::new(symbolic)), placed),
            Err(_) => {
                // A retained value may affect scheduling through a foreign call.
                // Retry with a fresh entry and bind it before scheduling.
                let module = load_function()?;
                let concrete = if inputs.waveforms.is_empty() {
                    module.specialize_placed(&inputs.numbers, &[], carriers, drive, readout)?
                } else {
                    inputs.bind(&module.place_qudits_owned(carriers, drive, readout)?)?
                };
                let (concrete, placed) = place_and_schedule(concrete)?;
                (concrete, None, placed)
            }
        }
    };
    verify_bound(
        &module,
        &schedule,
        target,
        options.schedule.is_none().then_some(options.link_ids),
        controller_limits,
    )?;
    let metrics = CompileMetrics {
        op_count: module.root_operation_count()?,
        parameter_count: inputs.numbers.len(),
    };
    Ok((
        Scheduled {
            module: Arc::new(module),
            prepared_source: None,
            carriers: None,
            metrics,
            schedule,
            clock_ghz: target.clock_ghz(),
            detectors: target.single_controller_detectors().map(Arc::new),
            cpu_only_model: target.cpu_only_model(),
            system_readout_crosstalk: target.system_readout_crosstalk(),
            shot_qudits: target
                .shot_hardware
                .as_ref()
                .filter(|hardware| hardware.has_relaxation())
                .map(|_| Arc::from(carriers)),
            loaded: None,
            binding_arguments: None,
            target: schedule_target,
        },
        ArgumentBindings {
            arguments: arguments.into(),
            symbolic,
            placed: placed.map(|module| PlacedCalls {
                module: Arc::new(module),
                definitions: BTreeMap::new(),
                op_count: metrics.op_count,
            }),
        },
    ))
}
struct LoadedInputs<'a> {
    numbers: Vec<f64>,
    waveforms: Vec<Option<&'a [f64]>>,
}

impl LoadedInputs<'_> {
    fn bind(&self, module: &Module) -> Result<Module, Error> {
        if self.waveforms.is_empty() {
            module.bind_values(&self.numbers)
        } else {
            module.bind_waveform_values(&self.numbers, &self.waveforms)
        }
    }
}

fn valid_waveform(samples: &[f64]) -> bool {
    !samples.is_empty() && samples.iter().all(|sample| sample.is_finite())
}

const INVALID_WAVEFORM: Error =
    Error::InvalidLoadInput("a waveform argument requires nonempty finite samples");

fn argument_values<'a>(
    arguments: &[LoadedArgument],
    find: impl Fn(&str) -> Option<LoadValue<'a>>,
) -> Result<LoadedInputs<'a>, Error> {
    let mut waveforms = Vec::new();
    let numbers = arguments
        .iter()
        .enumerate()
        .map(|(index, argument)| {
            if argument.kind == LoadedArgumentKind::Waveform {
                let Some(LoadValue::WaveformSamples(samples)) = find(&argument.name) else {
                    return Err(INVALID_WAVEFORM);
                };
                if !valid_waveform(samples) {
                    return Err(INVALID_WAVEFORM);
                }
                if waveforms.is_empty() {
                    waveforms.resize(arguments.len(), None);
                }
                waveforms[index] = Some(samples);
                return Ok(0.0);
            }
            match find(&argument.name) {
                Some(LoadValue::Float(value)) if value.is_finite() => Ok(value),
                Some(LoadValue::Integer(value)) => Ok(value as f64),
                _ => Err(Error::InvalidLoadInput(
                    "a remaining argument requires a finite number",
                )),
            }
        })
        .collect::<Result<_, _>>()?;
    Ok(LoadedInputs { numbers, waveforms })
}

fn verify_bound(
    module: &Module,
    schedule: &ScheduleOptions<'_>,
    target: &Target,
    as_written_links: Option<&[(i64, i64)]>,
    controller_limits: Option<&TargetControllerLimits>,
) -> Result<(), Error> {
    if as_written_links.is_some() {
        // The limits check accounts for line delays on a timed entry. Apply
        // them to the bound copy before verifying the played schedule.
        module.check_target_program_limits(schedule.readout_latency, target)?;
        if target.native_control().has_line_delays() {
            module
                .apply_loaded_line_delays(schedule.readout_latency)
                .map_err(|error| load_compilation_error(error, ErrorCode::Other))?;
        }
    }
    module
        .run_prepared_passes(&[c"pulse-verify"])
        .map_err(|error| load_compilation_error(error, ErrorCode::Other))?;
    match as_written_links {
        Some(links) if !links.is_empty() => module
            .run_passes(&["pulse-classical-check"])
            .map_err(|error| load_compilation_error(error, ErrorCode::Timing))?,
        None => module.check_target_program_limits(schedule.readout_latency, target)?,
        _ => {}
    }
    if let Some(limits) = controller_limits {
        limits.check(module)?;
    }
    Ok(())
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

#[derive(Clone, Debug, PartialEq)]
enum OwnedValue {
    Float(f64),
    Integer(i64),
    WaveformSamples(Vec<f64>),
}

impl From<LoadValue<'_>> for OwnedValue {
    fn from(value: LoadValue<'_>) -> Self {
        match value {
            LoadValue::Float(value) => Self::Float(value),
            LoadValue::Integer(value) => Self::Integer(value),
            LoadValue::WaveformSamples(value) => Self::WaveformSamples(value.to_vec()),
        }
    }
}

impl OwnedValue {
    fn as_load_value(&self) -> LoadValue<'_> {
        match self {
            Self::Float(value) => LoadValue::Float(*value),
            Self::Integer(value) => LoadValue::Integer(*value),
            Self::WaveformSamples(value) => LoadValue::WaveformSamples(value),
        }
    }
}

#[derive(Debug)]
struct LoadConfig {
    entry: String,
    policy: Schedule,
    schedule: bool,
    copy_called_functions: bool,
    latencies: Vec<(String, [f64; 3])>,
    dispatch_keys: Vec<(String, i64)>,
    link_ids: Vec<(i64, i64)>,
}

#[derive(Debug)]
struct ReadSource {
    target: Target,
    carriers: Vec<i64>,
    available_lines: Vec<(bool, bool)>,
    config: LoadConfig,
    controller_limits: Option<Box<TargetControllerLimits>>,
    recent_placement: Mutex<Option<Arc<RecentPlacement>>>,
}

#[derive(Clone, Debug)]
struct PlacedCalls {
    module: Arc<Module>,
    definitions: BTreeMap<String, String>,
    op_count: usize,
}

impl PlacedCalls {
    fn swap(&self, replacement: &LoadedRequest) -> Result<Option<Module>, Error> {
        let proposed = &replacement.definitions;
        let base = replacement.source.target.calibration_definitions();
        let names = proposed
            .keys()
            .chain(
                self.definitions
                    .keys()
                    .filter(|name| !proposed.contains_key(*name)),
            )
            .filter(|name| {
                let before = self.definitions.get(*name).or_else(|| base.get(*name));
                let after = proposed.get(*name).or_else(|| base.get(*name));
                before != after
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        self.module.swap_placed(&replacement.parsed.module, &names)
    }
}

type LoadedValues = Arc<BTreeMap<Arc<str>, OwnedValue>>;

#[derive(Debug)]
struct RecentPlacement {
    placed: PlacedCalls,
    values: LoadedValues,
    arguments: Arc<[LoadedArgument]>,
    symbolic: bool,
}

#[derive(Clone, Debug)]
struct ArgumentBindings {
    arguments: Arc<[LoadedArgument]>,
    symbolic: Option<Arc<Module>>,
    placed: Option<PlacedCalls>,
}

#[derive(Debug)]
struct ParsedLoad {
    module: Module,
    calibrations: OnceLock<Vec<String>>,
}

impl ParsedLoad {
    fn new(module: Module) -> Self {
        Self {
            module,
            calibrations: OnceLock::new(),
        }
    }

    fn held_calibrations(&self) -> Result<&[String], Error> {
        if let Some(names) = self.calibrations.get() {
            return Ok(names);
        }
        let mut names = self.module.held_calls()?;
        names.retain_mut(|name| {
            let Some((base, suffix)) = name.rsplit_once('.') else {
                return false;
            };
            if suffix.len() != 8 || !suffix.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return false;
            }
            let base_len = base.len();
            name.truncate(base_len);
            true
        });
        names.sort_unstable();
        names.dedup();
        Ok(self.calibrations.get_or_init(|| names))
    }
}

#[derive(Clone, Debug)]
pub(super) struct LoadedRequest {
    source: Arc<ReadSource>,
    parsed: Arc<ParsedLoad>,
    values: LoadedValues,
    definitions: BTreeMap<String, String>,
    bindings: ArgumentBindings,
}

impl LoadedRequest {
    fn reload(mut self, target: Arc<ScheduleTarget>) -> Result<Scheduled, Error> {
        let source = &self.source;
        let config = &source.config;
        let values = self
            .values
            .iter()
            .map(|(name, value)| (name.as_ref(), value.as_load_value()))
            .collect::<Vec<_>>();
        let latencies = config
            .latencies
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect::<Vec<_>>();
        let dispatch_keys = config
            .dispatch_keys
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect::<Vec<_>>();
        let options = LoadOptions {
            schedule: config.schedule.then(|| config.policy.as_str()),
            copy_called_functions: config.copy_called_functions,
            values: &values,
            latencies: &latencies,
            dispatch_keys: &dispatch_keys,
            link_ids: &config.link_ids,
            ..LoadOptions::new(
                &config.entry,
                source.target.clock_ghz(),
                source.carriers.len() as i64,
            )
        };
        let (mut program, bindings) = load_entry(
            &self.parsed.module,
            target,
            &source.carriers,
            &options,
            config.policy,
            source.controller_limits.as_deref(),
        )?;
        self.bindings = bindings;
        if let Some(placed) = &mut self.bindings.placed {
            placed.definitions.clone_from(&self.definitions);
        }
        program.loaded = Some(Arc::new(self));
        program.apply_instruction_limits()
    }
}

/// The reusable program from which a concrete scheduled call was made.
#[derive(Clone, Copy, Debug)]
pub struct GenericSchedule<'a> {
    program: &'a Scheduled,
}

impl std::fmt::Display for GenericSchedule<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.program.write_display(f, &self.parameters())
    }
}

impl GenericSchedule<'_> {
    fn source(&self) -> &Module {
        if let Some(kernel) = self.program.generic_compiled_state() {
            &kernel.source
        } else if let Some(loaded) = &self.program.loaded
            && !loaded.bindings.arguments.is_empty()
        {
            loaded
                .bindings
                .symbolic
                .as_deref()
                .unwrap_or(&loaded.parsed.module)
        } else {
            &self.program.module
        }
    }

    /// Names of the values accepted by [`Self::bind`], in argument order.
    /// Values folded by the assembly loader are available through
    /// [`Scheduled::rebind`] instead.
    pub fn parameters(&self) -> Vec<&str> {
        if let Some(kernel) = self.program.generic_compiled_state() {
            kernel
                .parameters
                .iter()
                .map(|parameter| parameter.name.as_ref())
                .collect()
        } else if let Some(loaded) = &self.program.loaded {
            loaded
                .bindings
                .arguments
                .iter()
                .map(|argument| argument.name.as_str())
                .collect()
        } else {
            Vec::new()
        }
    }

    /// Print the Pulse IR with the retained arguments still symbolic.
    pub fn mlir(&self) -> Result<String, Error> {
        self.source().print(IrLevel::Pulse)
    }

    /// Whether the generic source can be scheduled before binding. A compiled
    /// source is checked on a copy so future bindings retain their own timing.
    pub fn scheduled(&self) -> Result<bool, Error> {
        if let Some(kernel) = self.program.generic_compiled_state() {
            return Ok(kernel.schedule_symbolic_source()?.is_some());
        }
        Ok(self.source().scheduled_duration_cycles()?.is_some())
    }

    /// The timing checks shared by calls bound from this source.
    pub fn waits(&self) -> Option<super::WaitRequirements> {
        self.program.waits()
    }

    /// Bind one value per parameter. Runtime qudit placements and loaded
    /// fixed values are retained from the original call.
    #[doc = include_str!("../python_links/GenericSchedule/bind.md")]
    pub fn bind(&self, values: &[LoadValue<'_>]) -> Result<Scheduled, Error> {
        let names = self.parameters();
        if names.len() != values.len() {
            return Err(bind_count_error(&names, values.len()));
        }
        if let Some(kernel) = self.program.generic_compiled_state() {
            let arguments = kernel
                .parameters
                .iter()
                .zip(values)
                .map(|(parameter, &value)| numeric_argument(parameter, value))
                .collect::<Result<Vec<_>, _>>()?;
            self.program.bind_compiled(kernel, &arguments)
        } else {
            self.program.rebind(
                &names
                    .into_iter()
                    .zip(values.iter().copied())
                    .collect::<Vec<_>>(),
            )
        }
    }
}

fn numeric_argument(parameter: &ParameterInfo, value: LoadValue<'_>) -> Result<Argument, Error> {
    match (parameter.dtype, value) {
        (_, LoadValue::Float(value)) if !value.is_finite() => Err(Error::InvalidRebindInput(
            format!("the value of {:?} must be finite", parameter.name,),
        )),
        (NumericType::F64, LoadValue::Float(value)) => Ok(Argument::Float(value)),
        (NumericType::F64, LoadValue::Integer(value)) => Ok(Argument::Float(value as f64)),
        (NumericType::I64, LoadValue::Integer(value)) => Ok(Argument::Integer(value)),
        _ => Err(Error::InvalidRebindType(format!(
            "the value of {:?} must have type {}",
            parameter.name,
            parameter.dtype.name(),
        ))),
    }
}

fn bind_count_error(names: &[&str], found: usize) -> Error {
    Error::InvalidRebindType(format!(
        "bind got {found} values for {} parameters ({})",
        names.len(),
        names.join(", "),
    ))
}

impl Scheduled {
    fn generic_compiled_state(&self) -> Option<&Arc<super::CompiledState>> {
        self.target.compiled_source.as_ref()
    }

    /// Return the program that shares this call's schedule and parameter names.
    #[doc = include_str!("../python_links/Scheduled/generic.md")]
    pub fn generic(&self) -> GenericSchedule<'_> {
        GenericSchedule { program: self }
    }

    /// This call already has concrete values. Binding an empty list keeps it.
    /// Use [`Self::generic`] to supply new values in parameter order.
    pub fn bind(&self, values: &[LoadValue<'_>]) -> Result<Self, Error> {
        if !values.is_empty() {
            return Err(bind_count_error(&[], values.len()));
        }
        Ok(self.clone())
    }

    /// Return a program with new values for its named arguments.
    ///
    /// A compiled call can rebind scalar parameters and individual fixed-size
    /// float array elements such as `amps[0]` without recording its kernel
    /// again. A compiled call bound to runtime qudits, checked with a specific
    /// backend or controller cost summary, or modified by idle replacement must
    /// be lowered again through its original entry point.
    /// A loaded program can replace waveform samples at the same length
    /// without rescheduling. Changing a value that sets the schedule, such
    /// as a waveform's length, requires a scheduling policy.
    #[doc = include_str!("../python_links/Scheduled/rebind.md")]
    pub fn rebind(&self, values: &[(&str, LoadValue<'_>)]) -> Result<Self, Error> {
        if values.is_empty() {
            return Ok(self.clone());
        }
        if let Some((kernel, arguments)) = self
            .generic_compiled_state()
            .zip(self.binding_arguments.as_ref())
        {
            return self.rebind_compiled(kernel, &arguments.0, values);
        }
        let original = self.loaded.as_ref().ok_or(Error::InvalidLoadInput(
            "rebind requires a loaded program or a compiled scalar call",
        ))?;
        let mut updated = (**original).clone();
        let mut seen = BTreeSet::new();
        let mut changes_schedule = false;
        let mut changed_value = false;
        let updated_values = Arc::make_mut(&mut updated.values);
        for &(name, value) in values {
            if values.len() > 1 && !seen.insert(name) {
                return Err(Error::InvalidLoadInput("a rebind value was given twice"));
            }
            let old = updated_values.get_mut(name).ok_or(Error::InvalidLoadInput(
                "rebind name is not an argument of the loaded program",
            ))?;
            if let LoadValue::WaveformSamples(samples) = value
                && !valid_waveform(samples)
            {
                return Err(INVALID_WAVEFORM);
            }
            let value = OwnedValue::from(value);
            if *old == value {
                continue;
            }
            let changes_waveform_length = matches!(
                (&*old, &value),
                (OwnedValue::WaveformSamples(before), OwnedValue::WaveformSamples(after))
                    if before.len() != after.len()
            );
            if changes_waveform_length
                || !updated
                    .bindings
                    .arguments
                    .iter()
                    .any(|argument| argument.name == name)
            {
                changes_schedule = true;
                if !updated.source.config.schedule {
                    return Err(Error::InvalidLoadInput(
                        "changing a schedule value requires a load with a scheduling policy",
                    ));
                }
            }
            *old = value;
            changed_value = true;
        }
        if !changed_value && original.values == updated.values {
            return Ok(self.clone());
        }
        if !changes_schedule && let Some(symbolic) = &updated.bindings.symbolic {
            let inputs = argument_values(&updated.bindings.arguments, |name| {
                updated.values.get(name).map(OwnedValue::as_load_value)
            })?;
            let concrete = inputs.bind(symbolic)?;
            let source = &updated.source;
            verify_bound(
                &concrete,
                &self.schedule,
                &source.target,
                (!source.config.schedule).then_some(source.config.link_ids.as_slice()),
                source.controller_limits.as_deref(),
            )?;
            let mut rebound = self.clone();
            rebound.module = Arc::new(concrete);
            rebound.loaded = Some(Arc::new(updated));
            return rebound.apply_instruction_limits();
        }
        updated.reload(Arc::clone(&self.target))
    }

    fn rebind_compiled(
        &self,
        kernel: &Arc<super::CompiledState>,
        stored: &[ArgumentKey],
        values: &[(&str, LoadValue<'_>)],
    ) -> Result<Self, Error> {
        let mut arguments: Vec<_> = stored
            .iter()
            .map(|stored| match *stored {
                ArgumentKey::Float(bits) => Argument::Float(f64::from_bits(bits)),
                ArgumentKey::Integer(value) => Argument::Integer(value),
                ArgumentKey::Carrier(_) => unreachable!("a scalar binding has no carriers"),
            })
            .collect();
        let mut seen = BTreeSet::new();
        for &(name, value) in values {
            if !seen.insert(name) {
                return Err(Error::InvalidRebindInput(format!(
                    "a value for {name:?} was given twice"
                )));
            }
            let mut matches = kernel
                .parameters
                .iter()
                .enumerate()
                .filter(|(_, parameter)| parameter.name.as_ref() == name);
            let Some((index, parameter)) = matches.next() else {
                return Err(Error::InvalidRebindInput(format!(
                    "the program has no value named {name:?}"
                )));
            };
            if matches.next().is_some() {
                return Err(Error::InvalidRebindInput(format!(
                    "the program has more than one value named {name:?}"
                )));
            }
            arguments[index] = numeric_argument(parameter, value)?;
        }
        if matches_call(stored, &arguments, &[]) {
            return Ok(self.clone());
        }
        self.bind_compiled(kernel, &arguments)
    }

    fn bind_compiled(
        &self,
        kernel: &Arc<super::CompiledState>,
        arguments: &[Argument],
    ) -> Result<Self, Error> {
        let compiled = CompiledKernel {
            state: Arc::clone(kernel),
            metrics: self.metrics,
            call_target: self.binding_target(),
        };
        let rebind_error = |error| match error {
            CompileError::Native { error, .. } => error,
            _ => Error::InvalidRebindInput(error.to_string()),
        };
        if let Some((cuts, shot)) = self.explicit_program_cuts() {
            let rebound = compiled
                .lower_placed_unchecked(arguments, self.carriers())
                .map_err(rebind_error)?;
            return rebound.rebuild_explicit_program_cuts(
                cuts,
                shot,
                kernel.check_instruction_limits,
            );
        }
        compiled
            .lower_placed(arguments, self.carriers())
            .map_err(rebind_error)
    }

    /// Reload with replacements for definitions invoked by the loaded program.
    #[doc = include_str!("../python_links/Scheduled/rebind_definitions.md")]
    pub fn rebind_definitions(&self, definitions: &[(&str, &str)]) -> Result<Self, Error> {
        if definitions.is_empty() {
            return Ok(self.clone());
        }
        let original = self.loaded.as_ref().ok_or(Error::InvalidLoadInput(
            "rebind_definitions requires a loaded program with calibration calls",
        ))?;
        let source = &original.source;
        if !source.config.schedule {
            return Err(Error::InvalidLoadInput(
                "rebind_definitions requires a load with a scheduling policy",
            ));
        }
        let mut seen = BTreeSet::new();
        let called = original.parsed.held_calibrations()?;
        let mut changed = BTreeMap::new();
        let base = source.target.calibration_definitions();
        for &(name, definition) in definitions {
            if definitions.len() > 1 && !seen.insert(name) {
                return Err(Error::InvalidLoadInput(
                    "a replacement definition was given twice",
                ));
            }
            let Some(default) = base.get(name).filter(|_| {
                called
                    .binary_search_by(|callee| callee.as_str().cmp(name))
                    .is_ok()
            }) else {
                return Err(Error::InvalidLoadInput(
                    "the loaded program calls no calibration definition with this name",
                ));
            };
            let current = original.definitions.get(name).unwrap_or(default);
            if current != definition {
                changed.insert(name.to_owned(), definition.to_owned());
            }
        }
        if changed.is_empty() {
            return Ok(self.clone());
        }
        let read = ReadOptions {
            entry: Some(&source.config.entry),
            definitions: Some(&changed),
            lines: &source.available_lines,
        };
        let swapped = original
            .parsed
            .module
            .swap_definitions(&read, source.target.clock_ghz())
            .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))?;
        let mut updated = (**original).clone();
        if updated.definitions.is_empty() {
            updated.definitions = changed;
        } else {
            updated.definitions.extend(changed);
        }
        updated.parsed = Arc::new(ParsedLoad::new(swapped));

        if let Some(placed) = &original.bindings.placed {
            let mut swapped = placed.swap(&updated)?;
            let mut op_count = placed.op_count;
            if swapped.is_none() {
                // Sibling replacements share one recent placement for identical
                // load values. Native code still compares every changed callee.
                let recent = source
                    .recent_placement
                    .lock()
                    .ok()
                    .and_then(|slot| slot.clone());
                if let Some(recent) = recent
                    && !Arc::ptr_eq(&recent.placed.module, &placed.module)
                    && Arc::ptr_eq(&recent.values, &updated.values)
                    && recent.arguments == original.bindings.arguments
                    && recent.symbolic == original.bindings.symbolic.is_some()
                {
                    swapped = recent.placed.swap(&updated)?;
                    if swapped.is_some() {
                        op_count = recent.placed.op_count;
                        updated.bindings.placed = Some(recent.placed.clone());
                    }
                }
            }
            if let Some(module) = swapped {
                let concrete = if original.bindings.symbolic.is_some() {
                    let inputs = argument_values(&updated.bindings.arguments, |name| {
                        updated.values.get(name).map(OwnedValue::as_load_value)
                    })?;
                    let concrete = inputs.bind(&module)?;
                    updated.bindings.symbolic = Some(Arc::new(module));
                    concrete
                } else {
                    module
                };
                verify_bound(
                    &concrete,
                    &self.schedule,
                    &source.target,
                    None,
                    source.controller_limits.as_deref(),
                )?;
                let mut rebound = self.clone();
                // The placed swap compares timed operations and their operands
                // before using the retained schedule.
                rebound.metrics.op_count = op_count;
                rebound.module = Arc::new(concrete);
                rebound.loaded = Some(Arc::new(updated));
                return rebound.apply_instruction_limits();
            }
        }
        let rebound = updated.reload(Arc::clone(&self.target))?;
        if let Some(loaded) = &rebound.loaded
            && let Some(placed) = &loaded.bindings.placed
        {
            let recent = Arc::new(RecentPlacement {
                placed: placed.clone(),
                values: Arc::clone(&loaded.values),
                arguments: Arc::clone(&loaded.bindings.arguments),
                symbolic: loaded.bindings.symbolic.is_some(),
            });
            if let Ok(mut slot) = source.recent_placement.lock() {
                let previous = slot.replace(recent);
                drop(slot);
                drop(previous);
            }
        }
        Ok(rebound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibration_program() -> (Target, Scheduled) {
        let target = Target::from_json(include_str!(
            "../../../cudaq-pulse-bench/fixtures/load_calls_asap_target.json"
        ))
        .unwrap();
        let source = include_bytes!("../../../cudaq-pulse-bench/fixtures/load_calls.mlir");
        let values = [
            ("x_length", LoadValue::Integer(40)),
            ("x_amplitude", LoadValue::Float(0.25)),
            ("cx_amplitude", LoadValue::Float(0.2)),
            ("readout_amplitude", LoadValue::Float(0.1)),
        ];
        let options = LoadOptions {
            schedule: Some("asap"),
            values: &values,
            ..LoadOptions::new("shot", target.clock_ghz(), 4)
        };
        let original = load(source, &target, &[0, 1, 2, 3], &options).unwrap();
        (target, original)
    }

    #[test]
    fn numeric_rebind_reuses_the_placed_symbolic_module() {
        let (_, original) = calibration_program();
        let rebound = original
            .rebind(&[("x_amplitude", LoadValue::Float(0.375))])
            .unwrap();
        let symbolic = |program: &Scheduled| {
            Arc::clone(
                program
                    .loaded
                    .as_ref()
                    .unwrap()
                    .bindings
                    .symbolic
                    .as_ref()
                    .unwrap(),
            )
        };
        assert!(Arc::ptr_eq(&symbolic(&original), &symbolic(&rebound)));
        assert_eq!(original.events(10).unwrap(), rebound.events(10).unwrap());
    }

    #[test]
    fn definition_rebind_keeps_call_placement_only_for_matching_timing() {
        fn placement(program: &Scheduled) -> &Arc<Module> {
            &program
                .loaded
                .as_ref()
                .unwrap()
                .bindings
                .placed
                .as_ref()
                .unwrap()
                .module
        }

        let (target, original) = calibration_program();
        let definition = &target.calibration_definitions()["cx"];
        let same = definition.replace("arith.constant 0.0 : f64", "arith.constant 0.125 : f64");
        let rebound = original.rebind_definitions(&[("cx", &same)]).unwrap();
        assert!(Arc::ptr_eq(placement(&original), placement(&rebound)));
        assert_eq!(original.events(100).unwrap(), rebound.events(100).unwrap());
        assert_eq!(
            rebound.metrics().op_count,
            rebound.module.root_operation_count().unwrap()
        );

        let export = crate::export::ExportOptions::new("perf-gate", &target);
        let reverted = rebound.rebind_definitions(&[("cx", definition)]).unwrap();
        assert_eq!(
            original.export_v2(&export).unwrap(),
            reverted.export_v2(&export).unwrap()
        );
        assert!(!Arc::ptr_eq(
            &original.loaded.as_ref().unwrap().parsed,
            &rebound.loaded.as_ref().unwrap().parsed,
        ));

        let (before, drives) = definition.split_once("    %dc1, %tc1 = ").unwrap();
        let (control, drive) = drives.split_once("    %du1, %tu1 = ").unwrap();
        let (drive, after) = drive.split_once("    %e:2 = ").unwrap();
        let reordered =
            format!("{before}    %du1, %tu1 = {drive}    %dc1, %tc1 = {control}    %e:2 = {after}");
        let rescheduled = original.rebind_definitions(&[("cx", &reordered)]).unwrap();
        assert!(!Arc::ptr_eq(placement(&original), placement(&rescheduled)));
        assert_eq!(
            original.duration_cycles().unwrap(),
            rescheduled.duration_cycles().unwrap()
        );

        let longer = same.replace("96 : i64", "104 : i64");
        let rescheduled = rebound.rebind_definitions(&[("cx", &longer)]).unwrap();
        assert!(!Arc::ptr_eq(placement(&rebound), placement(&rescheduled)));
        assert_eq!(rescheduled.duration_cycles().unwrap(), 1160);
        assert_eq!(rebound.duration_cycles().unwrap(), 1088);
    }

    #[test]
    fn sibling_definition_rebind_reuses_compatible_placement() {
        let (target, original) = calibration_program();
        let definitions = target.calibration_definitions();
        let longer = definitions["cx"].replace("96 : i64", "104 : i64");
        let other_amplitude =
            longer.replace("arith.constant 0.0 : f64", "arith.constant 0.125 : f64");
        let readout = definitions["mz"].replace(
            "    %w = pulse.square %n, %amp, %zero",
            "    %gain = arith.constant 0.5 : f64\n    %scaled = arith.mulf %amp, %gain : f64\n    %w = pulse.square %n, %scaled, %zero",
        );
        let first = original
            .rebind_definitions(&[("cx", &longer), ("mz", &readout)])
            .unwrap();
        let sibling = original
            .rebind_definitions(&[("cx", &other_amplitude)])
            .unwrap();
        let placed = |program: &Scheduled| {
            Arc::clone(
                &program
                    .loaded
                    .as_ref()
                    .unwrap()
                    .bindings
                    .placed
                    .as_ref()
                    .unwrap()
                    .module,
            )
        };
        assert!(Arc::ptr_eq(&placed(&first), &placed(&sibling)));

        let (_, independent) = calibration_program();
        let fresh = independent
            .rebind_definitions(&[("cx", &other_amplitude)])
            .unwrap();
        let export = crate::export::ExportOptions::new("rebind-check", &target);
        assert_eq!(
            fresh.export_v2(&export).unwrap(),
            sibling.export_v2(&export).unwrap()
        );
        assert_eq!(fresh.metrics().op_count, sibling.metrics().op_count);
        assert_eq!(
            sibling.metrics().op_count,
            sibling.module.root_operation_count().unwrap()
        );
    }
}
