// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::{CompileMetrics, Schedule, ScheduleTarget, Scheduled};
use crate::module::TargetControllerLimits;
use crate::{
    ClassicalFunction, ClassicalType, Error, ErrorCode, ErrorKind, LatencyMode, LoadOptions,
    LoadValue, LoadedArgument, LoadedArgumentKind, Module, ReadOptions, ScheduleOptions, Target,
};

/// Load a Pulse MLIR entry on the target's physical carrier IDs, in qudit
/// argument order. The input can be assembly or bytecode known to the native
/// dialects. With no requested policy a timed entry uses its written times
/// before applying the target's line delays.
///
/// The clock and qudit count in the native load options must match the target
/// and placement. Supply the entry's named numeric arguments in the load
/// options. The loader folds lengths into the schedule and binds remaining
/// floating-point values by name. Classical link IDs and declaration
/// overrides can also be supplied explicitly.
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
    let schedule_target = ScheduleTarget::new(target, random_indices);
    let (mut program, bindings) = load_entry(&parsed, schedule_target, carriers, options, policy)?;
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
            config,
        };
        program.loaded = Some(Arc::new(LoadedRequest {
            source: Arc::new(source),
            parsed: Arc::new(parsed),
            values: options
                .values
                .iter()
                .map(|(name, value)| (name.to_string(), OwnedValue::from(*value)))
                .collect(),
            definitions: BTreeMap::new(),
            bindings,
        }));
    }
    Ok(program)
}

fn load_entry(
    parsed: &Module,
    schedule_target: Arc<ScheduleTarget>,
    carriers: &[i64],
    options: &LoadOptions<'_>,
    policy: Schedule,
) -> Result<(Scheduled, ArgumentBindings), Error> {
    let target = &schedule_target.target;
    let loaded = parsed
        .load_function(options)
        .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))?;
    let given = options.values.iter().copied().collect::<BTreeMap<_, _>>();
    let arguments = loaded.loaded_arguments()?;
    let floats = argument_values(&arguments, |name| given.get(name).copied())?;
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
    let place_and_schedule = |module: &Module| -> Result<Option<Module>, Error> {
        module.apply_target(target, None, &used_links)?;
        if options.schedule.is_some() {
            if keep_placed {
                return module.schedule_with_placed(&schedule);
            }
            module.schedule(&schedule)?;
        }
        Ok(None)
    };
    let drive = target.qudit_frequencies_hz();
    let readout = target.readout_frequencies_hz();
    let scheduled = if arguments.is_empty() {
        None
    } else {
        // Some retained values in a foreign call may still affect scheduling.
        // Keep the concrete placement path for modules that need their values
        // before the schedule passes can run.
        loaded
            .place_qudits(carriers, drive, readout)
            .and_then(|symbolic| {
                let placed = place_and_schedule(&symbolic)?;
                Ok((symbolic, placed))
            })
            .ok()
    };
    let (module, symbolic, placed) = if let Some((symbolic, placed)) = scheduled {
        (
            symbolic.bind_values(&floats)?,
            Some(Arc::new(symbolic)),
            placed,
        )
    } else {
        let concrete = if arguments.is_empty() {
            loaded.place_qudits(carriers, drive, readout)?
        } else {
            loaded.specialize_placed(&floats, &[], carriers, drive, readout)?
        };
        let placed = place_and_schedule(&concrete)?;
        (concrete, None, placed)
    };
    verify_bound(
        &module,
        &schedule,
        target,
        options.schedule.is_none().then_some(options.link_ids),
    )?;
    let metrics = CompileMetrics {
        op_count: module.events(-1)?.root_operation_count(),
        parameter_count: floats.len(),
    };
    Ok((
        Scheduled {
            module: Arc::new(module),
            callback_source: None,
            metrics,
            schedule,
            clock_ghz: target.clock_ghz(),
            detectors: target.single_controller_detectors().map(Arc::new),
            cpu_only_model: target.cpu_only_model(),
            system_readout_crosstalk: target.system_readout_crosstalk(),
            acquisition_timing: target.acquisition_timing.clone(),
            shot_hardware: target.shot_hardware.clone(),
            shot_qudits: target
                .shot_hardware
                .as_ref()
                .filter(|hardware| hardware.has_relaxation())
                .map(|_| Arc::from(carriers)),
            loaded: None,
            target: schedule_target,
        },
        ArgumentBindings {
            arguments: arguments.into(),
            symbolic,
            placed: placed.map(|module| PlacedCalls {
                module: Arc::new(module),
                definitions: BTreeMap::new(),
            }),
        },
    ))
}
fn argument_values<'a>(
    arguments: &[LoadedArgument],
    find: impl Fn(&str) -> Option<LoadValue<'a>>,
) -> Result<Vec<f64>, Error> {
    arguments
        .iter()
        .map(|argument| {
            if argument.kind == LoadedArgumentKind::Waveform {
                return Err(Error::InvalidLoadInput(
                    "a retained waveform argument cannot be bound by this loader",
                ));
            }
            match find(&argument.name) {
                Some(LoadValue::Float(value)) if value.is_finite() => Ok(value),
                Some(LoadValue::Integer(value)) => Ok(value as f64),
                _ => Err(Error::InvalidLoadInput(
                    "a remaining argument requires a finite number",
                )),
            }
        })
        .collect()
}

fn verify_bound(
    module: &Module,
    schedule: &ScheduleOptions<'_>,
    target: &Target,
    as_written_links: Option<&[(i64, i64)]>,
) -> Result<(), Error> {
    if as_written_links.is_some() {
        // The limits check accounts for line delays on a timed entry. Apply
        // them to the bound copy before verifying the played schedule.
        module.check_program_limits(schedule.readout_latency)?;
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
        None => module.check_program_limits(schedule.readout_latency)?,
        _ => {}
    }
    if let Some(limits) = TargetControllerLimits::for_target(target) {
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
    config: LoadConfig,
}

#[derive(Clone, Debug)]
struct PlacedCalls {
    module: Arc<Module>,
    definitions: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
struct ArgumentBindings {
    arguments: Arc<[LoadedArgument]>,
    symbolic: Option<Arc<Module>>,
    placed: Option<PlacedCalls>,
}

#[derive(Clone, Debug)]
pub(super) struct LoadedRequest {
    source: Arc<ReadSource>,
    parsed: Arc<Module>,
    values: BTreeMap<String, OwnedValue>,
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
            .map(|(name, value)| (name.as_str(), value.as_load_value()))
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
            &self.parsed,
            target,
            &source.carriers,
            &options,
            config.policy,
        )?;
        self.bindings = bindings;
        if let Some(placed) = &mut self.bindings.placed {
            placed.definitions.clone_from(&self.definitions);
        }
        program.loaded = Some(Arc::new(self));
        Ok(program)
    }
}

impl Scheduled {
    /// Return a loaded program with new values for its named arguments.
    ///
    /// A change to a value folded into the schedule requires a scheduling policy.
    pub fn rebind(&self, values: &[(&str, LoadValue<'_>)]) -> Result<Self, Error> {
        if values.is_empty() {
            return Ok(self.clone());
        }
        let original = self.loaded.as_ref().ok_or(Error::InvalidLoadInput(
            "rebind requires a program loaded with named values",
        ))?;
        let mut updated = (**original).clone();
        let mut seen = BTreeSet::new();
        let mut changes_schedule = false;
        let mut changed_value = false;
        for &(name, value) in values {
            if values.len() > 1 && !seen.insert(name) {
                return Err(Error::InvalidLoadInput("a rebind value was given twice"));
            }
            let old = updated.values.get_mut(name).ok_or(Error::InvalidLoadInput(
                "rebind name is not an argument of the loaded program",
            ))?;
            let value = OwnedValue::from(value);
            if *old == value {
                continue;
            }
            if !updated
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
        if !changes_schedule {
            if let Some(symbolic) = &updated.bindings.symbolic {
                let floats = argument_values(&updated.bindings.arguments, |name| {
                    updated.values.get(name).map(OwnedValue::as_load_value)
                })?;
                let concrete = symbolic.bind_values(&floats)?;
                let source = &updated.source;
                verify_bound(
                    &concrete,
                    &self.schedule,
                    &source.target,
                    (!source.config.schedule).then_some(source.config.link_ids.as_slice()),
                )?;
                let mut rebound = self.clone();
                rebound.module = Arc::new(concrete);
                rebound.loaded = Some(Arc::new(updated));
                return Ok(rebound);
            }
        }
        updated.reload(Arc::clone(&self.target))
    }

    /// Reload with replacements for definitions invoked by the loaded program.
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
        let mut updated = (**original).clone();
        let mut seen = BTreeSet::new();
        let called = original.parsed.held_calls()?;
        let mut changed = BTreeMap::new();
        let base = source.target.calibration_definitions();
        for &(name, definition) in definitions {
            if !seen.insert(name) {
                return Err(Error::InvalidLoadInput(
                    "a replacement definition was given twice",
                ));
            }
            if !base.contains_key(name)
                || !called.iter().any(|callee| {
                    callee.rsplit_once('.').is_some_and(|(base, suffix)| {
                        base == name
                            && suffix.len() == 8
                            && suffix.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
                })
            {
                return Err(Error::InvalidLoadInput(
                    "the loaded program calls no calibration definition with this name",
                ));
            }
            let current = original.definitions.get(name).unwrap_or(&base[name]);
            if current != definition {
                changed.insert(name.to_owned(), definition.to_owned());
                updated
                    .definitions
                    .insert(name.to_owned(), definition.to_owned());
            }
        }
        if changed.is_empty() {
            return Ok(self.clone());
        }
        let lines = source.target.line_availability(&source.carriers);
        let read = ReadOptions {
            entry: Some(&source.config.entry),
            definitions: Some(&changed),
            lines: &lines,
        };
        let swapped = original
            .parsed
            .swap_definitions(&read, source.target.clock_ghz())
            .map_err(|error| load_compilation_error(error, ErrorCode::WrongArgument))?;
        updated.parsed = Arc::new(swapped);

        if let Some(placed) = &original.bindings.placed {
            let names = updated
                .definitions
                .iter()
                .filter(|(name, new)| {
                    placed.definitions.get(*name).or_else(|| base.get(*name)) != Some(*new)
                })
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>();
            if let Some(module) = placed.module.swap_placed(&updated.parsed, &names)? {
                let concrete = if original.bindings.symbolic.is_some() {
                    let floats = argument_values(&updated.bindings.arguments, |name| {
                        updated.values.get(name).map(OwnedValue::as_load_value)
                    })?;
                    let concrete = module.bind_values(&floats)?;
                    updated.bindings.symbolic = Some(Arc::new(module));
                    concrete
                } else {
                    module
                };
                verify_bound(&concrete, &self.schedule, &source.target, None)?;
                let mut rebound = self.clone();
                rebound.metrics.op_count = concrete.events(-1)?.root_operation_count();
                rebound.module = Arc::new(concrete);
                rebound.loaded = Some(Arc::new(updated));
                return Ok(rebound);
            }
        }
        updated.reload(Arc::clone(&self.target))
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

        let longer = same.replace("96 : i64", "104 : i64");
        let rescheduled = rebound.rebind_definitions(&[("cx", &longer)]).unwrap();
        assert!(!Arc::ptr_eq(placement(&rebound), placement(&rescheduled)));
        assert_eq!(rescheduled.duration_cycles().unwrap(), 1160);
        assert_eq!(rebound.duration_cycles().unwrap(), 1088);
    }
}
