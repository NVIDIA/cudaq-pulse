// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt};

use serde_json::Value;

use super::{FunctionCost, OpClass, OpCounts, OpCycles};
use crate::{
    Error, Scheduled, Target,
    classical::emulation::{LinkSelector, read_metadata},
    export::ManifestFunction,
    formatting::{PythonOption, PythonString},
    wire::HEADER_BYTES,
};

/// Executed operation paths for one function in the call manifest.
#[derive(Clone, Copy, Debug)]
pub struct OperationObservations<'a> {
    /// Function name as it appears in the program's call manifest.
    pub function: &'a str,
    /// Operation counts measured for each observed execution path.
    pub paths: &'a [OpCounts],
}

/// Scheduled classical traffic and measured paths through Rust callbacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControllerUsage {
    /// Traffic and slot usage for each link instance with scheduled calls.
    #[doc = include_str!("../python_links/controller/ControllerUsage/links.md")]
    pub links: Vec<LinkUsage>,
    /// Function usage grouped by the assigned controller and processor.
    pub processors: Vec<ProcessorUsage>,
    /// Calls whose link has no resolved processor assignment.
    pub off_board: Vec<FunctionUsage>,
}

impl ControllerUsage {
    /// Limits exceeded by the scheduled link traffic.
    pub fn link_limits_exceeded(&self) -> impl Iterator<Item = LimitExceeded> + '_ {
        self.links.iter().flat_map(LinkUsage::limits_exceeded)
    }

    /// Processor limits exceeded by scheduled call counts, wire traffic, or concurrency.
    pub fn processor_traffic_limits_exceeded(&self) -> Result<Vec<LimitExceeded>, Error> {
        let mut exceeded = Vec::new();
        for processor in &self.processors {
            exceeded.extend(processor.traffic_limits_exceeded()?);
        }
        Ok(exceeded)
    }
}

/// A numeric controller or link limit exceeded by a program.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/LimitExceeded.md")]
pub struct LimitExceeded {
    /// Function, processor, or link instance that exceeded the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/location.md")]
    pub location: String,
    /// Name of the configuration field defining the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/limit.md")]
    pub limit: String,
    /// Measured or estimated resource requirement.
    #[doc = include_str!("../python_links/controller/LimitExceeded/value.md")]
    pub value: f64,
    /// Largest allowed resource requirement.
    #[doc = include_str!("../python_links/controller/LimitExceeded/most.md")]
    pub most: f64,
    /// Unit shared by the required and allowed amounts.
    #[doc = include_str!("../python_links/controller/LimitExceeded/unit.md")]
    pub unit: String,
}

impl LimitExceeded {
    /// Amount by which the resource requirement exceeds the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/over.md")]
    pub fn over(&self) -> f64 {
        self.value - self.most
    }

    fn from_counts(location: String, limit: &str, value: u128, most: u128, unit: &str) -> Self {
        Self {
            location,
            limit: limit.to_owned(),
            value: value as f64,
            most: most as f64,
            unit: unit.to_owned(),
        }
    }
}

/// Requests, replies, and reservations for one link or controller instance.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/controller/LinkUsage.md")]
pub struct LinkUsage {
    /// Link ID recorded in the call manifest.
    pub link: i64,
    /// Link name when the control system assigns one.
    pub name: Option<String>,
    /// Controller instance for calls on this link, when recorded.
    #[doc = include_str!("../python_links/controller/LinkUsage/controller.md")]
    pub controller: Option<usize>,
    /// Number of scheduled calls on the link in one shot.
    #[doc = include_str!("../python_links/controller/LinkUsage/calls_per_shot.md")]
    pub calls_per_shot: usize,
    /// Sum of the scheduled submit durations in controller clock cycles.
    pub busy_cycles: i64,
    /// Maximum concurrent slot reservations, from submit until the answer is due
    /// with a minimum reservation of one cycle.
    #[doc = include_str!("../python_links/controller/LinkUsage/peak_slots_used.md")]
    pub peak_slots_used: i64,
    /// Number of slots configured for the link.
    #[doc = include_str!("../python_links/controller/LinkUsage/slots.md")]
    pub slots: usize,
    /// Largest request or answer size in bytes among calls on this link.
    #[doc = include_str!("../python_links/controller/LinkUsage/largest_message_bytes.md")]
    pub largest_message_bytes: usize,
    /// Capacity of one configured link slot in bytes.
    #[doc = include_str!("../python_links/controller/LinkUsage/slot_bytes.md")]
    pub slot_bytes: usize,
    /// Sum of request and answer sizes for every scheduled call in one shot.
    #[doc = include_str!("../python_links/controller/LinkUsage/bytes_per_shot.md")]
    pub bytes_per_shot: usize,
    /// Smallest difference between an answer's first use and its due cycle,
    /// when at least one call has a known first-use cycle.
    pub min_slack_cycles: Option<i64>,
}

impl fmt::Display for LinkUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LinkUsage(link=")?;
        match self.selector() {
            LinkSelector::Name(name) => write!(f, "{}", PythonString(name))?,
            LinkSelector::Id(id) => write!(f, "{id}")?,
        }
        write!(
            f,
            ", calls_per_shot={}, peak_slots_used={}, slots={}, largest_message_bytes={}, \
             slot_bytes={}, bytes_per_shot={}, controller={})",
            self.calls_per_shot,
            self.peak_slots_used,
            self.slots,
            self.largest_message_bytes,
            self.slot_bytes,
            self.bytes_per_shot,
            PythonOption(self.controller),
        )
    }
}

impl LinkUsage {
    /// The configured name of this link, or its numeric ID when unnamed.
    #[doc = include_str!("../python_links/controller/LinkUsage/selector.md")]
    pub fn selector(&self) -> LinkSelector<'_> {
        self.name
            .as_deref()
            .map_or(LinkSelector::Id(self.link), LinkSelector::Name)
    }

    fn limits_exceeded(&self) -> impl Iterator<Item = LimitExceeded> + '_ {
        [
            (
                "slots",
                self.peak_slots_used.max(0) as u128,
                self.slots,
                "requests",
            ),
            (
                "slot_bytes",
                self.largest_message_bytes as u128,
                self.slot_bytes,
                "bytes",
            ),
        ]
        .into_iter()
        .filter(|&(_, value, most, _)| value > most as u128)
        .map(|(limit, value, most, unit)| {
            let link = match self.selector() {
                LinkSelector::Id(id) => id.to_string(),
                LinkSelector::Name(name) => PythonString(name).to_string(),
            };
            let location = match self.controller {
                Some(index) => format!("link {link} on controllers[{index}]"),
                None => format!("link {link}"),
            };
            LimitExceeded::from_counts(location, limit, value, most as u128, unit)
        })
    }
}

/// Limits that can be measured directly from a processor's scheduled traffic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessorTrafficLimits {
    /// Allowed calls per shot, or no bound when `None`.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_calls_per_shot.md")]
    pub max_calls_per_shot: Option<u64>,
    /// Allowed bytes across requests and replies per shot, or no bound when `None`.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_bytes_per_shot.md")]
    pub max_bytes_per_shot: Option<u64>,
    /// Allowed simultaneous calls in flight on the processor.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_concurrent_calls.md")]
    pub max_concurrent_calls: u64,
}

/// Functions scheduled on a processor, with observed compute costs when supplied.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessorUsage {
    /// Index into the target's controllers.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/controller.md")]
    pub controller: usize,
    /// Model name configured for the controller, when supplied.
    pub controller_model: Option<String>,
    /// Index into the controller's processors.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/processor.md")]
    pub processor: usize,
    /// Processor clock frequency in GHz used to convert cycles to nanoseconds.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/clock_ghz.md")]
    pub clock_ghz: f64,
    /// Classical functions with calls assigned to this processor.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/functions.md")]
    pub functions: Vec<FunctionUsage>,
    /// Largest number of assigned calls in flight at the same cycle.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/peak_concurrent_calls.md")]
    pub peak_concurrent_calls: i64,
    /// Bounds on the number of calls, bytes, and concurrent requests.
    pub traffic_limits: ProcessorTrafficLimits,
}

impl ProcessorUsage {
    /// Total calls to functions assigned to this processor in one shot.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/calls_per_shot.md")]
    pub fn calls_per_shot(&self) -> Result<usize, Error> {
        self.functions
            .iter()
            .try_fold(0_usize, |total, row| total.checked_add(row.calls_per_shot))
            .ok_or(OVERFLOW)
    }

    /// Total bytes of all requests and answers on this processor in one shot.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/bytes_per_shot.md")]
    pub fn bytes_per_shot(&self) -> Result<usize, Error> {
        self.functions
            .iter()
            .try_fold(0_usize, |total, row| {
                let requests = row.request_bytes.checked_mul(row.calls_per_shot)?;
                let answers = row.answer_bytes.checked_mul(row.calls_per_shot)?;
                total.checked_add(requests)?.checked_add(answers)
            })
            .ok_or(OVERFLOW)
    }

    fn traffic_limits_exceeded(&self) -> Result<impl Iterator<Item = LimitExceeded> + '_, Error> {
        Ok([
            (
                "max_calls_per_shot",
                self.calls_per_shot()? as u128,
                self.traffic_limits.max_calls_per_shot,
                "calls",
            ),
            (
                "max_bytes_per_shot",
                self.bytes_per_shot()? as u128,
                self.traffic_limits.max_bytes_per_shot,
                "bytes",
            ),
            (
                "max_concurrent_calls",
                self.peak_concurrent_calls.max(0) as u128,
                Some(self.traffic_limits.max_concurrent_calls),
                "calls",
            ),
        ]
        .into_iter()
        .filter_map(|(limit, value, most, unit)| {
            let most = u128::from(most?);
            (value > most).then(|| {
                let processor = self.processor;
                let controller = self.controller;
                let location = match self
                    .controller_model
                    .as_deref()
                    .filter(|name| !name.is_empty())
                {
                    Some(model) => {
                        format!("processors[{processor}] of controllers[{controller}] ({model})")
                    }
                    None => format!("processors[{processor}] of controllers[{controller}]"),
                };
                LimitExceeded::from_counts(location, limit, value, most, unit)
            })
        }))
    }
}

/// Resource usage of a classical function on one link instance.
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionUsage {
    /// Function name recorded in the call manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/function.md")]
    pub function: String,
    /// Classical link ID used by the function.
    pub link: i64,
    /// Configured name of the function's link, when available.
    pub link_name: Option<String>,
    /// Controller instance for these calls, when recorded.
    pub controller: Option<usize>,
    /// Number of calls to this function on this link instance in one shot.
    #[doc = include_str!("../python_links/controller/FunctionUsage/calls_per_shot.md")]
    pub calls_per_shot: usize,
    /// Encoded request size in bytes recorded in the manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/request_bytes.md")]
    pub request_bytes: usize,
    /// Encoded answer size in bytes recorded in the manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/answer_bytes.md")]
    pub answer_bytes: usize,
    /// Maximum latency in nanoseconds from the manifest's latency budget.
    #[doc = include_str!("../python_links/controller/FunctionUsage/max_latency_ns.md")]
    pub max_latency_ns: Option<f64>,
    /// Compute cost when a processor was resolved and at least one path was observed.
    pub observed: Option<ObservedFunctionCost>,
    /// Resource costs evaluated from an explicitly provided static summary.
    pub static_cost: Option<StaticFunctionCost>,
}

impl FunctionUsage {
    /// Link used by the function, identified by its configured name or numeric ID.
    #[doc = include_str!("../python_links/controller/FunctionUsage/link_selector.md")]
    pub fn link_selector(&self) -> LinkSelector<'_> {
        self.link_name
            .as_deref()
            .map_or(LinkSelector::Id(self.link), LinkSelector::Name)
    }

    /// Time that the evaluated static compute cost leaves within the latency budget.
    #[doc = include_str!("../python_links/controller/FunctionUsage/static_slack_ns.md")]
    pub fn static_slack_ns(&self) -> Option<f64> {
        Some(self.max_latency_ns? - self.static_cost.as_ref()?.compute_ns)
    }
}

/// A supplied function summary evaluated for its scheduled processor.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticFunctionCost {
    /// Static resource summary supplied by the frontend.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/cost.md")]
    pub cost: FunctionCost,
    /// Operations stored on the processor, accounting for loop support.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/op_count.md")]
    pub op_count: u64,
    /// Whether the processor requires the function's loops to be unrolled.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/unrolled.md")]
    pub unrolled: bool,
    /// Bytes of argument and result payloads plus eight bytes per scalar local.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/state_bytes.md")]
    pub state_bytes: u128,
    /// Processor cycles on the statically supplied longest path.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/compute_cycles.md")]
    pub compute_cycles: u128,
    /// Duration of the static longest path at this processor's clock in nanoseconds.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/compute_ns.md")]
    pub compute_ns: f64,
}

/// The most expensive observed path using the assigned processor's cost table.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedFunctionCost {
    /// Number of observed execution paths evaluated using the cost table.
    pub paths: usize,
    /// Operation counts for the highest-cost path.
    pub operations: OpCounts,
    /// Estimated processor cycles for the highest-cost path.
    pub compute_cycles: u128,
    /// Estimated duration of those processor cycles in nanoseconds.
    pub compute_ns: f64,
}

pub(super) const OVERFLOW: Error =
    Error::UnsupportedControllerReport("classical usage counts exceed the supported range");

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read classical controller usage",
        reason,
    }
}

fn peak_reservations(edges: BTreeMap<i64, i64>) -> i64 {
    let mut active = 0;
    let mut peak = 0;
    for delta in edges.into_values() {
        active += delta;
        peak = peak.max(active);
    }
    peak
}

fn processor_for<'a>(
    control: &'a Value,
    link: &ManifestFunction,
    instance: Option<usize>,
) -> Option<(usize, usize, &'a Value, &'a Value)> {
    let controllers = control["controllers"].as_array()?;
    let mut matches = controllers
        .iter()
        .enumerate()
        .filter(|(index, _)| instance.is_none_or(|instance| instance == *index))
        .flat_map(|(index, controller)| {
            controller["limits"]["processors"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(move |(processor, row)| (index, processor, controller, row))
        })
        .filter(|(_, _, _, row)| {
            row["links"].as_array().is_some_and(|ids| {
                ids.iter().any(|id| {
                    id.as_i64() == Some(link.link)
                        || id
                            .as_str()
                            .is_some_and(|name| link.link_name.as_deref() == Some(name))
                })
            })
        });
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

fn operation_cycles(processor: &Value) -> OpCycles {
    let mut costs = OpCycles::default();
    for class in OpClass::ALL {
        if let Some(cycles) = processor["cycles_per_op"][class.name()].as_u64() {
            costs = costs.replace(class, cycles);
        }
    }
    costs
}

fn observed_cost(
    costs: &OpCycles,
    clock_ghz: f64,
    paths: &[OpCounts],
) -> Result<Option<ObservedFunctionCost>, Error> {
    let mut maximum: Option<(OpCounts, u128)> = None;
    for &operations in paths {
        let cycles = costs.cycles_for(&operations).ok_or(OVERFLOW)?;
        if maximum.is_none_or(|(_, previous)| cycles > previous) {
            maximum = Some((operations, cycles));
        }
    }
    Ok(
        maximum.map(|(operations, compute_cycles)| ObservedFunctionCost {
            paths: paths.len(),
            operations,
            compute_cycles,
            compute_ns: compute_cycles as f64 / clock_ghz,
        }),
    )
}

fn static_cost(
    profile: &FunctionCost,
    function: &ManifestFunction,
    costs: &OpCycles,
    clock_ghz: f64,
    loops: bool,
) -> Result<StaticFunctionCost, Error> {
    let payload = |bytes: usize| {
        bytes
            .checked_sub(HEADER_BYTES)
            .ok_or_else(|| invalid("message is smaller than its wire header"))
            .map(|size| size as u128)
    };
    let unrolled = !loops && profile.loop_count > 0;
    let state_bytes = payload(function.request_bytes)?
        + payload(function.answer_bytes)?
        + 8 * u128::from(profile.local_count);
    let compute_cycles = profile.processor_cycles(costs, loops)?;
    Ok(StaticFunctionCost {
        cost: profile.clone(),
        op_count: if unrolled {
            profile.unrolled_size
        } else {
            profile.size
        },
        unrolled,
        state_bytes,
        compute_cycles,
        compute_ns: compute_cycles as f64 / clock_ghz,
    })
}

pub(crate) fn report_usage(
    program: &Scheduled,
    target: &Target,
    observations: &[OperationObservations<'_>],
    costs: &[FunctionCost],
) -> Result<ControllerUsage, Error> {
    let metadata = read_metadata(program)?;
    let functions: BTreeMap<_, _> = metadata
        .manifest
        .functions
        .iter()
        .map(|function| (function.name.as_str(), function))
        .collect();
    let observations_by_name: BTreeMap<_, _> = observations
        .iter()
        .map(|row| (row.function, row.paths))
        .collect();
    if observations_by_name.len() != observations.len()
        || observations_by_name
            .keys()
            .any(|function| !functions.contains_key(function))
    {
        return Err(Error::UnsupportedControllerReport(
            "operation observations must uniquely identify a function in the program manifest",
        ));
    }
    let costs_by_name: BTreeMap<_, _> = costs
        .iter()
        .map(|cost| (cost.name.as_str(), cost))
        .collect();
    if costs_by_name.len() != costs.len()
        || costs_by_name
            .keys()
            .any(|name| !functions.contains_key(name))
    {
        return Err(Error::UnsupportedControllerReport(
            "static function costs must uniquely identify a function in the program manifest",
        ));
    }

    let mut links = BTreeMap::new();
    let mut spans_by_function = BTreeMap::<_, Vec<_>>::new();
    for call in &metadata.calls {
        let function = functions
            .get(call.function.as_str())
            .ok_or_else(|| invalid("missing call manifest function"))?;
        let start = call
            .submit_cycles
            .ok_or_else(|| invalid("missing submit cycle"))?;
        let duration = call
            .submit_duration_cycles
            .ok_or_else(|| invalid("missing submit duration"))?;
        let due = call
            .due_cycles
            .ok_or_else(|| invalid("missing answer due cycle"))?;
        let (row, edges) = links
            .entry((call.link, call.controller))
            .or_insert_with(|| {
                (
                    LinkUsage {
                        link: call.link,
                        name: function.link_name.clone(),
                        controller: call.controller,
                        calls_per_shot: 0,
                        busy_cycles: 0,
                        peak_slots_used: 0,
                        slots: function.slots,
                        largest_message_bytes: 0,
                        slot_bytes: function.slot_bytes,
                        bytes_per_shot: 0,
                        min_slack_cycles: None,
                    },
                    BTreeMap::new(),
                )
            });
        row.calls_per_shot += 1;
        row.busy_cycles = row.busy_cycles.checked_add(duration).ok_or(OVERFLOW)?;
        row.largest_message_bytes = row
            .largest_message_bytes
            .max(function.request_bytes.max(function.answer_bytes));
        row.bytes_per_shot = row
            .bytes_per_shot
            .checked_add(function.request_bytes)
            .and_then(|bytes| bytes.checked_add(function.answer_bytes))
            .ok_or(OVERFLOW)?;
        if let Some(first_use) = call.first_use_cycles {
            let slack = first_use.checked_sub(due).ok_or(OVERFLOW)?;
            row.min_slack_cycles = Some(row.min_slack_cycles.map_or(slack, |old| old.min(slack)));
        }
        let end = due.max(start.checked_add(1).ok_or(OVERFLOW)?);
        *edges.entry(start).or_insert(0) += 1;
        *edges.entry(end).or_insert(0) -= 1;
        spans_by_function
            .entry((call.function.as_str(), call.controller))
            .or_default()
            .push((start, end));
    }

    let control = target.export_control_system();
    let mut processors = BTreeMap::new();
    let mut off_board = Vec::new();
    for ((name, instance), spans) in spans_by_function {
        let function = functions[name];
        let mut usage = FunctionUsage {
            function: name.to_owned(),
            link: function.link,
            link_name: function.link_name.clone(),
            controller: instance,
            calls_per_shot: spans.len(),
            request_bytes: function.request_bytes,
            answer_bytes: function.answer_bytes,
            max_latency_ns: function.latency_ns.map(|latency| latency.maximum),
            observed: None,
            static_cost: None,
        };
        if let Some((index, processor, controller, settings)) =
            processor_for(control, function, instance)
        {
            let clock_ghz = settings["clock_ghz"]
                .as_f64()
                .or_else(|| controller["limits"]["clock_ghz"].as_f64())
                .unwrap_or(target.clock_ghz());
            let observations = observations_by_name.get(name);
            let profile = costs_by_name.get(name);
            if observations.is_some() || profile.is_some() {
                let costs = operation_cycles(settings);
                if let Some(paths) = observations {
                    usage.observed = observed_cost(&costs, clock_ghz, paths)?;
                }
                if let Some(profile) = profile {
                    let loops = settings["unsupported"].as_array().is_none_or(|classes| {
                        classes
                            .iter()
                            .all(|class| class.as_str() != Some(OpClass::Loop.name()))
                    });
                    usage.static_cost =
                        Some(static_cost(profile, function, &costs, clock_ghz, loops)?);
                }
            }
            let (row, edges) = processors.entry((index, processor)).or_insert_with(|| {
                (
                    ProcessorUsage {
                        controller: index,
                        controller_model: controller["limits"]["model"].as_str().map(str::to_owned),
                        processor,
                        clock_ghz,
                        functions: Vec::new(),
                        peak_concurrent_calls: 0,
                        traffic_limits: ProcessorTrafficLimits {
                            max_calls_per_shot: settings["max_calls_per_shot"].as_u64(),
                            max_bytes_per_shot: settings["max_bytes_per_shot"].as_u64(),
                            max_concurrent_calls: settings["max_concurrent_calls"]
                                .as_u64()
                                .unwrap_or(1),
                        },
                    },
                    BTreeMap::new(),
                )
            });
            row.functions.push(usage);
            for (start, end) in spans {
                *edges.entry(start).or_insert(0) += 1;
                *edges.entry(end).or_insert(0) -= 1;
            }
        } else {
            off_board.push(usage);
        }
    }
    Ok(ControllerUsage {
        links: links
            .into_values()
            .map(|(mut row, edges)| {
                row.peak_slots_used = peak_reservations(edges);
                row
            })
            .collect(),
        processors: processors
            .into_values()
            .map(|(mut row, edges)| {
                row.peak_concurrent_calls = peak_reservations(edges);
                row
            })
            .collect(),
        off_board,
    })
}
