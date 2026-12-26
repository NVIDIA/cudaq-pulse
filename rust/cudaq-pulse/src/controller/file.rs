// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

pub(crate) type InvalidField = (String, &'static str);

fn invalid(path: impl Into<String>, message: &'static str) -> InvalidField {
    (path.into(), message)
}

fn as_record<'a>(
    item: &'a Value,
    known: &Map<String, Value>,
    path: &str,
) -> Result<&'a Map<String, Value>, InvalidField> {
    let record = item
        .as_object()
        .ok_or_else(|| invalid(path, "must be a mapping"))?;
    if record.keys().any(|field| !known.contains_key(field)) {
        return Err(invalid(path, "has an unknown field"));
    }
    Ok(record)
}

pub(crate) fn update_buses(data: &Value) -> Result<Value, InvalidField> {
    let path = "update_buses";
    let entries = data
        .as_array()
        .ok_or_else(|| invalid(path, "must be a list of update buses"))?;
    let defaults = json!({"drive_lines": [], "readout_lines": [], "cycles_per_update": 1});
    let defaults = defaults.as_object().expect("update bus defaults");
    let mut used = BTreeSet::new();
    let mut buses = Vec::new();
    for (index, item) in entries.iter().enumerate() {
        let item_path = format!("{path}[{index}]");
        let mut bus = defaults.clone();
        bus.extend(as_record(item, defaults, &item_path)?.clone());
        let mut empty = true;
        for role in ["drive_lines", "readout_lines"] {
            let lines = bus[role]
                .as_array()
                .ok_or_else(|| invalid(path, "bus lines must be a list of carrier indices"))?;
            empty &= lines.is_empty();
            let mut local = BTreeSet::new();
            for line in lines {
                let carrier = line.as_u64().ok_or_else(|| {
                    invalid(path, "a bus carrier index must be a nonnegative integer")
                })?;
                if !local.insert(carrier) {
                    return Err(invalid(path, "the bus lists a carrier twice"));
                }
                if !used.insert((role, carrier)) {
                    return Err(invalid(&item_path, "the line is on another bus already"));
                }
            }
        }
        if empty {
            return Err(invalid(path, "the bus lists no lines"));
        }
        if !positive_count(&bus["cycles_per_update"]) {
            return Err(invalid(
                path,
                "cycles_per_update must be a positive integer",
            ));
        }
        buses.push(Value::Object(bus));
    }
    Ok(Value::Array(buses))
}

const OP_CLASSES: &[&str] = &[
    "add", "mul", "div", "compare", "branch", "load", "convert", "popcount", "sqrt", "exp", "log",
    "trig", "loop",
];
const PROCESSOR_LIMITS: &[&str] = &[
    "max_ops_per_function",
    "max_ops_total",
    "max_state_bytes_per_function",
    "max_state_bytes_total",
    "max_calls_per_shot",
    "max_bytes_per_shot",
];

fn identifier(value: &str) -> bool {
    let mut chars = value.chars();
    chars
        .next()
        .is_some_and(|ch| ch == '_' || unicode_ident::is_xid_start(ch))
        && chars.all(unicode_ident::is_xid_continue)
}

fn positive_count(value: &Value) -> bool {
    value.as_u64().is_some_and(|count| count > 0)
}

fn normalize_ops(processor: &mut Map<String, Value>) -> Result<(), InvalidField> {
    let path = "processors";
    let given = processor["cycles_per_op"]
        .as_object()
        .ok_or_else(|| invalid(path, "cycles_per_op must be a mapping"))?;
    let mut costs = Map::new();
    for (op, value) in given {
        if !OP_CLASSES.contains(&op.as_str()) || value.as_u64().is_none() {
            return Err(invalid(
                path,
                "cycles_per_op must map known operations to nonnegative integers",
            ));
        }
        if value.as_u64() != Some(1) {
            costs.insert(op.clone(), value.clone());
        }
    }
    let given = processor["unsupported"]
        .as_array()
        .ok_or_else(|| invalid(path, "unsupported must list operations"))?;
    let mut seen = BTreeSet::new();
    let mut unsupported = Vec::new();
    for op in given {
        let op = op
            .as_str()
            .filter(|op| OP_CLASSES.contains(op))
            .ok_or_else(|| invalid(path, "unsupported names an unknown operation"))?;
        if costs.contains_key(op) {
            return Err(invalid(
                path,
                "the processor gives a cost for an unsupported operation",
            ));
        }
        if seen.insert(op) {
            unsupported.push(json!(op));
        }
    }
    processor.insert("cycles_per_op".into(), Value::Object(costs));
    processor.insert("unsupported".into(), Value::Array(unsupported));
    Ok(())
}

fn check_processor(processor: &mut Map<String, Value>) -> Result<(), InvalidField> {
    let path = "processors";
    let clock = &processor["clock_ghz"];
    if !clock.is_null() && !clock.as_f64().is_some_and(|hz| hz.is_finite() && hz > 0.0) {
        return Err(invalid(path, "clock_ghz must be positive or null"));
    }
    if !positive_count(&processor["max_concurrent_calls"]) {
        return Err(invalid(
            path,
            "max_concurrent_calls must be a positive integer",
        ));
    }
    if PROCESSOR_LIMITS
        .iter()
        .map(|&field| &processor[field])
        .any(|limit| !limit.is_null() && !positive_count(limit))
    {
        return Err(invalid(
            path,
            "processor limits must be positive integers or null",
        ));
    }
    if !processor["fixed_cost_only"].is_boolean() {
        return Err(invalid(path, "fixed_cost_only must be a boolean"));
    }
    let keys = processor["dispatch_keys"]
        .as_object()
        .ok_or_else(|| invalid(path, "dispatch_keys must be a mapping"))?;
    let mut taken = BTreeSet::new();
    for (name, key) in keys {
        if !identifier(name)
            || !key
                .as_u64()
                .is_some_and(|key| u32::try_from(key).is_ok() && taken.insert(key))
        {
            return Err(invalid(
                path,
                "dispatch_keys must map function names to distinct 32-bit keys",
            ));
        }
    }
    normalize_ops(processor)
}

pub(crate) fn processors(
    input: &Value,
    links: Option<&Map<String, Value>>,
) -> Result<Value, InvalidField> {
    let path = "processors";
    let entries = input
        .as_array()
        .ok_or_else(|| invalid(path, "must be a list of processors"))?;
    let defaults = json!({
        "links": ["controller"], "clock_ghz": null, "cycles_per_op": {}, "unsupported": [],
        "max_concurrent_calls": 1, "max_ops_per_function": null, "max_ops_total": null,
        "max_state_bytes_per_function": null, "max_state_bytes_total": null,
        "max_calls_per_shot": null, "max_bytes_per_shot": null, "fixed_cost_only": false,
        "dispatch_keys": {},
    });
    let defaults = defaults.as_object().expect("processor defaults");
    let names: Vec<_> = links.into_iter().flat_map(|links| links.keys()).collect();
    let mut claimed = BTreeSet::new();
    let mut processors = Vec::new();
    for (index, item) in entries.iter().enumerate() {
        let item_path = format!("{path}[{index}]");
        let mut processor = defaults.clone();
        processor.extend(as_record(item, defaults, &item_path)?.clone());
        check_processor(&mut processor)?;
        let links = processor["links"]
            .as_array()
            .ok_or_else(|| invalid(path, "links must be a list of names or IDs"))?;
        for (position, link) in links.iter().enumerate() {
            if links[..position].contains(link) {
                return Err(invalid(path, "the processor lists the same link twice"));
            }
            let link_path = format!("{item_path}.links[{position}]");
            let id = if let Some(name) = link.as_str().filter(|name| identifier(name)) {
                names
                    .iter()
                    .position(|given| given.as_str() == name)
                    .map(|id| id as u64)
                    .ok_or_else(|| invalid(&link_path, "is not a link of the control system"))?
            } else {
                link.as_u64()
                    .ok_or_else(|| invalid(path, "links must be names or nonnegative IDs"))?
            };
            if !claimed.insert(id) {
                return Err(invalid(
                    link_path,
                    "the link is on another processor already",
                ));
            }
        }
        processors.push(Value::Object(processor));
    }
    Ok(Value::Array(processors))
}
