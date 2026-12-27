// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde_json::{Value, json};

use super::{BackendError, execution_error};
use crate::{Target, system::QuantumSystem};

const CORPUS_STEP: u128 = 4;
const SHORTEST_PULSE: u128 = 16;

pub(super) fn make_target(
    control: &Value,
    clock: f64,
    spacing: f64,
) -> Result<Target, BackendError> {
    let controllers = control["controllers"]
        .as_array()
        .filter(|controllers| !controllers.is_empty())
        .ok_or_else(|| execution_error("validation needs at least one controller description"))?;
    let qudits = [0, 1].map(|index| {
        json!({
            "index": index,
            "frequency_hz": 5.0e9 + spacing * f64::from(index),
            "anharmonicity_hz": -2.5e8,
            "t1_us": 50.0,
            "t2_star_us": 30.0,
        })
    });
    let mut description = json!({
        "format": "cudaq-pulse.system/1",
        "name": if spacing == 0.0 { "validation-one-frequency" } else { "validation" },
        "clock_ghz": clock,
        "qudits": qudits,
        "control_system": control,
    });
    if controllers.len() == 1 {
        description["control_system"]["controllers"][0] = restrict_to_corpus(&controllers[0]);
        return read_target(&description);
    }

    // The physical-system reader derives one controller's limits, clocks, and
    // line delays. The compiler target format also supports joint ownership.
    if let Some(links) = description["control_system"]
        .get_mut("links")
        .and_then(Value::as_object_mut)
    {
        for value in links.values_mut() {
            if value["controllers"].is_array() {
                value["controllers"] = json!([0]);
            }
        }
    }
    let mut targets = Vec::with_capacity(controllers.len());
    for controller in controllers {
        description["control_system"]["controllers"] = json!([restrict_to_corpus(controller)]);
        targets.push(read_target(&description)?);
    }
    merge_targets(control, &targets)
}

fn restrict_to_corpus(controller: &Value) -> Value {
    let mut controller = controller.clone();
    for role in ["drive_lines", "readout_lines"] {
        if let Some(lines) = controller.get_mut(role).and_then(Value::as_array_mut) {
            lines.retain_mut(|line| {
                if let Some(carriers) = line.get_mut("qudits").and_then(Value::as_array_mut) {
                    carriers.retain(|carrier| carrier.as_i64().is_none_or(|index| index < 2));
                    return !carriers.is_empty();
                }
                line.as_i64()
                    .or_else(|| line["qudit"].as_i64())
                    .is_none_or(|carrier| carrier < 2)
            });
        }
    }
    controller
}

fn read_target(description: &Value) -> Result<Target, BackendError> {
    QuantumSystem::from_dict(description)
        .and_then(|system| system.target())
        .map_err(execution_error)
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub(super) fn stretch(target: &Target) -> Result<i64, BackendError> {
    let mut shortest = 1;
    let mut whole = 1;
    let overflow = || execution_error("validation pulse lengths exceed i64 cycles");
    for controller in items(&target.export_control_system()["controllers"]) {
        let [numerator, denominator] = ratio(controller).map(u128::from);
        let min_cycles = u128::from(
            controller["limits"]["min_pulse_cycles"]
                .as_u64()
                .unwrap_or(0),
        );
        let least = (min_cycles * denominator).div_ceil(numerator);
        shortest = shortest.max(least.div_ceil(SHORTEST_PULSE));
        let grid = u128::from(controller["grid_cycles"].as_u64().unwrap_or(1));
        let step = grid / gcd(grid, CORPUS_STEP);
        whole = (whole / gcd(whole, step))
            .checked_mul(step)
            .ok_or_else(overflow)?;
    }
    let factor = shortest
        .div_ceil(whole)
        .checked_mul(whole)
        .ok_or_else(overflow)?;
    i64::try_from(factor)
        .ok()
        .filter(|factor| *factor <= i64::MAX / 200)
        .ok_or_else(overflow)
}

fn ratio(controller: &Value) -> [u64; 2] {
    let ratio = &controller["clock_ratio"];
    [
        ratio[0].as_u64().unwrap_or(1),
        ratio[1].as_u64().unwrap_or(1),
    ]
}

fn merge_targets(original: &Value, targets: &[Target]) -> Result<Target, BackendError> {
    let mut document: Value =
        serde_json::from_str(&targets[0].canonical_json()).map_err(execution_error)?;
    let control = &mut document["control_system"];
    let extra_skew = u64::from(original["reference_clock_ghz"].is_null());
    let mut controllers = Vec::new();
    let mut native_controllers = Vec::new();
    let mut native_lines = Vec::new();
    let mut program_limits = Vec::new();
    let mut owners = BTreeMap::new();
    for (index, piece) in targets
        .iter()
        .map(Target::export_control_system)
        .enumerate()
    {
        let mut row = piece["controllers"][0].clone();
        row["index"] = json!(index);
        let name = row["name"].as_str().unwrap_or("controllers[0]");
        row["name"] = json!(name.replacen("controllers[0]", &format!("controllers[{index}]"), 1));
        native_controllers.push(native_clock(&row, extra_skew)?);
        for owner in items(&piece["line_owners"]) {
            let Some(qudit) = owner["qudit"].as_i64() else {
                continue;
            };
            let readout = owner["role"] == "readout";
            if owners.insert((readout, qudit), index).is_some() {
                return Err(execution_error(format!(
                    "several validation controllers own {} line of qudit {qudit}",
                    owner["role"]
                )));
            }
            let mut native = items(&piece["native"]["lines"])
                .iter()
                .find(|row| row[0] == readout && row[1] == qudit)
                .cloned()
                .unwrap_or_else(|| json!([readout, qudit, index, 0, 0.0]));
            native[2] = json!(index);
            native_lines.push(native);
        }
        for limit in items(&piece["native"]["program_limits"]) {
            program_limits.push(json!([index, limit[1], row["name"]]));
        }
        controllers.push(row);
    }
    control["readout_latency_cycles"] = json!(outcome_latency(
        &controllers,
        items(&original["controllers"]),
        extra_skew,
    )?);
    control["reference_clock_ghz"] = original["reference_clock_ghz"].clone();
    control["line_owners"] = json!(
        owners
            .iter()
            .map(|(&(readout, qudit), &index)| json!({
                "role": if readout { "readout" } else { "drive" },
                "qudit": qudit,
                "controller": index,
            }))
            .collect::<Vec<_>>()
    );
    if let Some(links) = control["links"].as_array_mut() {
        for link in links {
            if let Some(name) = link["name"].as_str()
                && let Some(scope) = original["links"][name].get("controllers")
            {
                if items(scope).iter().any(|entry| {
                    entry
                        .as_u64()
                        .is_none_or(|index| index >= targets.len() as u64)
                }) {
                    return Err(execution_error(format!(
                        "validation link {name:?} names an unknown controller"
                    )));
                }
                link["controllers"] = scope.clone();
            }
        }
    }
    control["controllers"] = json!(controllers);
    control["native"] = json!({
        "controllers": native_controllers,
        "lines": native_lines,
        "links": items(&control["native"]["links"]),
        "program_limits": program_limits,
    });
    if let Some(grids) = document["line_grids"].as_array_mut() {
        for line in grids {
            if let Some(qudit) = line["qudit"].as_i64()
                && let Some(&index) = owners.get(&(line["role"] == "readout", qudit))
            {
                let controller = &controllers[index];
                line["grid_cycles"] = controller["grid_cycles"].clone();
                line["sample_rate"] = controller["sample_rate"].clone();
            }
        }
    }
    Target::from_json(document.to_string()).map_err(execution_error)
}

fn native_clock(row: &Value, extra_skew: u64) -> Result<Value, BackendError> {
    let limits = &row["limits"];
    let peer = &limits["peer_latency_cycles"];
    let receivers = peer
        .as_object()
        .into_iter()
        .flatten()
        .map(|(index, delay)| {
            let index = index.parse::<usize>().map_err(execution_error)?;
            Ok((index, delay.clone()))
        })
        .collect::<Result<BTreeMap<_, _>, BackendError>>()?;
    Ok(json!([
        row["grid_cycles"],
        row["clock_ratio"][0],
        row["clock_ratio"][1],
        limits["feedback_latency_cycles"],
        peer.as_u64(),
        receivers.into_iter().collect::<Vec<_>>(),
        limits["clock_skew_cycles"].as_u64().unwrap_or(0) + extra_skew,
        false,
        limits["blocks_on_calls"].as_bool().unwrap_or(false),
    ]))
}

fn outcome_latency(
    rows: &[Value],
    original: &[Value],
    extra_skew: u64,
) -> Result<u64, BackendError> {
    let mut readers = BTreeSet::new();
    let mut users = BTreeSet::new();
    for (index, controller) in original.iter().enumerate() {
        if !items(&controller["readout_lines"]).is_empty() {
            readers.insert(index);
            users.insert(index);
        }
        if !items(&controller["drive_lines"]).is_empty() {
            users.insert(index);
        }
    }
    if readers.is_empty() {
        readers.extend(0..rows.len());
    }
    if users.is_empty() {
        users.extend(0..rows.len());
    }

    let convert = |index: usize, own: u128| {
        let [numerator, denominator] = ratio(&rows[index]);
        BigRational::new((own * u128::from(denominator)).into(), numerator.into())
    };
    let skew = |index: usize| {
        let own = rows[index]["limits"]["clock_skew_cycles"]
            .as_u64()
            .unwrap_or(0);
        convert(index, u128::from(own) + u128::from(extra_skew))
    };
    let mut longest = BigRational::zero();
    for reader in readers {
        let limits = &rows[reader]["limits"];
        let feedback = u128::from(limits["feedback_latency_cycles"].as_u64().unwrap_or(0));
        longest = longest.max(convert(reader, feedback));
        for &user in &users {
            if reader != user {
                let peers = &limits["peer_latency_cycles"];
                let peer = peers
                    .as_u64()
                    .or_else(|| peers[user.to_string()].as_u64())
                    .unwrap_or(0);
                longest = longest
                    .max(convert(reader, feedback + u128::from(peer)) + skew(reader) + skew(user));
            }
        }
    }
    longest
        .ceil()
        .to_integer()
        .to_u64()
        .ok_or_else(|| execution_error("validation outcome latency exceeds u64 cycles"))
}
