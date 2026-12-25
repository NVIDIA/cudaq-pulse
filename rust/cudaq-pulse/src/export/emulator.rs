// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use crate::{Error, target::write_json};

pub(super) const FORMAT: &str = "cudaq-pulse.emulation/1";

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "export emulator artifact",
        reason,
    }
}

pub(crate) fn from_flat(bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let flat: Value =
        serde_json::from_slice(bytes).map_err(|_| invalid("invalid flat controller JSON"))?;
    let segments = flat["segments"]
        .as_array()
        .ok_or_else(|| invalid("missing flat controller segments"))?;
    let mut events = Vec::new();
    for event in flat["events"]
        .as_array()
        .ok_or_else(|| invalid("missing flat controller events"))?
    {
        let kind = event["kind"]
            .as_str()
            .ok_or_else(|| invalid("event kind"))?;
        if !matches!(
            kind,
            "drive" | "readout" | "probe" | "wait" | "submit" | "answer"
        ) {
            continue;
        }
        let segment = if event["start_cycles"].is_null() {
            0
        } else {
            event["segment"].as_u64().unwrap_or(0)
        };
        let start = usize::try_from(segment)
            .ok()
            .and_then(|index| segments.get(index))
            .and_then(|segment| segment["start_cycles"].as_i64())
            .ok_or_else(|| invalid("event segment has no scheduled start"))?;
        let mut row = json!({
            "kind": kind,
            "line": event["line"].as_i64().unwrap_or(-1),
            "link": event["link"],
            "qudit": event["qudit"].as_i64().unwrap_or(-1),
            "start_cycles": event["start_cycles"],
            "duration_cycles": event["duration_cycles"],
            "segment": segment,
            "segment_start_cycles": start,
        });
        if kind == "drive"
            && let Some(qudits) = event["qudits"].as_array()
            && qudits.len() > 1
        {
            row["qudits"] = json!(qudits);
        }
        events.push(row);
    }

    let mut artifact = json!({
        "format": FORMAT,
        "clock_ghz": flat["clock_ghz"],
        "links": flat["links"],
        "segments": segments,
        "events": events,
        "calls": flat["calls"],
        "manifest": flat["manifest"],
    });
    for entry in ["controller", "program_clock_ghz", "reference_clock_ghz"] {
        if let Some(value) = flat.get(entry) {
            artifact[entry] = value.clone();
        }
    }

    let mut text = String::new();
    write_json(&artifact, &mut text);
    Ok(text.into_bytes())
}
