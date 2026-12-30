// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Ordering, collections::BTreeMap, io::Read, ops::Range, str};

use serde_json::{Map, Value, json, value::RawValue};

use super::ExportOptions;
use crate::{Error, Module, Target, target::write_json};

mod sharing;

const ON_LINE: &[&str] = &["play", "drive", "readout", "wait", "frame_update"];

fn controller(target: &Target) -> Result<Option<&Value>, Error> {
    let controllers = items(&target.export_control_system()["controllers"]);
    match controllers {
        [] => Ok(None),
        [own] => {
            let ratio = items(&own["clock_ratio"]);
            if ratio.len() != 2 || ratio[0] != ratio[1] {
                return Err(Error::InvalidExport(
                    "the controller must use the program clock",
                ));
            }
            Ok(Some(own))
        }
        _ => Err(Error::InvalidExport(
            "the program needs a single controller",
        )),
    }
}

pub(crate) fn qualify(options: &ExportOptions<'_>) -> Result<(), Error> {
    let Some(target) = options.target else {
        return Ok(());
    };
    if let Some(own) = controller(target)? {
        if let (Some(rate), Some(requested)) = (
            own["limits"]["sample_rate_ghz"].as_f64(),
            options.sample_rate_ghz,
        ) && rate != requested
        {
            return Err(Error::InvalidExport(
                "the requested sample rate differs from the controller's rate",
            ));
        }
        for key in ["drive_lines", "readout_lines"] {
            if items(&own["limits"][key])
                .iter()
                .any(|line| line["delay_ns"].as_f64().is_some_and(|delay| delay != 0.0))
            {
                return Err(Error::InvalidExport(
                    "the controller must have no line delays",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn needs_places(options: &ExportOptions<'_>) -> bool {
    options
        .target
        .and_then(|target| controller(target).ok().flatten())
        .is_some_and(|own| {
            ["drive_lines", "readout_lines"].iter().any(|key| {
                items(&own["limits"][key]).iter().any(|line| {
                    line["qudits"].is_array() || (*key == "drive_lines" && line["name"].is_string())
                })
            })
        })
}

pub(crate) fn refused_tone_capabilities(options: &ExportOptions<'_>) -> u8 {
    let Some(supports) = options
        .target
        .and_then(|target| controller(target).ok().flatten())
        .and_then(|own| own["limits"]["supports"].as_array())
    else {
        return 0;
    };
    if supports.iter().any(|name| name == "runtime_frame_update") {
        return 0;
    }
    let denied = [
        (
            "runtime_frequency",
            cudaq_pulse_sys::CQP_EXPORT_REFUSE_RUNTIME_FREQUENCY,
        ),
        (
            "runtime_phase",
            cudaq_pulse_sys::CQP_EXPORT_REFUSE_RUNTIME_PHASE,
        ),
    ];
    denied
        .into_iter()
        .filter(|(capability, _)| !supports.iter().any(|name| name == *capability))
        .fold(0, |flags, (_, bit)| flags | bit as u8)
}

pub(crate) fn finish(
    module: &Module,
    options: &ExportOptions<'_>,
    bytes: &[u8],
    places: &[i64],
    write_frequencies: bool,
    mut line_places: Option<&mut Vec<(i64, usize)>>,
) -> Result<Vec<u8>, Error> {
    let Some(target) = options.target else {
        return Ok(bytes.to_vec());
    };
    let own = controller(target)?;
    let control = target.export_control_system();
    let links = items(&control["links"]);
    if links.is_empty() {
        let Some(own) = own else {
            return Ok(bytes.to_vec());
        };
        if places.is_empty()
            && control["reference_clock_ghz"].as_f64().is_none()
            && own["limits"]["sample_rate_ghz"].as_f64().is_none()
            && own["grid_cycles"].as_i64().unwrap_or(1) <= 1
            && items(&own["limits"]["drive_lines"]).is_empty()
            && items(&own["limits"]["readout_lines"]).is_empty()
        {
            return write_controller_limits(bytes, own);
        }
    }
    let mut program: Value = read_program(bytes)?;
    if let Some(own) = own {
        if let Some(reference) = control["reference_clock_ghz"].as_f64() {
            program["reference_clock_ghz"] = json!(reference);
        }
        if let Some(rate) = own["limits"]["sample_rate_ghz"].as_f64() {
            program["sample_rate_ghz"] = json!(rate);
        }
        let grid = own["grid_cycles"].as_i64().unwrap_or(1);
        if grid > 1 {
            visit_events(&mut program["events"], &mut |event| on_grid(event, grid));
        }
        if write_frequencies && let Some(lines) = program["lines"].as_array_mut() {
            for (line, &number) in lines.iter_mut().zip(places) {
                if line["role"] == "drive"
                    && let [qudit] = items(&line["qudits"])
                    && let (Some(qudit), Ok(number)) = (qudit.as_i64(), usize::try_from(number))
                    && let Some(frequency) = target.named_drive_frequency(qudit, number)
                {
                    line["native_frequencies_hz"] = json!([frequency]);
                }
            }
        }
        let limits = controller_limits(own)?;
        if let Some(output) = line_places.as_deref_mut() {
            let lines = items(&program["lines"]);
            if lines.len() != places.len() {
                return Err(Error::InvalidExport(
                    "native line placement count differs from the program",
                ));
            }
            for (line, &place) in lines.iter().zip(places) {
                let qudit = line["qudits"][0]
                    .as_i64()
                    .ok_or(Error::InvalidExport("native line has no carrier"))?;
                let place = usize::try_from(place)
                    .map_err(|_| Error::InvalidExport("native line has an invalid placement"))?;
                output.push((qudit, place));
            }
        }
        sharing::renumber(
            module,
            &mut program,
            own,
            places,
            options,
            write_frequencies,
            line_places,
        )?;
        program["controller"] = Value::Object(limits);
    }
    annotate_links(&mut program, links, true);
    let mut text = String::with_capacity(bytes.len());
    write_json(&program, &mut text);
    Ok(text.into_bytes())
}

pub(crate) fn finish_flat(
    module: &Module,
    options: &ExportOptions<'_>,
    bytes: &[u8],
) -> Result<Vec<u8>, Error> {
    let Some(target) = options.target else {
        return Ok(bytes.to_vec());
    };
    let control = target.export_control_system();
    let controllers = items(&control["controllers"]);
    let links = items(&control["links"]);
    if controllers.is_empty() && links.is_empty() {
        return Ok(bytes.to_vec());
    }
    if links.is_empty()
        && let [own] = controllers
        && control["reference_clock_ghz"].as_f64().is_none()
        && items(&own["limits"]["drive_lines"]).is_empty()
        && items(&own["limits"]["readout_lines"]).is_empty()
        && uses_single_flat_controller(bytes)
        && let Some(output) = write_flat_limits(bytes, &flat_controller_limits(own)?)
    {
        return Ok(output);
    }
    let mut program: Value =
        serde_json::from_slice(bytes).map_err(|_| Error::InvalidNativeOutput {
            operation: "export_v1",
            reason: "the native writer returned invalid controller JSON",
        })?;
    let own = if let Some(index) = program["controller"].as_u64() {
        controllers.get(index as usize)
    } else {
        match controllers {
            [own] => Some(own),
            _ => None,
        }
    };
    if let Some(own) = own {
        if let Some(reference) = control["reference_clock_ghz"].as_f64() {
            program["reference_clock_ghz"] = json!(reference);
        }
        let limits = flat_controller_limits(own)?;
        sharing::decorate_flat(module, &mut program, own)?;
        program["limits"] = limits;
    }
    annotate_links(&mut program, links, false);
    let mut text = String::with_capacity(bytes.len());
    write_json(&program, &mut text);
    Ok(text.into_bytes())
}

pub(crate) fn finish_emulator(options: &ExportOptions<'_>, bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let Some(target) = options.target else {
        return Ok(bytes.to_vec());
    };
    let control = target.export_control_system();
    let links = items(&control["links"]);
    let reference_clock = control["reference_clock_ghz"].as_f64();
    if reference_clock.is_none() && links.is_empty() {
        return Ok(bytes.to_vec());
    }
    let mut program: Value =
        serde_json::from_slice(bytes).map_err(|_| Error::InvalidNativeOutput {
            operation: "export_emulator",
            reason: "the native writer returned invalid emulator JSON",
        })?;
    if let Some(reference_clock) = reference_clock
        && !items(&control["controllers"]).is_empty()
    {
        program["reference_clock_ghz"] = json!(reference_clock);
    }
    annotate_links(&mut program, links, false);
    let mut text = String::with_capacity(bytes.len());
    write_json(&program, &mut text);
    Ok(text.into_bytes())
}

pub(crate) fn random_indices(
    bytes: Vec<u8>,
    counts: &BTreeMap<String, i64>,
) -> Result<Vec<u8>, Error> {
    if counts.is_empty() {
        return Ok(bytes);
    }
    let mut program: Value =
        serde_json::from_slice(&bytes).map_err(|_| Error::InvalidNativeOutput {
            operation: "export classical manifest",
            reason: "the native writer returned invalid JSON",
        })?;
    if !apply_random_indices(&mut program, counts) {
        return Ok(bytes);
    }
    let mut text = String::with_capacity(bytes.len());
    write_json(&program, &mut text);
    Ok(text.into_bytes())
}

pub(crate) fn classical_manifest(
    bytes: &[u8],
    target: &Target,
    counts: &BTreeMap<String, i64>,
) -> Result<Value, Error> {
    let invalid = |reason| Error::InvalidNativeOutput {
        operation: "read classical manifest",
        reason,
    };
    let mut program: Value = serde_json::from_slice(bytes)
        .map_err(|_| invalid("the native reader returned invalid JSON"))?;
    if !program["manifest"].is_object() {
        return Err(invalid("the native reader returned no manifest"));
    }
    annotate_links(
        &mut program,
        items(&target.export_control_system()["links"]),
        false,
    );
    apply_random_indices(&mut program, counts);
    Ok(program["manifest"].take())
}

fn apply_random_indices(program: &mut Value, counts: &BTreeMap<String, i64>) -> bool {
    let Some(functions) = program["manifest"]["functions"].as_array_mut() else {
        return false;
    };
    let mut changed = false;
    for function in functions {
        if let Some(count) = function["name"].as_str().and_then(|name| counts.get(name)) {
            function["random"] = json!(count);
            changed = true;
        }
    }
    changed
}

fn read_program<'a, T: serde::Deserialize<'a>>(bytes: &'a [u8]) -> Result<T, Error> {
    serde_json::from_slice(bytes).map_err(|_| Error::InvalidNativeOutput {
        operation: "export_v2",
        reason: "the native writer returned invalid controller JSON",
    })
}

fn write_controller_limits(bytes: &[u8], own: &Value) -> Result<Vec<u8>, Error> {
    let limits = Value::Object(controller_limits(own)?);
    if let Some(output) = write_canonical_field(bytes, "controller", &limits) {
        return Ok(output);
    }
    let mut fields: BTreeMap<String, &RawValue> = read_program(bytes)?;
    fields.insert("controller".into(), RawValue::NULL);
    let mut text = String::with_capacity(bytes.len());
    text.push('{');
    for (index, (key, value)) in fields.into_iter().enumerate() {
        let is_controller = key == "controller";
        if index != 0 {
            text.push(',');
        }
        write_json(&Value::String(key), &mut text);
        text.push(':');
        if is_controller {
            write_json(&limits, &mut text);
        } else {
            text.push_str(value.get());
        }
    }
    text.push('}');
    Ok(text.into_bytes())
}

fn flat_controller_limits(own: &Value) -> Result<Value, Error> {
    let mut limits = controller_limits(own)?;
    if limits
        .get("processors")
        .is_none_or(|value| items(value).is_empty())
    {
        limits.remove("processors");
    }
    Ok(Value::Object(limits))
}

fn uses_single_flat_controller(bytes: &[u8]) -> bool {
    match canonical_field(bytes, "controller") {
        Some(JsonField::InsertBefore(_)) => true,
        Some(JsonField::Value(span)) => {
            serde_json::from_slice::<u64>(&bytes[span]).map_or(true, |index| index == 0)
        }
        None => false,
    }
}

fn write_flat_limits(bytes: &[u8], limits: &Value) -> Option<Vec<u8>> {
    let field = flat_limits_field(bytes).or_else(|| canonical_field(bytes, "limits"))?;
    Some(write_json_field(bytes, "limits", limits, field))
}

fn flat_limits_field(bytes: &[u8]) -> Option<JsonField> {
    // Native /1 puts the potentially large events before format and limits.
    // Validate the suffix as an object so a nested format field cannot anchor
    // the insertion. Native keys are sorted, including any existing limits.
    let document = str::from_utf8(bytes).ok()?;
    let format = document.rfind(",\"format\":\"cudaq-pulse.controller/1\"")?;
    let suffix = &bytes[format + 1..];
    let reader = (&b"{"[..]).chain(suffix);
    serde_json::from_reader::<_, serde::de::IgnoredAny>(reader).ok()?;
    canonical_field_after(bytes, suffix, "limits")
}

fn write_canonical_field(bytes: &[u8], name: &str, value: &Value) -> Option<Vec<u8>> {
    Some(write_json_field(
        bytes,
        name,
        value,
        canonical_field(bytes, name)?,
    ))
}

fn write_json_field(bytes: &[u8], name: &str, value: &Value, field: JsonField) -> Vec<u8> {
    let mut replacement = String::new();
    let span = match field {
        JsonField::Value(span) => {
            write_json(value, &mut replacement);
            span
        }
        JsonField::InsertBefore(offset) => {
            write_json(&Value::String(name.into()), &mut replacement);
            replacement.push(':');
            write_json(value, &mut replacement);
            replacement.push(',');
            offset..offset
        }
    };
    let mut output = Vec::with_capacity(bytes.len() - span.len() + replacement.len());
    output.extend_from_slice(&bytes[..span.start]);
    output.extend_from_slice(replacement.as_bytes());
    output.extend_from_slice(&bytes[span.end..]);
    output
}

enum JsonField {
    Value(Range<usize>),
    InsertBefore(usize),
}

// The native writer sorts its keys and emits compact JSON. Read only enough of
// the top-level object to find the requested field, leaving the typically
// much larger events and samples untouched. Borrowing keys makes an escaped
// key use the full JSON reader instead.
fn canonical_field(bytes: &[u8], field: &str) -> Option<JsonField> {
    canonical_field_after(bytes, bytes.strip_prefix(b"{")?, field)
}

fn canonical_field_after(bytes: &[u8], mut remaining: &[u8], field: &str) -> Option<JsonField> {
    if bytes.last() != Some(&b'}') {
        return None;
    }
    let mut previous = "";
    loop {
        let mut key = serde_json::Deserializer::from_slice(remaining).into_iter::<&str>();
        let name = key.next()?.ok()?;
        let value_start = remaining[key.byte_offset()..].strip_prefix(b":")?;
        if name <= previous || remaining.first() != Some(&b'"') {
            return None;
        }
        previous = name;
        let ordering = name.cmp(field);
        if ordering == Ordering::Greater {
            return Some(JsonField::InsertBefore(bytes.len() - remaining.len()));
        }
        let mut value = serde_json::Deserializer::from_slice(value_start).into_iter::<&RawValue>();
        value.next()?.ok()?;
        let value_end = &value_start[value.byte_offset()..];
        if ordering == Ordering::Equal {
            if !matches!(value_end.first(), Some(b',' | b'}')) {
                return None;
            }
            let range = bytes.len() - value_start.len()..bytes.len() - value_end.len();
            return Some(JsonField::Value(range));
        }
        remaining = value_end.strip_prefix(b",")?;
    }
}

fn controller_limits(own: &Value) -> Result<Map<String, Value>, Error> {
    let mut limits = own["limits"]
        .as_object()
        .cloned()
        .ok_or(Error::InvalidExport(
            "invalid controller limits in target data",
        ))?;
    for key in [
        "max_line_instructions",
        "max_condition_readouts",
        "max_slew_per_ns",
        "max_frequency_offset_hz",
    ] {
        limits.remove(key);
    }
    if limits.get("waveform_memory").and_then(Value::as_str) == Some("per_line") {
        limits.remove("waveform_memory");
    }
    if own["persistent_tone_state"].as_bool() == Some(true) {
        limits.insert("persistent_frames".into(), json!(true));
    }
    for key in ["drive_lines", "readout_lines"] {
        if let Some(lines) = limits.get_mut(key).and_then(Value::as_array_mut) {
            for line in lines {
                if let Some(map) = line.as_object_mut() {
                    map.retain(|name, _| {
                        [
                            "qudit",
                            "qudits",
                            "max_concurrent_tones",
                            "delay_ns",
                            "broadcast",
                            "frequency_hz",
                        ]
                        .contains(&name.as_str())
                    });
                    if let Some(index) = map.get("qudit").and_then(Value::as_i64) {
                        *line = json!(index);
                    }
                }
            }
        }
    }
    if let Some(names) = limits.get_mut("supports").and_then(Value::as_array_mut) {
        let frequency = names.iter().position(|value| value == "runtime_frequency");
        let phase = names.iter().position(|value| value == "runtime_phase");
        match (frequency, phase) {
            (Some(a), Some(b)) => {
                names.remove(a.max(b));
                names[a.min(b)] = json!("runtime_frame_update");
            }
            (None, None) => {}
            _ => {
                return Err(Error::InvalidExport(
                    "runtime frequency and phase support must agree in the frozen format",
                ));
            }
        }
    }
    limits.entry("backend").or_insert(Value::Null);
    limits.entry("processors").or_insert_with(|| json!([]));
    Ok(limits)
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn visit_events(events: &mut Value, visit: &mut impl FnMut(&mut Value)) {
    if let Some(events) = events.as_array_mut() {
        for event in events {
            if event["kind"] == "loop" {
                visit_events(&mut event["body"], visit);
            } else {
                visit(event);
            }
        }
    }
}

fn on_grid(event: &mut Value, grid: i64) {
    if event["kind"] != "wait" || event["length"].is_null() {
        return;
    }
    let mut length = event["length"].take();
    let terms = length.as_object_mut().and_then(|row| row.remove("terms"));
    for (key, op) in [("min_cycles", "max"), ("max_cycles", "min")] {
        if let Some(limit) = event[key].as_i64() {
            length = json!({"op": op, "type": "int", "of": [length, {"const": limit}]});
        }
    }
    let mut length = json!({"op": "controller_cycles", "type": "int", "of": [length], "num": 1, "den": 1, "timestep": grid});
    if let Some(terms) = terms {
        length["terms"] = terms;
    }
    event["length"] = length;
}

fn annotate_links(program: &mut Value, target_links: &[Value], compact: bool) {
    let links: BTreeMap<_, _> = target_links
        .iter()
        .filter_map(|link| link["id"].as_i64().map(|id| (id, link)))
        .collect();
    if let Some(exported) = program["links"].as_object_mut() {
        for (id, row) in exported {
            if let Some(link) = id.parse().ok().and_then(|id| links.get(&id)) {
                row["name"] = link["name"].clone();
                let costs = &link["export_integer_costs"];
                for (target_key, output_key) in [
                    ("fixed_ns", "send_ns"),
                    ("bytes_per_ns", "bandwidth_bytes_per_ns"),
                    ("feedback_ns", "answer_delay_ns"),
                ] {
                    if let Some(cost) = costs.get(target_key) {
                        row[if compact { output_key } else { target_key }] = cost.clone();
                    }
                }
            }
        }
    }
    if let Some(calls) = program["calls"].as_array_mut() {
        for call in calls {
            if let Some(link) = call["link"].as_i64().and_then(|id| links.get(&id)) {
                call["link_name"] = link["name"].clone();
            }
        }
    }
    if let Some(functions) = program["manifest"]["functions"].as_array_mut() {
        for function in functions {
            if let Some(link) = function["link"].as_i64().and_then(|id| links.get(&id)) {
                let name = function["name"].as_str().unwrap_or_default();
                let key = &link["dispatch_keys"][name];
                if key["key"] == function["dispatch_key"] && !key["source"].is_null() {
                    function["dispatch_key_fixed_by"] = key["source"].clone();
                }
                function["link_name"] = link["name"].clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_limits_preserve_canonical_program_fields() {
        let own = json!({"limits": {"model": "rack \"A\""}});
        let expected = br#"{"calls":[{"controller":"escaped \"tone\""}],"controller":{"backend":null,"model":"rack \"A\"","processors":[]},"events":[{"value":1.0}]}"#;
        let absent = br#"{"calls":[{"controller":"escaped \"tone\""}],"events":[{"value":1.0}]}"#;
        let present = br#"{"calls":[{"controller":"escaped \"tone\""}],"controller":{"old":"escaped \"value\""},"events":[{"value":1.0}]}"#;
        let escaped_key = br#"{"calls":[{"controller":"escaped \"tone\""}],"contr\u006fller":null,"events":[{"value":1.0}]}"#;
        assert!(matches!(
            canonical_field(absent, "controller"),
            Some(JsonField::InsertBefore(_))
        ));
        assert!(matches!(
            canonical_field(present, "controller"),
            Some(JsonField::Value(_))
        ));
        assert!(canonical_field(escaped_key, "controller").is_none());
        for input in [
            absent.as_slice(),
            present.as_slice(),
            escaped_key.as_slice(),
        ] {
            assert_eq!(write_controller_limits(input, &own).unwrap(), expected);
        }
    }

    #[test]
    fn flat_limits_preserve_sampled_events_and_the_controller_selection() {
        let bytes = br#"{"controller":0,"events":[{"samples":[1.0,1e-07],"text":"\"limits\""}],"format":"cudaq-pulse.controller/1","lines":[]}"#;
        let other = br#"{"controller":1,"events":[],"lines":[]}"#;
        let nested = br#"{"events":[],"lines":[{"first":1,"format":"cudaq-pulse.controller/1"}]}"#;
        let expected = br#"{"controller":0,"events":[{"samples":[1.0,1e-07],"text":"\"limits\""}],"format":"cudaq-pulse.controller/1","limits":{"backend":null},"lines":[]}"#;
        let limits = flat_controller_limits(&json!({"limits": {}})).unwrap();
        assert!(uses_single_flat_controller(bytes));
        assert!(!uses_single_flat_controller(other));
        assert!(matches!(
            flat_limits_field(bytes),
            Some(JsonField::InsertBefore(_))
        ));
        assert!(flat_limits_field(nested).is_none());
        assert_eq!(write_flat_limits(bytes, &limits).unwrap(), expected);
    }
}
