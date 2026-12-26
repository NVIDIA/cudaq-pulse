// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Split the untuned, straight-line flux example using its existing schedule.

use std::{collections::BTreeMap, fmt::Write};

use cudaq_pulse::{
    IrLevel, Module, ReadOptions, Scheduled,
    backends::BackendError,
    export::{WaveformSamples, sample_waveform},
};

use crate::ExampleResult;

/// A sampled pulse on a physical coupling line in the schedule's clock cycles.
pub struct CouplingPulse {
    pub line: usize,
    pub start: i64,
    pub samples: WaveformSamples,
}

// [docs:coupling_pulses]
pub fn coupling_pulses(program: &Scheduled) -> ExampleResult<Vec<CouplingPulse>> {
    let detail = program.detail()?;
    let mut pulses = Vec::new();
    for pulse in &detail.pulses {
        let Some(line) = pulse
            .line
            .filter(|&line| detail.lines[line].role == "coupling")
        else {
            continue;
        };
        if pulse.frequency_hz.is_some_and(|frequency| frequency != 0.0) {
            return Err("the example requires untuned coupling pulses".into());
        }
        let waveform = pulse
            .waveform
            .and_then(|index| detail.waveform(index))
            .ok_or("coupling waveform")?;
        let duration = pulse.duration_cycles.ok_or("coupling pulse duration")?;
        pulses.push(CouplingPulse {
            line,
            start: pulse.start_cycles.ok_or("coupling pulse start")?,
            samples: sample_waveform(waveform, duration, 1, 1)?,
        });
    }
    Ok(pulses)
}
// [/docs:coupling_pulses]

/// Read a new native module with the example's coupling operations omitted.
/// The retained scheduled operations keep their written timing attributes.
pub fn without_coupling_lines(program: &Scheduled) -> ExampleResult<Module> {
    let source = program.mlir(IrLevel::Pulse)?;
    let projected = project_timed_source(&source)?;
    Ok(Module::read(projected.as_bytes(), &ReadOptions::default())?)
}

type Replacements = BTreeMap<String, Option<String>>;

fn unsupported(message: impl Into<String>) -> BackendError {
    BackendError::Incompatible(message.into())
}

fn substituted(source: &str, replacements: &Replacements) -> Result<String, BackendError> {
    let mut result = String::with_capacity(source.len());
    let mut tail = source;
    while let Some(start) = tail.find('%') {
        result.push_str(&tail[..start]);
        let end = start
            + 1
            + tail[start + 1..]
                .bytes()
                .take_while(|byte| byte.is_ascii_alphanumeric() || b"_.$-#".contains(byte))
                .count();
        let name = &tail[start..end];
        match replacements.get(name) {
            Some(Some(value)) => result.push_str(value),
            Some(None) => return Err(unsupported(format!("{name} is on a removed coupling line"))),
            None => result.push_str(name),
        }
        tail = &tail[end..];
    }
    result.push_str(tail);
    Ok(result)
}

fn cut_sync(
    indent: &str,
    result_group: &str,
    inputs: &str,
    replacements: &mut Replacements,
) -> Result<Option<String>, BackendError> {
    let invalid = || unsupported("the example needs one result per input of pulse.sync");
    let (operands, signature) = inputs.split_once(" : ").ok_or_else(invalid)?;
    let (types, results) = signature.split_once(" -> ").ok_or_else(invalid)?;
    if types != results {
        return Err(invalid());
    }
    let operands: Vec<_> = operands.split(", ").collect();
    let types: Vec<_> = types.split(", ").collect();
    let (result, count) = result_group.split_once(':').ok_or_else(invalid)?;
    if operands.len() != types.len() || count.parse::<usize>().ok() != Some(types.len()) {
        return Err(invalid());
    }
    let mut kept = Vec::new();
    let mut result_names = Vec::new();
    for (index, (operand, kind)) in operands.into_iter().zip(types).enumerate() {
        let old = format!("{result}#{index}");
        if kind == "!pulse.coupling_line" {
            replacements.insert(old, None);
        } else {
            if !matches!(kind, "!pulse.drive_line" | "!pulse.readout_line") {
                return Err(unsupported(
                    "the example supports drive, readout, and coupling synchronization",
                ));
            }
            let operand = substituted(operand, replacements)?;
            result_names.push(old);
            kept.push((operand, kind));
        }
    }
    if let [(operand, _)] = kept.as_slice() {
        replacements.insert(result_names.remove(0), Some(operand.clone()));
        return Ok(None);
    }
    if kept.is_empty() {
        return Ok(None);
    }
    // A fresh group avoids accidentally rewriting an already projected result.
    let group = format!("%backend_sync_{}", result.trim_start_matches('%'));
    for (ordinal, old) in result_names.into_iter().enumerate() {
        replacements.insert(old, Some(format!("{group}#{ordinal}")));
    }
    let operands = kept
        .iter()
        .map(|(operand, _)| operand.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let types = kept
        .iter()
        .map(|&(_, kind)| kind)
        .collect::<Vec<_>>()
        .join(", ");
    Ok(Some(format!(
        "{indent}{group}:{} = pulse.sync {operands} : {types} -> {types}",
        kept.len()
    )))
}

fn project_timed_source(source: &str) -> Result<String, BackendError> {
    let mut projected = String::with_capacity(source.len());
    let mut replacements = Replacements::new();
    for line in source.lines() {
        if line.contains("pulse.coupling_tone") {
            return Err(unsupported("the example does not project pump tones"));
        }
        if line.trim_start().starts_with("module ") {
            let header = line
                .replace("pulse.coupling_lines, ", "")
                .replace(", pulse.coupling_lines", "");
            writeln!(projected, "{header}").unwrap();
            continue;
        }
        if line.contains("!pulse.coupling_line") {
            let leading = line.len() - line.trim_start().len();
            let (result, operation) = line
                .trim_start()
                .split_once(" = ")
                .ok_or_else(|| unsupported("the example needs single-line coupling operations"))?;
            if operation.starts_with("pulse.get_coupling_line ")
                || operation.starts_with("pulse.drive_baseband ")
            {
                replacements.insert(result.to_owned(), None);
                continue;
            }
            if let Some(sync) = operation.strip_prefix("pulse.sync ") {
                if let Some(sync) = cut_sync(&line[..leading], result, sync, &mut replacements)? {
                    writeln!(projected, "{sync}").unwrap();
                }
                continue;
            }
            return Err(unsupported(format!(
                "unsupported coupling operation: {operation}"
            )));
        }
        writeln!(projected, "{}", substituted(line, &replacements)?).unwrap();
    }
    Ok(projected)
}
