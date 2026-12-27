// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt, fmt::Write};

use cudaq_pulse::backends::{Backend, BackendError, FlatProgram};
use serde_json::{Value, json};

use super::{general, needed};

pub struct ToyBackend {
    pub qudits: usize,
}

pub struct ToyResult {
    pub played: Vec<(i64, i64, String)>,
    pub outcomes: Vec<Vec<u8>>,
}

fn tuple(items: impl Iterator<Item = String>) -> String {
    let items = items.collect::<Vec<_>>();
    let comma = if items.len() == 1 { "," } else { "" };
    format!("({}{comma})", items.join(", "))
}

impl fmt::Display for ToyResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let played = tuple(
            self.played
                .iter()
                .map(|(line, start, kind)| format!("({line}, {start}, '{kind}')")),
        );
        let outcomes = tuple(
            self.outcomes
                .iter()
                .map(|shot| tuple(shot.iter().map(u8::to_string))),
        );
        write!(f, "ToyResult(played={played}, outcomes={outcomes})")
    }
}

impl Backend for ToyBackend {
    type Artifact = String;
    type Output = ToyResult;

    fn name(&self) -> &str {
        "toy"
    }

    fn control_system(&self) -> Value {
        let detectors = (0..self.qudits)
            .map(|qudit| (qudit.to_string(), qudit / 2))
            .collect::<BTreeMap<_, _>>();
        json!({
            "controllers": [{
                "clock_ghz": 1.0,
                "instruction_cycles": 2,
                "min_idle_cycles": 2,
                "detectors": detectors,
                "detector_recovery_cycles": 10,
                "supports_timeouts": false,
            }],
            "max_concurrent_readouts": 1,
        })
    }

    fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
        FlatProgram::check_format(&program.format)?;
        let mut artifact = String::new();
        for event in &program.events {
            let kind = event.kind.as_str();
            if matches!(kind, "wait" | "sync") {
                continue;
            }
            if !matches!(kind, "drive" | "readout") || !event.conditions.is_empty() {
                return Err(BackendError::Incompatible(format!(
                    "the toy controller cannot play {kind} event {}",
                    event.index
                )));
            }
            let line = needed(event.line, "a line index")?;
            let start = needed(event.start_cycles, "a start cycle")?;
            let shape = &needed(event.waveform.as_ref(), "a waveform")?.shape;
            let amplitude = general(event.amplitude.map_or(0.0, |gain| gain.re));
            let frequency = general(event.frequency_hz.unwrap_or(0.0));
            writeln!(
                artifact,
                "{line} {start} {kind} {shape} {amplitude} {frequency}"
            )
            .expect("write to String");
        }
        if artifact.is_empty() {
            artifact.push('\n');
        }
        Ok(artifact)
    }

    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<ToyResult, BackendError> {
        let mut instructions = Vec::new();
        let invalid = || BackendError::Execution("invalid toy controller instruction".into());
        for row in artifact.lines().filter(|row| !row.is_empty()) {
            let mut row = row.split_whitespace();
            let line: i64 = row
                .next()
                .and_then(|value| value.parse().ok())
                .ok_or_else(invalid)?;
            let start: i64 = row
                .next()
                .and_then(|value| value.parse().ok())
                .ok_or_else(invalid)?;
            let kind = row
                .next()
                .filter(|kind| matches!(*kind, "drive" | "readout"))
                .ok_or_else(invalid)?;
            instructions.push((start, line, kind));
        }
        instructions.sort_unstable();
        let readouts = instructions
            .iter()
            .filter(|(_, _, kind)| *kind == "readout")
            .count();
        Ok(ToyResult {
            played: instructions
                .into_iter()
                .map(|(start, line, kind)| (line, start, kind.into()))
                .collect(),
            outcomes: vec![vec![0; readouts]; shots_count],
        })
    }
}
