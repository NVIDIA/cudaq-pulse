// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:imports]
use cudaq_pulse::backends::{Backend, BackendError, FlatEvent, FlatProgram};
use serde_json::{Value, json};

use super::{general, needed};
// [/docs:imports]

// [docs:text_backend]
// [docs:describe]
fn describe(event: &FlatEvent) -> Result<String, BackendError> {
    let start = needed(event.start_cycles, "a start cycle")?;
    let line = needed(event.line, "a line index")?;
    let waveform = needed(event.waveform.as_ref(), "a waveform")?;
    let frequency = general(needed(event.frequency_hz, "a frequency")?);
    Ok(format!(
        "{start} {} line {line} {} at {frequency} Hz",
        event.kind, waveform.shape
    ))
}
// [/docs:describe]

// [docs:backend_limits]
pub struct TextBackend;

impl Backend for TextBackend {
    type Artifact = Vec<String>;
    type Output = Vec<Vec<String>>;

    fn name(&self) -> &str {
        "text"
    }

    fn control_system(&self) -> Value {
        json!({
            "controllers": [{
                "clock_ghz": 1.0,
                "instruction_cycles": 2,
                "min_idle_cycles": 2,
            }],
        })
    }
    // [/docs:backend_limits]

    // [docs:emit]
    fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError> {
        FlatProgram::check_format(&program.format)?;
        let mut played = Vec::new();
        for event in &program.events {
            let kind = event.kind.as_str();
            if matches!(kind, "wait" | "sync") {
                continue;
            }
            if !matches!(kind, "drive" | "readout") || !event.conditions.is_empty() {
                return Err(BackendError::Incompatible(format!(
                    "cannot play event {}",
                    event.index
                )));
            }
            played.push(describe(event)?);
        }
        Ok(played)
    }
    // [/docs:emit]

    // [docs:run]
    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<Self::Output, BackendError> {
        Ok(vec![artifact.clone(); shots_count])
    }
}
// [/docs:run]
// [/docs:text_backend]
