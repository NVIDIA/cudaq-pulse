// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::backends::{Backend, BackendError, FlatProgram};
use serde_json::{Value, json};

use super::{general, needed};

// [docs:text_backend]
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
            let start = needed(event.start_cycles, "a start cycle")?;
            let line = needed(event.line, "a line index")?;
            let waveform = needed(event.waveform.as_ref(), "a waveform")?;
            let frequency = general(needed(event.frequency_hz, "a frequency")?);
            played.push(format!(
                "{start} {kind} line {line} {} at {frequency} Hz",
                waveform.shape
            ));
        }
        Ok(played)
    }

    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<Self::Output, BackendError> {
        Ok(vec![artifact.clone(); shots_count])
    }
}
// [/docs:text_backend]
