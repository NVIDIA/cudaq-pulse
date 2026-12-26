// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sample the untuned coupling pulses in the writing-backends guide.

use cudaq_pulse::{
    Scheduled,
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
