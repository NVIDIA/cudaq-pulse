// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Detail, Module, ReadOptions,
    export::{WaveformSamples, sample_waveform},
};
use serde_json::Value;

type ExampleResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

// [docs:windows]
struct Window {
    line: Option<usize>,
    start: Option<i64>,
    detector: Option<i64>,
    outcome: i64,
    weights: WaveformSamples,
}

fn windows(detail: &Detail) -> ExampleResult<Vec<Window>> {
    detail
        .acquisitions
        .iter()
        .map(|acquisition| {
            let weights = detail
                .waveform(acquisition.weights)
                .ok_or("missing weights")?;
            let cycles = acquisition.window_cycles.ok_or("unknown window length")?;
            // At two samples per cycle, the odd samples are the midpoints.
            let samples = sample_waveform(weights, cycles, 2, 1)?;
            Ok(Window {
                line: detail.pulses[acquisition.probe].line,
                start: acquisition.window_start_cycles,
                detector: acquisition.detector,
                outcome: acquisition.index,
                weights: WaveformSamples {
                    re: samples.re.into_iter().skip(1).step_by(2).collect(),
                    im: samples.im.into_iter().skip(1).step_by(2).collect(),
                },
            })
        })
        .collect()
}
// [/docs:windows]

fn main() -> ExampleResult {
    docs_snippets::region("windows");
    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json"))?;
    let source = &fixture["validation_programs"]["validation--probe-acquire"];
    let program = Module::read(
        source["mlir"].as_str().unwrap().as_bytes(),
        &ReadOptions::default(),
    )?;
    let found = windows(&program.detail()?)?;
    let [window] = found.as_slice() else {
        return Err("expected one acquisition".into());
    };
    assert_eq!(
        (window.line, window.start, window.detector, window.outcome),
        (Some(1), Some(4), None, 0)
    );
    assert_eq!(window.weights.re, [1.0; 8]);
    assert_eq!(window.weights.im, [0.0; 8]);
    Ok(())
}
