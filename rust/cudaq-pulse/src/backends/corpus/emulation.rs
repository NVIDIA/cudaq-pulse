// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use crate::{
    Error, Scheduled, Target,
    simulation::{ClassicalHandler, CpuProgramOptions, SimOptions, simulate},
    wire::Value,
};

use super::ValidationOptions;

pub(super) fn probabilities(
    scheduled: &Scheduled,
    target: &Target,
    stretch: i64,
) -> Result<Vec<f64>, Error> {
    let modes: Vec<_> = scheduled
        .detail()?
        .lines
        .into_iter()
        .filter_map(|line| line.qudit)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let retune = |_: &[Value]| {
        Ok(vec![
            Value::F64(vec![2.5e6 / stretch as f64]),
            Value::F64(vec![2.0]),
        ])
    };
    let handlers = [
        ClassicalHandler {
            function: "echo",
            handle: &echo,
        },
        ClassicalHandler {
            function: "timed_echo",
            handle: &echo,
        },
        ClassicalHandler {
            function: "gain",
            handle: &gain,
        },
        ClassicalHandler {
            function: "retune",
            handle: &retune,
        },
    ];
    let simulation = simulate(
        scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &modes,
                level_counts: &[3, 3],
                qudit_frequency_hz: target.qudit_frequencies_hz(),
                anharmonicity_hz: &[-2.5e8; 2],
                drive_scale_rad_per_ns: &[1.0; 2],
                t1_ns: &[50_000.0; 2],
                t2_ns: &[30_000.0; 2],
                ..Default::default()
            },
            handlers: &handlers,
            // Python's reference ensemble resolves the validation pulses at
            // this step, including the phase gained before the retuned pulse.
            dt_ns: Some(0.05),
            ..Default::default()
        },
    )?;
    let mut probabilities = vec![0.0; simulation.measurements.len()];
    for branch in simulation.branches {
        for (probability, level) in probabilities.iter_mut().zip(branch.levels) {
            if level == 1 {
                *probability += branch.probability;
            }
        }
    }
    Ok(probabilities)
}

fn measurement(arguments: &[Value]) -> Result<u8, Error> {
    if let [Value::U8(bits)] = arguments
        && let [bit] = bits.as_slice()
    {
        return Ok(*bit);
    }
    Err(Error::InvalidSimulationInput(
        "the validator's classical callback expects one measurement bit".into(),
    ))
}

fn echo(arguments: &[Value]) -> Result<Vec<Value>, Error> {
    Ok(vec![Value::U8(vec![measurement(arguments)?])])
}

fn gain(arguments: &[Value]) -> Result<Vec<Value>, Error> {
    Ok(vec![Value::F64(vec![
        0.1 + 0.2 * f64::from(measurement(arguments)?),
    ])])
}

pub(super) fn compare<'a>(
    shots: &[Vec<i64>],
    expected: impl FnOnce() -> Result<&'a [f64], &'a str>,
    options: &ValidationOptions,
) -> Option<String> {
    if shots.len() != options.shots_count {
        return Some(format!(
            "the emulator returned {} shots, expected {}",
            shots.len(),
            options.shots_count,
        ));
    }
    let expected = match expected() {
        Ok(expected) => expected,
        Err(error) => return Some(format!("simulate() failed: {error}")),
    };
    if shots.iter().any(|row| row.len() != expected.len()) {
        return Some(format!(
            "the emulator reports a shot without {} measurements",
            expected.len(),
        ));
    }
    for (index, &probability) in expected.iter().enumerate() {
        let probability = probability.clamp(0.0, 1.0);
        let ones = shots.iter().filter(|row| row[index] == 1).count();
        let shots_count = options.shots_count as f64;
        let mean = ones as f64 / shots_count;
        let allowed =
            options.tolerance + 3.0 * (probability * (1.0 - probability) / shots_count).sqrt();
        if (mean - probability).abs() > allowed {
            return Some(format!(
                "measurement {index}: the emulator gives 1 in {mean:.3} of shots, the simulator {probability:.3} (tolerance {allowed:.3})",
            ));
        }
    }
    None
}
