// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{self as pulse, BuildResult, Chosen, Cond, KernelBuilder};

#[path = "support/packed_opcodes.rs"]
mod packed_opcodes;

fn words(record: impl FnOnce(&mut KernelBuilder<'_>) -> BuildResult<()>) -> BuildResult<Vec<i64>> {
    let mut builder = KernelBuilder::new(2.0)?;
    record(&mut builder)?;
    Ok(builder.words()?.to_vec())
}

#[pulse::kernel]
fn first_pulse(k: &mut KernelBuilder<'_>, first: bool) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    if first {
        let waveform = k.square(40, 0.25)?;
        k.drive(&mut drive, waveform)?;
    }
    Ok(())
}

#[test]
fn first_pulse_host_condition_matches_builder() -> BuildResult<()> {
    for first in [false, true] {
        let expected = words(|k| {
            let qudit = k.qudit(0)?;
            let mut drive = k.drive_line(&qudit)?;
            if first {
                let waveform = k.square(40, 0.25)?;
                k.drive(&mut drive, waveform)?;
            }
            Ok(())
        })?;
        let observed = words(|k| first_pulse(k, first))?;
        assert_eq!(observed, expected);
        packed_opcodes::report(
            if first {
                "first_pulse"
            } else {
                "first_pulse_skip"
            },
            &observed,
        );
    }
    Ok(())
}

#[pulse::kernel]
fn measure_and_react(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let waveform = k.square(40, 0.05)?;
    if k.readout(&mut readout, waveform)? {
        let correction = k.square(20, 0.5)?;
        k.drive(&mut drive, correction)?;
    }
    Ok(())
}

#[test]
fn feedback_measurement_matches_builder() -> BuildResult<()> {
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        let mut readout = k.readout_line(&qudit)?;
        let waveform = k.square(40, 0.05)?;
        let condition = k.readout(&mut readout, waveform)?;
        k.if_(condition, |k, taken| {
            if taken {
                let correction = k.square(20, 0.5)?;
                k.drive(&mut drive, correction)?;
            }
            Ok(())
        })
    })?;
    let observed = words(measure_and_react)?;
    assert_eq!(observed, expected);
    packed_opcodes::report("measure_and_react", &observed);
    Ok(())
}

#[pulse::kernel]
fn conditional_calibration(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let first = k.readout(&mut readout, probe)?;
    let second = k.readout(&mut readout, probe)?;
    let low = Chosen::select(first, Chosen::value(1), Chosen::value(0))?;
    let high = Chosen::select(second, Chosen::value(2), Chosen::value(0))?;
    let __pulse_taken = true;
    if (low + high)?.eq(2) {
        if __pulse_taken {
            let correction = k.square(20, 0.5)?;
            k.drive(&mut drive, correction)?;
        }
    } else if first {
        k.wait(&mut drive, 20)?;
    }
    Ok(())
}

#[test]
fn chosen_calibration_matches_builder() -> BuildResult<()> {
    let expected = words(|k| {
        let qudit = k.qudit(0)?;
        let mut drive = k.drive_line(&qudit)?;
        let mut readout = k.readout_line(&qudit)?;
        let probe = k.square(40, 0.05)?;
        let first = k.readout(&mut readout, probe)?;
        let second = k.readout(&mut readout, probe)?;
        let condition = !Cond::from(first) & second;
        k.if_short_circuit(&condition, |k, taken| {
            if taken {
                let correction = k.square(20, 0.5)?;
                k.drive(&mut drive, correction)?;
            } else {
                k.if_(first, |k, taken| {
                    if taken {
                        k.wait(&mut drive, 20)?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
    })?;
    let observed = words(conditional_calibration)?;
    assert_eq!(observed, expected);
    packed_opcodes::report("conditional_calibration", &observed);
    Ok(())
}

#[pulse::kernel]
fn selected_amplitude(k: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = k.qudit(0)?;
    let mut drive = k.drive_line(&qudit)?;
    let mut readout = k.readout_line(&qudit)?;
    let probe = k.square(40, 0.05)?;
    let measured = k.readout(&mut readout, probe)?;
    let amplitude = if measured { 0.3 } else { 0.1 };
    let waveform = k.square(20, amplitude)?;
    k.drive(&mut drive, waveform)
}

#[test]
fn expression_choices_match_python() -> BuildResult<()> {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("builder_oracle.json")).unwrap();
    let expected = oracle["selected_amplitude"]["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let observed = words(selected_amplitude)?;
    assert_eq!(observed, expected);
    packed_opcodes::report("selected_amplitude", &observed);
    Ok(())
}
