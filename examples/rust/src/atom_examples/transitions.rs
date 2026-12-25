// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a three-level atom on independent 0–1 and 1–2 carriers.

use std::f64::consts::PI;

use crate::ExampleResult;
use cudaq_pulse::{
    CompileOptions, Kernel, LineRole, PulseKind, Scheduled, Target, compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
};
use serde_json::Value;

const PI_NS: i64 = 100;
const DT_NS: f64 = 0.1;
const LEVELS: usize = 3;

fn populations(program: &Scheduled, initial_level: usize) -> ExampleResult<[f64; LEVELS]> {
    let mut initial = [Complex64::default(); LEVELS];
    initial[initial_level] = Complex64::new(1.0, 0.0);
    let result = simulate(
        program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[LEVELS as i64],
                // The native simulator uses NaN for a carrier per transition.
                anharmonicity_hz: &[f64::NAN],
                drive_scale_rad_per_ns: &[PI / PI_NS as f64],
                ..Default::default()
            },
            initial_state_vector: Some(&initial),
            dt_ns: Some(DT_NS),
            ..Default::default()
        },
    )?;
    Ok(std::array::from_fn(|level| {
        result.density.probability(level).expect("qutrit level")
    }))
}

fn rydberg_tone(target: &Target, duration: i64) -> ExampleResult<Scheduled> {
    // Supply the square duration when building this Rust kernel.
    let kernel = Kernel::new("rydberg_tone", target, |builder| {
        let atom = builder.qudit(0)?;
        let mut line = builder.drive_line(&atom)?;
        let rydberg = builder.transition_tone(&atom, LineRole::Drive, [1, 2])?;
        let wave = builder.square(duration, 1.0)?;
        builder.drive_with_tone(&mut line, wave, rydberg)
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

pub fn load() -> ExampleResult<(Target, Value)> {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/parity/transition_carriers.json"
    ))?;
    let target = Target::from_json(fixture["target"].to_string())?;
    let tones = target
        .line_tones(0, LineRole::Drive)
        .expect("atom drive line");
    assert_eq!(tones.default_transition, [0, 1]);
    assert_eq!(tones.frequencies_hz.get(&[0, 1]), Some(&0.0));
    assert_eq!(tones.frequencies_hz.get(&[1, 2]), Some(&0.0));

    Ok((target, fixture))
}

// [docs:transition_pulses]
pub fn print_populations(target: &Target, fixture: &Value) -> ExampleResult {
    let to_rydberg = Kernel::new("to_rydberg", target, |builder| {
        let atom = builder.qudit(0)?;
        let mut line = builder.drive_line(&atom)?;
        let wave = builder.square(PI_NS, 1.0)?;
        builder.drive(&mut line, wave)?;
        let rydberg = builder.transition_tone(&atom, LineRole::Drive, [1, 2])?;
        builder.drive_with_tone(&mut line, wave, rydberg)
    })?;
    let to_rydberg = compile(&to_rydberg, &CompileOptions::default())?.lower(&[])?;
    let cases = [
        ("pi on 0–1, then pi on 1–2", to_rydberg, 0),
        ("pi on 1–2 alone, from 0", rydberg_tone(target, PI_NS)?, 0),
        ("pi/2 on 1–2, from 1", rydberg_tone(target, PI_NS / 2)?, 1),
    ];

    for (index, (name, program, initial_level)) in cases.into_iter().enumerate() {
        let expected = &fixture["cases"][index];
        let scheduled: Vec<_> = program
            .detail()?
            .pulses
            .iter()
            .map(|pulse| {
                assert_eq!(pulse.kind, PulseKind::Drive);
                [
                    pulse.qudit.expect("physical carrier"),
                    pulse.start_cycles.expect("scheduled start"),
                    pulse.duration_cycles.expect("scheduled duration"),
                ]
            })
            .collect();
        let windows: Vec<[i64; 3]> = serde_json::from_value(expected["windows"].clone())?;
        assert_eq!(scheduled, windows, "{name}");
        let python: [f64; LEVELS] = serde_json::from_value(expected["populations"].clone())?;
        let actual = populations(&program, initial_level)?;
        for (level, (actual, python)) in actual.into_iter().zip(python).enumerate() {
            assert!(
                (actual - python).abs() <= 1e-9,
                "{name}, level {level}: {actual} vs Python {python}"
            );
        }
        let [p0, p1, p2] = actual;
        println!("{name:27} P(0, 1, 2) = {p0:.4} {p1:.4} {p2:.4}");
    }
    Ok(())
}
// [/docs:transition_pulses]
