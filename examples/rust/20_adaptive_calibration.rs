// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive calibration within one shot and over a history of drifting shots.

use std::f64::consts::PI;

use cudaq_pulse::{
    Argument, BuildError, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Error, Expr, Kernel, MS, NS, NumericType, Param, RoundDirection, S, Target,
    classical::{
        calibration::{
            frequency_update, ramsey_probability, ramsey_setting, survival_probability, t1_update,
            t1_wait,
        },
        calibration_loop::{Estimate, EstimateLog, ParameterStore},
    },
    compile,
    simulation::{ClassicalHandler, CpuProgramOptions, SimOptions, simulate},
    system::drift::{OrnsteinUhlenbeck, QuditParameter, Telegraph},
    wire::Value as WireValue,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde::Deserialize;
use serde_json::Value;

const PULSE_NS: f64 = 20.0;
const WAIT_BOUNDS_NS: [f64; 2] = [10.0, 20_000.0];
const SHOTS: i64 = 6000;
const BLOCK: i64 = 150;

#[derive(Deserialize)]
struct Reference {
    control_system: Value,
    nominal: Model,
    bare_nominal_hz: f64,
    detuned: Model,
    aged: Model,
    branches: Vec<BranchReference>,
    shot_rng: Seed,
    estimates: Vec<Estimate>,
    store_version: usize,
    tracking_error_hz: f64,
    check_population: f64,
}

#[derive(Deserialize)]
struct Model {
    frequency_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    drive_scale: f64,
}

impl Model {
    fn program(&self) -> CpuProgramOptions<'_> {
        CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            qudit_frequency_hz: std::slice::from_ref(&self.frequency_hz),
            anharmonicity_hz: std::slice::from_ref(&self.anharmonicity_hz),
            t1_ns: std::slice::from_ref(&self.t1_ns),
            t2_ns: std::slice::from_ref(&self.t2_ns),
            thermal_populations: std::slice::from_ref(&self.thermal),
            drive_scale_rad_per_ns: std::slice::from_ref(&self.drive_scale),
            ..Default::default()
        }
    }
}

#[derive(Deserialize)]
struct BranchReference {
    levels: Vec<i64>,
    probability: f64,
    calls: Vec<CallReference>,
}

#[derive(Deserialize)]
struct CallReference {
    start_ns: f64,
    answer: [f64; 4],
}

#[derive(Deserialize)]
struct Seed {
    state: String,
    increment: String,
    first_draws: [f64; 4],
}

#[derive(Clone, Copy)]
struct Shots(u128, u128);

impl Shots {
    fn draw(&mut self) -> f64 {
        // PCG XSL-RR 128/64, starting from the seeded state recorded by Python.
        const MULTIPLIER: u128 = 47_026_247_687_942_121_848_144_207_491_837_523_525;
        self.0 = self.0.wrapping_mul(MULTIPLIER).wrapping_add(self.1);
        let word = (self.0 >> 64) as u64 ^ self.0 as u64;
        let rotation = (self.0 >> 122) as u32;
        (word.rotate_right(rotation) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn scalar(value: &WireValue) -> Result<f64, Error> {
    if let WireValue::F64(values) = value
        && let [value] = values.as_slice()
    {
        return Ok(*value);
    }
    Err(Error::InvalidSimulationInput(
        "expected one estimator number".into(),
    ))
}

fn estimator(values: &[WireValue]) -> Result<Vec<WireValue>, Error> {
    let [WireValue::U8(bits), mean, sigma, gap, phase] = values else {
        return Err(Error::InvalidSimulationInput(
            "invalid frequency estimator arguments".into(),
        ));
    };
    let [bit] = bits.as_slice() else {
        return Err(Error::InvalidSimulationInput(
            "expected one Ramsey result".into(),
        ));
    };
    let (mean, sigma) = frequency_update(
        scalar(mean)?,
        scalar(sigma)?,
        *bit != 0,
        scalar(gap)? + PULSE_NS,
        scalar(phase)?,
    )
    .map_err(|error| Error::InvalidSimulationInput(error.to_string()))?;
    let (wait, phase) = ramsey_setting(mean, sigma, 0.1, None);
    let [low, high] = WAIT_BOUNDS_NS;
    let gap = (wait - PULSE_NS).clamp(low, high);
    Ok([mean, sigma, gap, phase]
        .map(|value| WireValue::F64(vec![value]))
        .into())
}

fn binary_search(reference: &Reference, target: &Target) -> ExampleResult {
    let mut function = ClassicalFunction::new("frequency_estimator", 300.0);
    function.args = [vec![ClassicalType::Bits(1)], vec![ClassicalType::F64; 4]].concat();
    function.results = vec![ClassicalType::F64; 4];
    let clock = target.clock_ghz();
    let kernel = Kernel::new("binary_search", target, |k| {
        let q = k.qudit(0)?;
        let mut d = k.drive_line(&q)?;
        let mut r = k.readout_line(&q)?;
        let flip = k.square(NS.checked_scale(PULSE_NS)?, PI / PULSE_NS)?;
        let half = k.square(NS.checked_scale(PULSE_NS)?, PI / PULSE_NS / 2.0)?;
        let probe = k.square(NS.checked_scale(200.0)?, 0.05)?;
        let (wait, initial_phase) = ramsey_setting(0.0, 2e6, 0.1, None);
        let first = k.round_duration(
            (&mut d).into(),
            NS.checked_scale(wait - PULSE_NS)?,
            RoundDirection::Down,
        )?;
        let step = k.round_duration((&mut d).into(), 1_i64, RoundDirection::Up)?;
        let [low, high] = WAIT_BOUNDS_NS.map(|ns| (ns * clock).round() as i64);
        let mut mean = Expr::from(0.0);
        let mut sigma = Expr::from(2e6);
        let mut gap_ns = Expr::from(first as f64 / clock);
        let mut phase = Expr::from(initial_phase);
        k.drive(&mut d, half)?;
        k.wait(&mut d, first)?;
        k.shift_phase(d.tone(), PI - initial_phase)?;
        k.drive(&mut d, half)?;
        for _ in 0..2 {
            k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
            let bit = k.readout(&mut r, probe)?;
            let mut call = k.submit_classical(
                &function,
                &[
                    ClassicalArgument::Measurements(&[bit]),
                    ClassicalArgument::Numbers(&[mean]),
                    ClassicalArgument::Numbers(&[sigma]),
                    ClassicalArgument::Numbers(&[gap_ns]),
                    ClassicalArgument::Numbers(&[phase]),
                ],
            )?;
            let answer = k.wait_classical(&mut call, None)?;
            let [
                ClassicalAnswer::Number(next_mean),
                ClassicalAnswer::Number(next_sigma),
                ClassicalAnswer::Number(next_gap),
                ClassicalAnswer::Number(next_phase),
            ] = answer.answers.as_slice()
            else {
                return Err(BuildError::InvalidInput(
                    "frequency estimator must return four numbers",
                ));
            };
            mean = next_mean.clone();
            sigma = next_sigma.clone();
            phase = next_phase.clone();
            k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
            k.if_(bit, |k, excited| {
                if excited {
                    k.drive(&mut d, flip)?;
                }
                Ok(())
            })?;
            k.drive(&mut d, half)?;
            let nearest = (next_gap.clone() * clock).cast(NumericType::I64) + step / 2;
            let gap = (nearest.floor_div(step) * step).cast(NumericType::F64);
            k.variable_wait(&mut d, gap.clone(), low, Some(high))?;
            gap_ns = gap / clock;
            k.shift_phase(d.tone(), Expr::from(PI) - phase.clone())?;
            k.drive(&mut d, half)?;
        }
        k.sync(&mut [(&mut d).into(), (&mut r).into()])?;
        k.readout(&mut r, probe)?;
        Ok(())
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let result = simulate(
        &scheduled,
        &SimOptions {
            handlers: &[ClassicalHandler {
                function: &function.name,
                handle: &estimator,
            }],
            dt_ns: Some(0.25),
            program: reference.detuned.program(),
            ..Default::default()
        },
    )?;
    assert_eq!(result.branches.len(), reference.branches.len());
    println!("=== Frequency binary search in one shot ===");
    let mut branches = result.branches.iter().collect::<Vec<_>>();
    branches.sort_by(|a, b| b.probability.total_cmp(&a.probability));
    let mut mean = 0.0;
    for branch in branches {
        let expected = reference
            .branches
            .iter()
            .find(|entry| entry.levels == branch.levels)
            .unwrap();
        assert!(
            (branch.probability - expected.probability).abs() < 1e-5,
            "levels {:?}, Rust {}, Python {}",
            branch.levels,
            branch.probability,
            expected.probability
        );
        assert_eq!(branch.calls.len(), expected.calls.len());
        for (call, expected) in branch.calls.iter().zip(&expected.calls) {
            assert_eq!(call.start_ns, expected.start_ns);
            for (actual, expected) in call.answer.iter().zip(expected.answer) {
                close(scalar(actual)?, expected);
            }
        }
        let reply = branch.answers(&function.name).last().unwrap();
        let estimate = scalar(&reply[0])? / 1000.0;
        let sigma = scalar(&reply[1])? / 1000.0;
        mean += branch.probability * estimate;
        println!(
            "  outcomes {:?}  p = {:.3}  estimate {estimate:+7.0} +- {sigma:.0} kHz",
            branch.levels, branch.probability
        );
    }
    println!("  mean estimate over branches: {mean:+.0} kHz");
    Ok(())
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
        "Rust {actual}, Python {expected}"
    );
}

fn track_drift(reference: &Reference) -> ExampleResult {
    let t1 = Telegraph::seeded(21, 0, QuditParameter::T1Us, 0.25, S.checked_scale(2.0)?)?;
    let frequency = OrnsteinUhlenbeck::seeded(
        21,
        0,
        QuditParameter::FrequencyHz,
        100e3,
        S.checked_scale(5.0)?,
    )?;
    let mut shots = Shots(
        reference.shot_rng.state.parse()?,
        reference.shot_rng.increment.parse()?,
    );
    let mut early = shots;
    for expected in reference.shot_rng.first_draws {
        assert_eq!(early.draw().to_bits(), expected.to_bits());
    }
    let mut store = ParameterStore::new([
        ("alpha", 1.0),
        ("beta", 10_000.0),
        ("mean_hz", 0.0),
        ("sigma_hz", 1e6),
    ])?;
    let mut log = EstimateLog::new();
    for i in 0..SHOTS {
        let age = MS.checked_scale(i as f64)?;
        let true_t1 = t1.at(reference.nominal.t1_ns / 1000.0, &age)?;
        let offset = frequency.at(reference.bare_nominal_hz, &age)? - reference.bare_nominal_hz;
        let input = store.values(&["alpha", "beta", "mean_hz", "sigma_hz"])?;
        let [alpha, beta, mean, sigma] = input.as_slice() else {
            unreachable!()
        };
        let next_wait = t1_wait(*alpha, *beta, 1.0);
        let survived = shots.draw() < survival_probability(next_wait, true_t1);
        let (mut alpha, mut beta) = t1_update(*alpha, *beta, survived, next_wait)?;
        let (wait, phase) = ramsey_setting(*mean, *sigma, 0.1, Some(2000.0));
        let excited = shots.draw() < ramsey_probability(wait, phase, offset);
        let (mean, mut sigma) = frequency_update(*mean, *sigma, excited, wait, phase)?;
        if (i + 1) % BLOCK == 0 {
            log.record(Estimate {
                iteration: i,
                name: "t1_us".into(),
                value: beta / alpha / 1000.0,
                uncertainty: None,
                truth: Some(true_t1),
                time_s: Some(age.as_nanoseconds() / 1e9),
            });
            log.record(Estimate {
                iteration: i,
                name: "offset_hz".into(),
                value: mean,
                uncertainty: Some(sigma),
                truth: Some(offset),
                time_s: None,
            });
            beta = 2.0 * beta / alpha;
            alpha = 2.0;
            sigma = sigma.max(200e3);
        }
        store.update(
            [
                ("alpha", alpha),
                ("beta", beta),
                ("mean_hz", mean),
                ("sigma_hz", sigma),
            ],
            Some(i),
        )?;
    }
    assert_eq!(store.version(), reference.store_version);
    assert_eq!(log.len(), reference.estimates.len());
    for (actual, expected) in log.entries().iter().zip(&reference.estimates) {
        assert_eq!(
            (&actual.name, actual.iteration),
            (&expected.name, expected.iteration)
        );
        close(actual.value, expected.value);
        close(actual.truth.unwrap(), expected.truth.unwrap());
        for (left, right) in [
            (actual.time_s, expected.time_s),
            (actual.uncertainty, expected.uncertainty),
        ] {
            assert_eq!(left.is_some(), right.is_some());
            if let Some(left) = left {
                close(left, right.unwrap());
            }
        }
    }
    println!("\n=== Tracking a drifting quantum system between shots ===");
    for entry in log.series("t1_us").take(6) {
        println!(
            "  t = {:5.2} s  T1 estimate {:5.1} us  true {:5.1} us",
            entry.time_s.unwrap(),
            entry.value,
            entry.truth.unwrap()
        );
    }
    let split = reference.nominal.t1_ns * 0.625 / 1000.0;
    let right = log
        .series("t1_us")
        .filter(|entry| (entry.value > split) == (entry.truth.unwrap() > split))
        .count();
    println!(
        "  T1 state right in {right} of {} blocks of {BLOCK} shots",
        SHOTS / BLOCK
    );
    let tracking_error = log.tracking_error("offset_hz")?;
    close(tracking_error, reference.tracking_error_hz);
    println!(
        "  frequency tracking error (rms): {:.1} kHz",
        tracking_error / 1000.0
    );
    println!(
        "  store version {} after {SHOTS} iterations",
        store.version()
    );
    Ok(())
}

fn check_playback(reference: &Reference, target: &Target) -> ExampleResult {
    let t1_shot = Kernel::new("t1_shot", target, |k| {
        let q = k.qudit(0)?;
        let mut line = k.drive_line(&q)?;
        let flip = k.square(NS.checked_scale(PULSE_NS)?, PI / PULSE_NS)?;
        k.drive(&mut line, flip)?;
        let wait = Param::<i64>::new(0, "wait_ns");
        k.wait(&mut line, wait.expr() * target.clock_ghz() as i64)
    })?;
    let compiled = compile(&t1_shot, &CompileOptions::default())?;
    let point = compiled.lower(&[Argument::Integer(8000)])?;
    let full = simulate(
        &point,
        &SimOptions {
            program: reference.aged.program(),
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    let p = full.level_population(0, 1).unwrap();
    assert!(
        (p - reference.check_population).abs() < 1e-5,
        "Rust {p}, Python {}",
        reference.check_population
    );
    println!(
        "  check at 8 us: simulated P(1) = {p:.3}, from the true T1 {:.3}",
        survival_probability(8000.0 + PULSE_NS, reference.aged.t1_ns / 1000.0)
    );
    Ok(())
}

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../../tests/parity/adaptive_example.json"))?;
    let mut input: Value = serde_json::from_str(&transmon_target()?.canonical_json())?;
    input["control_system"] = reference.control_system.clone();
    let target = Target::from_json(input.to_string())?;
    binary_search(&reference, &target)?;
    track_drift(&reference)?;
    check_playback(&reference, &target)
}
