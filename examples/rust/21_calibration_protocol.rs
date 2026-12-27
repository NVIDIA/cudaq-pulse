// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-shot calibration chain and frequency binary search on the CPU.

use std::{collections::BTreeMap, f64::consts::PI};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, DriveLine, Error, EventKind, Expr, Measurement, NumericType, ReadoutLine,
    RoundDirection, Scheduled, Target,
    classical::calibration::{
        AdaptiveT1Step, adaptive_t1_wait, binary_search_phase, binary_search_update,
        binary_search_wait, count_ones, decay_time, pi_train_amplitude, ramsey_detuning,
        sparse_phase,
    },
    classical::emulation::LinkSelector,
    compile,
    controller::{ControllerUsage, OpCounts, OperationObservations},
    kernel,
    simulation::{
        Branch, BranchCoverage, ClassicalHandler, Complex64, CpuProgramOptions, ReadoutAssignment,
        SimOptions, SimulationResult, simulate,
    },
    wire::Value,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde::Deserialize;
use serde_json::Value as Json;

const CLOCK: f64 = 2.0;
const PULSE: i64 = 40;
const READOUT: i64 = 600;
const PI_AMPLITUDE: f64 = PI / 20.0;
const READOUT_AMPLITUDE: f64 = 0.05;
const SHOTS_PER_SETTING: usize = 50;
const TRAIN: i64 = 21;
const RAMSEY_GAP: i64 = 4000 - PULSE;
const FIRST_DELAY: i64 = 32;
const MAX_WAIT: i64 = 2_000_000;
const T1_WAIT_SCALE: f64 = 0.51;
const T1_WAIT_BOUNDS: [f64; 2] = [FIRST_DELAY as f64, MAX_WAIT as f64];
const SETTLE: i64 = 200_000;
const TRACKER_SHOTS: usize = 50;
const SEARCH_ROUNDS: usize = 15;
const MAX_SEARCH_GAP: i64 = 40_000;
const COHERENCE_NS: f64 = 10_000.0;
const INITIAL_SIGMA_HZ: f64 = 1e6;

#[derive(Deserialize)]
struct Reference {
    control_system: Json,
    chain: ChainReference,
    search: Vec<SearchReference>,
    usage: UsageReference,
}

#[derive(Deserialize)]
struct Device {
    frequency_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    drive_scale: f64,
    assignment: [[f64; 2]; 2],
}

#[derive(Deserialize)]
struct ChainReference {
    device: Device,
    readouts: usize,
    calls_count: usize,
    segments: usize,
    static_end: i64,
    calls: Vec<ReferenceCall>,
}

#[derive(Deserialize)]
struct SearchReference {
    seed: u64,
    offset: f64,
    device: Device,
    calls: Vec<ReferenceCall>,
}

#[derive(Deserialize)]
struct ReferenceCall {
    name: String,
    start_ns: f64,
    args: Vec<ReferenceInput>,
    answer: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReferenceInput {
    Bits(Vec<u8>),
    Number(f64),
}

#[derive(Deserialize)]
struct UsageReference {
    clock_ghz: f64,
    processor_calls_per_shot: usize,
    processor_bytes_per_shot: usize,
    processor_peak_concurrent_calls: i64,
    cycles_per_op: BTreeMap<String, usize>,
    functions: Vec<FunctionUsage>,
    links: Vec<LinkReference>,
    slow_violations: Vec<UsageViolation>,
}

#[derive(Debug, Deserialize, Eq, PartialEq)]
struct LinkReference {
    link: String,
    controller: Option<usize>,
    calls_per_shot: usize,
    busy_cycles: i64,
    peak_slots_used: i64,
    slots: usize,
    largest_message_bytes: usize,
    slot_bytes: usize,
    bytes_per_shot: usize,
    min_slack_cycles: Option<i64>,
}

#[derive(Deserialize)]
struct FunctionUsage {
    function: String,
    link: Json,
    operations: BTreeMap<String, usize>,
    iterations: usize,
    op_count: usize,
    state_bytes: usize,
    request_bytes: usize,
    answer_bytes: usize,
    compute_cycles: usize,
    max_latency_ns: f64,
    calls_per_shot: usize,
}

#[derive(Deserialize)]
struct UsageViolation {
    #[serde(rename = "where")]
    where_: String,
    limit: String,
    value: f64,
    most: f64,
    unit: String,
}

fn declaration(
    name: &str,
    latency: f64,
    bits: &[usize],
    numeric: usize,
    results: usize,
) -> ClassicalFunction {
    let mut function = ClassicalFunction::new(name, latency);
    function
        .args
        .extend(bits.iter().copied().map(ClassicalType::Bits));
    function
        .args
        .extend(std::iter::repeat_n(ClassicalType::F64, numeric));
    function.results = vec![ClassicalType::F64; results];
    function
}

#[kernel(helper)]
fn submit<const N: usize>(
    function: &ClassicalFunction,
    arguments: &[ClassicalArgument<'_>],
) -> BuildResult<[Expr; N]> {
    let mut request = submit_classical(function, arguments)?;
    let reply = wait_classical(&mut request, None)?;
    let values = reply
        .answers
        .into_iter()
        .map(|answer| match answer {
            ClassicalAnswer::Number(value) => Ok(value),
            _ => Err(BuildError::InvalidInput(
                "the estimator must return numbers",
            )),
        })
        .collect::<BuildResult<Vec<_>>>()?;
    values
        .try_into()
        .map_err(|_| BuildError::InvalidInput("wrong estimator result count"))
}

fn invalid(reason: &str) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

fn number(value: &Value) -> Result<f64, Error> {
    if let Value::F64(values) = value {
        if let [number] = values.as_slice() {
            return Ok(*number);
        }
    }
    Err(invalid("expected one estimator number"))
}

fn bits(value: &Value) -> Result<&[u8], Error> {
    if let Value::U8(values) = value {
        return Ok(values);
    }
    Err(invalid("expected an estimator readout field"))
}

fn fraction(value: &Value) -> Result<f64, Error> {
    let bits = bits(value)?;
    Ok(count_ones(bits) as f64 / bits.len() as f64)
}

fn reply(values: impl IntoIterator<Item = f64>) -> Vec<Value> {
    values
        .into_iter()
        .map(|value| Value::F64(vec![value]))
        .collect()
}

fn next_wait(shape: f64, rate: f64) -> f64 {
    adaptive_t1_wait(shape, rate, T1_WAIT_SCALE).clamp(T1_WAIT_BOUNDS[0], T1_WAIT_BOUNDS[1])
}

fn t1_step(arguments: &[Value]) -> Result<AdaptiveT1Step, Error> {
    let [outcome, shape, rate, wait, err10, err01] = arguments else {
        return Err(invalid("expected the adaptive T1 inputs"));
    };
    let [outcome] = bits(outcome)? else {
        return Err(invalid("expected one T1 outcome"));
    };
    Ok(AdaptiveT1Step {
        shape: number(shape)?,
        rate: number(rate)?,
        excited: *outcome != 0,
        wait_ns: number(wait)?,
        error_1to0: number(err10)?,
        error_0to1: number(err01)?,
    })
}

fn search_setting(mean: f64, sigma: f64, step: f64) -> (f64, f64) {
    let cycles = (binary_search_wait(sigma, COHERENCE_NS) * CLOCK - PULSE as f64)
        .clamp(PULSE as f64, MAX_SEARCH_GAP as f64);
    let cycles = step * (cycles / step + 0.5).floor();
    let phase = binary_search_phase(mean, (cycles + PULSE as f64) / CLOCK);
    (cycles, phase)
}

fn estimate(name: &str, arguments: &[Value]) -> Result<Vec<Value>, Error> {
    let values = match (name, arguments) {
        ("assignment_errors", [ground, excited]) => {
            reply([1.0 - fraction(excited)?, fraction(ground)?])
        }
        ("ramsey_estimator", [minus, zero, plus, mean]) => {
            let (phase, sigma) = sparse_phase(
                fraction(minus)?,
                fraction(zero)?,
                fraction(plus)?,
                SHOTS_PER_SETTING,
            );
            reply([
                ramsey_detuning(number(mean)?, phase, 2000.0),
                sigma / (2.0 * PI * 2000.0 * 1e-9),
            ])
        }
        ("amplitude_estimator", [minus, zero, plus, amplitude]) => {
            let (phase, sigma) = sparse_phase(
                fraction(minus)?,
                fraction(zero)?,
                fraction(plus)?,
                SHOTS_PER_SETTING,
            );
            reply([
                pi_train_amplitude(number(amplitude)?, phase, TRAIN as usize),
                sigma / (TRAIN as f64 * PI),
            ])
        }
        ("decay_spacing", [t1]) => {
            reply([number(t1)?.clamp(64.0, (MAX_WAIT - FIRST_DELAY) as f64 / 3.0)])
        }
        ("decay_estimator", [first, second, third, spacing, prior]) => {
            let (t1, sigma, valid) = decay_time(
                fraction(first)?,
                fraction(second)?,
                fraction(third)?,
                number(spacing)?,
                SHOTS_PER_SETTING,
            );
            let prior = number(prior)?;
            reply(if valid { [t1, sigma] } else { [prior, prior] })
        }
        ("first_wait", [shape, rate]) => reply([next_wait(number(shape)?, number(rate)?)]),
        ("adaptive_t1", arguments) => {
            reply(t1_step(arguments)?.evaluate(T1_WAIT_SCALE, T1_WAIT_BOUNDS))
        }
        ("search_step", [pair, mean, sigma, wait, timestep]) => {
            let [latest, previous] = bits(pair)? else {
                return Err(invalid("expected consecutive Ramsey outcomes"));
            };
            let outcome = if latest == previous { -1 } else { 1 };
            let (mean, sigma) = binary_search_update(
                number(mean)?,
                number(sigma)?,
                outcome,
                (number(wait)? + PULSE as f64) / CLOCK,
                -0.02,
                0.6,
                COHERENCE_NS,
            );
            let (wait, phase) = search_setting(mean, sigma, number(timestep)?);
            reply([mean, sigma, wait, phase])
        }
        _ => return Err(invalid("unexpected controller estimator arguments")),
    };
    Ok(values)
}

enum Reset {
    Passive,
    Active(Expr),
}

#[kernel(helper)]
fn read_and_reset(lines: &mut CalibrationLines, reset: Reset) -> BuildResult<Measurement> {
    inline(calibration_sync(lines))?;
    let measured = inline(calibration_read(lines))?;
    inline(calibration_sync(lines))?;
    let amplitude = match reset {
        Reset::Passive => {
            wait(&mut lines.drive, SETTLE)?;
            return Ok(measured);
        }
        Reset::Active(amplitude) => amplitude,
    };
    if measured {
        inline(calibration_drive(lines, amplitude.clone()))?;
    }
    Ok(measured)
}

fn aligned(wait: Expr, step: i64) -> Expr {
    (((wait.cast(NumericType::I64) + step / 2).floor_div(step)) * step).cast(NumericType::F64)
}

struct CalibrationLines {
    drive: DriveLine,
    readout: ReadoutLine,
    step: i64,
}

#[kernel(helper)]
fn calibration_lines() -> BuildResult<CalibrationLines> {
    let q = qudit(0)?;
    let mut drive = drive_line(&q)?;
    let readout = readout_line(&q)?;
    let step = round_duration((&mut drive).into(), 1_i64, RoundDirection::Up)?;
    Ok(CalibrationLines {
        drive,
        readout,
        step,
    })
}

#[kernel(helper)]
fn calibration_drive(lines: &mut CalibrationLines, amplitude: impl Into<Expr>) -> BuildResult<()> {
    let pulse = square(PULSE, amplitude)?;
    drive(&mut lines.drive, pulse)
}

#[kernel(helper)]
fn calibration_read(lines: &mut CalibrationLines) -> BuildResult<Measurement> {
    let probe = square(READOUT, READOUT_AMPLITUDE)?;
    readout(&mut lines.readout, probe)
}

#[kernel(helper)]
fn calibration_sync(lines: &mut CalibrationLines) -> BuildResult<()> {
    sync(&mut lines.drive, &mut lines.readout)
}

#[kernel(helper)]
fn assignment(lines: &mut CalibrationLines) -> BuildResult<[Expr; 2]> {
    let function = declaration("assignment_errors", 500.0, &[SHOTS_PER_SETTING; 2], 0, 2);
    wait(&mut lines.drive, SETTLE)?;
    let mut ground = Vec::with_capacity(SHOTS_PER_SETTING);
    let mut excited = Vec::with_capacity(SHOTS_PER_SETTING);
    for _ in 0..SHOTS_PER_SETTING {
        ground.push(inline(read_and_reset(lines, Reset::Passive))?);
        inline(calibration_drive(lines, PI_AMPLITUDE))?;
        excited.push(inline(read_and_reset(lines, Reset::Passive))?);
    }
    inline(submit(
        &function,
        &[
            ClassicalArgument::Measurements(&ground),
            ClassicalArgument::Measurements(&excited),
        ],
    ))
}

#[kernel(helper)]
fn ramsey(lines: &mut CalibrationLines) -> BuildResult<[Expr; 2]> {
    let function = declaration("ramsey_estimator", 1000.0, &[SHOTS_PER_SETTING; 3], 1, 2);
    let mut settings = std::array::from_fn::<_, 3, _>(|_| Vec::with_capacity(SHOTS_PER_SETTING));
    let tone = lines.drive.tone();
    let pi = Expr::from(PI_AMPLITUDE);
    for _ in 0..SHOTS_PER_SETTING {
        for (measurements, phase) in settings.iter_mut().zip([-PI / 2.0, 0.0, PI / 2.0]) {
            let shift = PI - phase;
            inline(calibration_drive(lines, PI_AMPLITUDE * 0.5))?;
            wait(&mut lines.drive, RAMSEY_GAP)?;
            shift_phase(tone, shift)?;
            inline(calibration_drive(lines, PI_AMPLITUDE * 0.5))?;
            shift_phase(tone, -shift)?;
            measurements.push(inline(read_and_reset(lines, Reset::Active(pi.clone())))?);
        }
    }
    let [minus, zero, plus] = settings;
    inline(submit(
        &function,
        &[
            ClassicalArgument::Measurements(&minus),
            ClassicalArgument::Measurements(&zero),
            ClassicalArgument::Measurements(&plus),
            ClassicalArgument::Numbers(&[Expr::from(0.0)]),
        ],
    ))
}

#[kernel(helper)]
fn amplitude(
    lines: &mut CalibrationLines,
    amplitude: Expr,
    pulses: i64,
    pi: &Expr,
) -> BuildResult<[Expr; 2]> {
    let function = declaration("amplitude_estimator", 1000.0, &[SHOTS_PER_SETTING; 3], 1, 2);
    let variation = 0.5 / TRAIN as f64;
    let mut settings = std::array::from_fn::<_, 3, _>(|_| Vec::with_capacity(SHOTS_PER_SETTING));
    for _ in 0..SHOTS_PER_SETTING {
        for (measurements, scale) in
            settings
                .iter_mut()
                .zip([1.0 - variation, 1.0, 1.0 + variation])
        {
            // The equal square pulses are contiguous on one tone, so their
            // envelope is one square with the sum of their durations.
            let pulse = square(PULSE * pulses, amplitude.clone() * scale)?;
            drive(&mut lines.drive, pulse)?;
            measurements.push(inline(read_and_reset(lines, Reset::Active(pi.clone())))?);
        }
    }
    let [minus, zero, plus] = settings;
    inline(submit(
        &function,
        &[
            ClassicalArgument::Measurements(&minus),
            ClassicalArgument::Measurements(&zero),
            ClassicalArgument::Measurements(&plus),
            ClassicalArgument::Numbers(&[amplitude]),
        ],
    ))
}

#[kernel(helper)]
fn decay(lines: &mut CalibrationLines, pi: &Expr) -> BuildResult<[Expr; 2]> {
    let spacing_fn = declaration("decay_spacing", 200.0, &[], 1, 1);
    let function = declaration("decay_estimator", 1000.0, &[SHOTS_PER_SETTING; 3], 2, 2);
    let prior = Expr::from(40_000.0);
    let [spacing] = inline(submit(
        &spacing_fn,
        &[ClassicalArgument::Numbers(std::slice::from_ref(&prior))],
    ))?;
    let spacing = aligned(spacing, lines.step);
    let mut settings = std::array::from_fn::<_, 3, _>(|_| Vec::with_capacity(SHOTS_PER_SETTING));
    for _ in 0..SHOTS_PER_SETTING {
        for (measurements, multiplier) in settings.iter_mut().zip([0.0, 1.0, 3.0]) {
            inline(calibration_drive(lines, pi.clone()))?;
            if multiplier == 0.0 {
                wait(&mut lines.drive, FIRST_DELAY)?;
            } else {
                let wait = spacing.clone() * multiplier + FIRST_DELAY as f64;
                variable_wait(&mut lines.drive, wait, FIRST_DELAY, Some(MAX_WAIT))?;
            }
            measurements.push(inline(read_and_reset(lines, Reset::Active(pi.clone())))?);
        }
    }
    let [first, second, third] = settings;
    inline(submit(
        &function,
        &[
            ClassicalArgument::Measurements(&first),
            ClassicalArgument::Measurements(&second),
            ClassicalArgument::Measurements(&third),
            ClassicalArgument::Numbers(&[spacing]),
            ClassicalArgument::Numbers(&[prior]),
        ],
    ))
}

#[kernel(helper)]
fn track_t1(
    lines: &mut CalibrationLines,
    pi: &Expr,
    t1: Expr,
    errors: [Expr; 2],
) -> BuildResult<()> {
    let first_fn = declaration("first_wait", 200.0, &[], 2, 1);
    let step_fn = declaration("adaptive_t1", 2000.0, &[1], 5, 3);
    let mut shape = Expr::from(3.0);
    let mut rate = t1 * 3.0;
    let [mut wait] = inline(submit(
        &first_fn,
        &[
            ClassicalArgument::Numbers(&[shape.clone()]),
            ClassicalArgument::Numbers(&[rate.clone()]),
        ],
    ))?;
    for _ in 0..TRACKER_SHOTS {
        let played = aligned(wait, lines.step);
        inline(calibration_drive(lines, pi.clone()))?;
        variable_wait(
            &mut lines.drive,
            played.clone(),
            FIRST_DELAY,
            Some(MAX_WAIT),
        )?;
        let measurement = inline(read_and_reset(lines, Reset::Passive))?;
        [shape, rate, wait] = inline(submit(
            &step_fn,
            &[
                ClassicalArgument::Measurements(&[measurement]),
                ClassicalArgument::Numbers(&[shape]),
                ClassicalArgument::Numbers(&[rate]),
                ClassicalArgument::Numbers(&[played]),
                ClassicalArgument::Numbers(&[errors[0].clone()]),
                ClassicalArgument::Numbers(&[errors[1].clone()]),
            ],
        ))?;
    }
    Ok(())
}

#[kernel]
fn calibration_chain() -> BuildResult<()> {
    let mut lines = inline(calibration_lines())?;
    let errors = inline(assignment(&mut lines))?;
    let [detuning, _] = inline(ramsey(&mut lines))?;
    shift_frequency(lines.drive.tone(), detuning)?;
    let nominal = Expr::from(PI_AMPLITUDE);
    let [pi, _] = inline(amplitude(&mut lines, nominal.clone(), TRAIN, &nominal))?;
    inline(amplitude(&mut lines, pi.clone() * 0.5, 2 * TRAIN, &pi))?;
    let [t1, _] = inline(decay(&mut lines, &pi))?;
    inline(track_t1(&mut lines, &pi, t1, errors))
}

fn schedule_calibration_chain(target: &Target) -> ExampleResult<Scheduled> {
    let kernel = calibration_chain(target)?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

#[kernel]
fn binary_search() -> BuildResult<()> {
    let function = declaration("search_step", 2000.0, &[2], 4, 4);
    let mut lines = inline(calibration_lines())?;
    let mut previous = inline(calibration_read(&mut lines))?;
    inline(calibration_sync(&mut lines))?;
    let step = lines.step as f64;
    let (first, initial_phase) = search_setting(0.0, INITIAL_SIGMA_HZ, step);
    let mut mean = Expr::from(0.0);
    let mut sigma = Expr::from(INITIAL_SIGMA_HZ);
    let mut wait = Expr::from(first);
    let tone = lines.drive.tone();
    inline(calibration_drive(&mut lines, PI_AMPLITUDE * 0.5))?;
    wait(&mut lines.drive, first as i64)?;
    shift_phase(tone, PI - initial_phase)?;
    inline(calibration_drive(&mut lines, PI_AMPLITUDE * 0.5))?;
    for i in 0..SEARCH_ROUNDS {
        inline(calibration_sync(&mut lines))?;
        let current = inline(calibration_read(&mut lines))?;
        let phase;
        [mean, sigma, wait, phase] = inline(submit(
            &function,
            &[
                ClassicalArgument::Measurements(&[current, previous]),
                ClassicalArgument::Numbers(&[mean]),
                ClassicalArgument::Numbers(&[sigma]),
                ClassicalArgument::Numbers(&[wait]),
                ClassicalArgument::Numbers(&[Expr::from(step)]),
            ],
        ))?;
        previous = current;
        if i + 1 < SEARCH_ROUNDS {
            inline(calibration_sync(&mut lines))?;
            inline(calibration_drive(&mut lines, PI_AMPLITUDE * 0.5))?;
            variable_wait(&mut lines.drive, wait.clone(), PULSE, Some(MAX_SEARCH_GAP))?;
            shift_phase(tone, Expr::from(PI) - phase.clone())?;
            inline(calibration_drive(&mut lines, PI_AMPLITUDE * 0.5))?;
        }
    }
    Ok(())
}

fn schedule_binary_search(target: &Target) -> ExampleResult<Scheduled> {
    let kernel = binary_search(target)?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}

fn run(
    program: &Scheduled,
    device: &Device,
    seed: u64,
    names: &[&str],
) -> ExampleResult<SimulationResult> {
    let callbacks: Vec<_> = names
        .iter()
        .map(|&name| move |args: &[Value]| estimate(name, args))
        .collect();
    let handlers: Vec<_> = names
        .iter()
        .zip(&callbacks)
        .map(|(&function, handle)| ClassicalHandler { function, handle })
        .collect();
    let assignment = [&device.assignment[0][..], &device.assignment[1][..]];
    let ratio = device.thermal / (1.0 - device.thermal);
    let weights = [1.0, ratio, ratio * ratio];
    let norm = weights.iter().sum::<f64>();
    let mut initial_density = [Complex64::default(); 9];
    for (level, weight) in weights.into_iter().enumerate() {
        initial_density[level * 4].real = weight / norm;
    }
    Ok(simulate(
        program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                qudit_frequency_hz: std::slice::from_ref(&device.frequency_hz),
                anharmonicity_hz: std::slice::from_ref(&device.anharmonicity_hz),
                t1_ns: std::slice::from_ref(&device.t1_ns),
                t2_ns: std::slice::from_ref(&device.t2_ns),
                thermal_populations: std::slice::from_ref(&device.thermal),
                drive_scale_rad_per_ns: std::slice::from_ref(&device.drive_scale),
                initial_density: &initial_density,
                ..Default::default()
            },
            shots_count: Some(1),
            // Set the step for each interval between stops. The native default
            // derives its step count from the whole scheduled program.
            dt_ns: Some(0.25),
            seed: Some(seed),
            branches: BranchCoverage::Sampled,
            readout_assignments: &[ReadoutAssignment {
                qudit: 0,
                probabilities: &assignment,
            }],
            handlers: &handlers,
            ..Default::default()
        },
    )?)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
        "Rust {actual}, Python {expected}"
    );
}

fn check_calls(branch: &Branch, expected: &[ReferenceCall]) -> ExampleResult {
    assert_eq!(branch.calls.len(), expected.len());
    for (index, (call, expected)) in branch.calls.iter().zip(expected).enumerate() {
        assert_eq!(call.function, expected.name);
        assert!(call.in_time);
        assert_eq!(
            call.start_ns, expected.start_ns,
            "call {index} ({})",
            call.function
        );
        assert_eq!(call.arguments.len(), expected.args.len());
        for (argument, expected) in call.arguments.iter().zip(&expected.args) {
            match expected {
                ReferenceInput::Bits(expected) => {
                    assert_eq!(
                        bits(argument)?,
                        expected,
                        "call {index} ({})",
                        call.function
                    );
                }
                ReferenceInput::Number(expected) => close(number(argument)?, *expected),
            }
        }
        assert_eq!(call.answer.len(), expected.answer.len());
        for (answer, expected) in call.answer.iter().zip(&expected.answer) {
            close(number(answer)?, *expected);
        }
    }
    Ok(())
}

fn show_chain(branch: &Branch) -> ExampleResult {
    let assignment = branch.answers("assignment_errors").next().unwrap();
    let detuning = branch.answers("ramsey_estimator").next().unwrap();
    let amplitudes = branch.answers("amplitude_estimator").collect::<Vec<_>>();
    let decay = branch.answers("decay_estimator").next().unwrap();
    let tracked = branch.answers("adaptive_t1").last().unwrap();
    println!(
        "  readout errors            {:.3}, {:.3}",
        number(&assignment[0])?,
        number(&assignment[1])?
    );
    println!(
        "  detuning (kHz)            {:.4}",
        number(&detuning[0])? / 1000.0
    );
    println!(
        "  pi amplitude              {:.4}",
        number(&amplitudes[0][0])?
    );
    println!(
        "  pi/2 amplitude            {:.4}",
        number(&amplitudes[1][0])?
    );
    println!(
        "  T1, decay estimator (us)  {:.4}",
        number(&decay[0])? / CLOCK / 1000.0
    );
    println!(
        "  T1, adaptive (us)         {:.4}",
        number(&tracked[1])? / number(&tracked[0])? / CLOCK / 1000.0
    );
    Ok(())
}

fn show_usage(usage: &UsageReference, branch: &Branch) {
    println!("\n=== What the estimators cost the controller ===");
    // The callback bodies are opaque to the Rust compiler. Use the portable operation
    // profiles from the controller's Python analysis and count calls on the Rust path.
    println!("  Python operation profiles at {} GHz", usage.clock_ghz);
    let mut slow = Vec::new();
    for function in &usage.functions {
        let name = function.function.split("__").next().unwrap();
        let calls = branch.answers(name).count();
        assert_eq!(calls, function.calls_per_shot);
        let cycles = function
            .operations
            .iter()
            .map(|(kind, count)| {
                let count = if kind == "add" || kind == "branch" {
                    count - function.iterations
                } else {
                    *count
                };
                count * usage.cycles_per_op[kind]
            })
            .sum::<usize>()
            + function.iterations * usage.cycles_per_op["loop"];
        assert_eq!(cycles, function.compute_cycles);
        let duration = cycles as f64 / usage.clock_ghz;
        assert!(duration <= function.max_latency_ns);
        println!(
            "  {name:21} {:3} ops {:3} B state {:4.0} / {:4.0} ns {calls:2} calls ({} B per call)",
            function.op_count,
            function.state_bytes,
            duration,
            function.max_latency_ns,
            function.request_bytes + function.answer_bytes,
        );
        let slow_cycles = cycles + function.operations["exp"] * (400 - usage.cycles_per_op["exp"]);
        let slow_ns = slow_cycles as f64 / usage.clock_ghz;
        if slow_ns > function.max_latency_ns {
            slow.push((function, slow_ns));
        }
    }
    assert_eq!(slow.len(), usage.slow_violations.len());
    println!("  with exp at 400 cycles:");
    for ((function, slow_ns), expected) in slow.iter().zip(&usage.slow_violations) {
        assert_eq!(function.function, expected.where_);
        assert_eq!(expected.limit, "max_latency_ns");
        assert_eq!(expected.unit, "ns");
        close(*slow_ns, expected.value);
        close(function.max_latency_ns, expected.most);
        println!(
            "  {} uses {slow_ns:.0} ns of a {:.0} ns budget",
            function.function, function.max_latency_ns
        );
    }
}

fn verify_measured_usage(report: &ControllerUsage, oracle: &UsageReference) -> ExampleResult {
    let [processor] = report.processors.as_slice() else {
        return Err(invalid("expected one calibration processor").into());
    };
    assert_eq!(processor.clock_ghz, oracle.clock_ghz);
    assert_eq!((processor.controller, processor.processor), (0, 0));
    assert_eq!(processor.calls_per_shot()?, oracle.processor_calls_per_shot);
    assert_eq!(processor.bytes_per_shot()?, oracle.processor_bytes_per_shot);
    assert_eq!(
        processor.peak_concurrent_calls,
        oracle.processor_peak_concurrent_calls
    );
    assert!(report.off_board.is_empty());
    for row in &processor.functions {
        let expected = oracle
            .functions
            .iter()
            .find(|expected| expected.function.split("__").next() == Some(row.function.as_str()))
            .ok_or_else(|| invalid("missing classical function reference"))?;
        match row.link_selector() {
            LinkSelector::Id(id) => assert_eq!(expected.link.as_i64(), Some(id)),
            LinkSelector::Name(name) => assert_eq!(expected.link.as_str(), Some(name)),
        }
        assert_eq!(
            (
                row.calls_per_shot,
                row.request_bytes,
                row.answer_bytes,
                row.max_latency_ns
            ),
            (
                expected.calls_per_shot,
                expected.request_bytes,
                expected.answer_bytes,
                Some(expected.max_latency_ns)
            ),
        );
        if row.function == "adaptive_t1" {
            let measured = row
                .observed
                .as_ref()
                .ok_or_else(|| invalid("missing adaptive T1 observations"))?;
            assert_eq!(measured.paths, expected.calls_per_shot);
            // Counts are measured from the Rust callback on the matched reference trace.
            assert_eq!(
                (measured.operations.total(), measured.compute_cycles),
                (86, 182)
            );
            assert_eq!(measured.compute_ns, 728.0);
        }
    }
    assert_eq!(processor.functions.len(), oracle.functions.len());
    let links: Vec<_> = report
        .links
        .iter()
        .map(|row| LinkReference {
            link: row.name.clone().unwrap_or_else(|| row.link.to_string()),
            controller: row.controller,
            calls_per_shot: row.calls_per_shot,
            busy_cycles: row.busy_cycles,
            peak_slots_used: row.peak_slots_used,
            slots: row.slots,
            largest_message_bytes: row.largest_message_bytes,
            slot_bytes: row.slot_bytes,
            bytes_per_shot: row.bytes_per_shot,
            min_slack_cycles: row.min_slack_cycles,
        })
        .collect();
    assert_eq!(links, oracle.links);
    Ok(())
}

// [docs:measured_t1_usage]
fn show_measured_t1_usage(
    chain: &Scheduled,
    paths: &[OpCounts],
    python_usage: &UsageReference, // docs:hide
) -> ExampleResult {
    let report = chain.controller_usage(&[OperationObservations {
        function: "adaptive_t1",
        paths,
    }])?;
    verify_measured_usage(&report, python_usage)?; // docs:hide
    let [processor] = report.processors.as_slice() else {
        return Err(invalid("expected one calibration processor").into());
    };
    let step = processor
        .functions
        .iter()
        .find(|row| row.function == "adaptive_t1")
        .ok_or_else(|| invalid("missing adaptive T1 usage"))?;
    let measured = step
        .observed
        .as_ref()
        .ok_or_else(|| invalid("missing adaptive T1 observations"))?;
    let [link] = report.links.as_slice() else {
        return Err(invalid("expected one calibration link").into());
    };
    println!(
        "{} calls, {} request bytes and {} answer bytes per call",
        step.calls_per_shot, step.request_bytes, step.answer_bytes
    );
    println!(
        "Most expensive of {} observed paths: {} operations, {} cycles, {:.0} ns at {} GHz",
        measured.paths,
        measured.operations.total(),
        measured.compute_cycles,
        measured.compute_ns,
        processor.clock_ghz
    );
    println!(
        "Peak concurrent processor calls: {}",
        processor.peak_concurrent_calls
    );
    println!(
        "{} link: {} calls, {} of {} slots, {} bytes per shot",
        link.name.as_deref().unwrap_or("unnamed"),
        link.calls_per_shot,
        link.peak_slots_used,
        link.slots,
        link.bytes_per_shot
    );
    Ok(())
}
// [/docs:measured_t1_usage]

fn calibration_reference() -> ExampleResult<(Reference, Target)> {
    let reference: Reference =
        serde_json::from_str(include_str!("../../tests/parity/calibration_protocol.json"))?;
    let mut input: Json = serde_json::from_str(&transmon_target()?.canonical_json())?;
    input["control_system"] = reference.control_system.clone();
    Ok((reference, Target::from_json(input.to_string())?))
}

pub fn measured_usage_example() -> ExampleResult {
    let (reference, target) = calibration_reference()?;
    let chain = schedule_calibration_chain(&target)?;
    let mut paths = Vec::new();
    for call in reference
        .chain
        .calls
        .iter()
        .filter(|call| call.name == "adaptive_t1")
    {
        let arguments: Vec<_> = call
            .args
            .iter()
            .map(|value| match value {
                ReferenceInput::Bits(bits) => Value::U8(bits.clone()),
                ReferenceInput::Number(value) => Value::F64(vec![*value]),
            })
            .collect();
        let (answer, operations) = t1_step(&arguments)?.measure(T1_WAIT_SCALE, T1_WAIT_BOUNDS);
        assert_eq!(answer.len(), call.answer.len());
        for (value, &expected) in answer.into_iter().zip(&call.answer) {
            close(value, expected);
        }
        paths.push(operations);
    }
    show_measured_t1_usage(&chain, &paths, &reference.usage)
}

fn main() -> ExampleResult {
    let (reference, target) = calibration_reference()?;

    println!("=== The calibration chain, on the controller ===");
    let chain = schedule_calibration_chain(&target)?;
    let events = chain.events(100_000)?;
    let readouts = events
        .root_events()
        .iter()
        .filter(|event| matches!(&event.kind, EventKind::Timed { kind, .. } if kind == "readout"))
        .count();
    let segments = chain.segments()?.len();
    let static_end = chain.duration_cycles()?;
    let calls_count: i64 = chain.timing()?.reserved.iter().map(|row| row.calls).sum();
    assert_eq!(readouts, reference.chain.readouts);
    assert_eq!(segments, reference.chain.segments);
    assert_eq!(static_end, reference.chain.static_end);
    assert_eq!(calls_count, reference.chain.calls_count as i64);
    println!("  {readouts} readouts, {calls_count} calls, {segments} segments");
    println!(
        "  static schedule: {:.0} us",
        static_end as f64 / CLOCK / 1000.0
    );
    let names = [
        "assignment_errors",
        "ramsey_estimator",
        "amplitude_estimator",
        "decay_spacing",
        "decay_estimator",
        "first_wait",
        "adaptive_t1",
    ];
    let result = run(&chain, &reference.chain.device, 7, &names)?;
    let [branch] = result.branches.as_slice() else {
        return Err(invalid("expected one sampled branch").into());
    };
    assert_eq!(branch.calls.len(), reference.chain.calls_count);
    assert_eq!(result.measurements.len(), readouts);
    check_calls(branch, &reference.chain.calls)?;
    show_chain(branch)?;
    let mut paths = Vec::new();
    for call in branch
        .calls
        .iter()
        .filter(|call| call.function == "adaptive_t1")
    {
        let (answer, operations) = t1_step(&call.arguments)?.measure(T1_WAIT_SCALE, T1_WAIT_BOUNDS);
        assert_eq!(reply(answer), call.answer);
        paths.push(operations);
    }
    println!("\n=== Observed Rust adaptive T1 compute ===");
    show_measured_t1_usage(&chain, &paths, &reference.usage)?;

    println!("\n=== Frequency binary search, 15 shots, no reset ===");
    let search = schedule_binary_search(&target)?;
    let mut widths = Vec::new();
    for case in &reference.search {
        let result = run(&search, &case.device, case.seed, &["search_step"])?;
        let [branch] = result.branches.as_slice() else {
            return Err(invalid("expected one sampled branch").into());
        };
        check_calls(branch, &case.calls)?;
        let last = branch.answers("search_step").last().unwrap();
        let mean = number(&last[0])?;
        let sigma = number(&last[1])?;
        widths.push(sigma);
        println!(
            "  detuning {:+6.0} kHz: estimate {:+6.0} +- {:.0} kHz",
            case.offset / 1000.0,
            mean / 1000.0,
            sigma / 1000.0
        );
    }
    println!(
        "  posterior width from {:.0} kHz to {:.0} kHz",
        INITIAL_SIGMA_HZ / 1000.0,
        widths.iter().sum::<f64>() / widths.len() as f64 / 1000.0
    );
    show_usage(&reference.usage, branch);
    Ok(())
}
