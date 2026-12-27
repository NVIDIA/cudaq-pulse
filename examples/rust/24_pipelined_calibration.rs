// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Overlap calibration suggestions and bytecode preparation with a QPU stand-in.
//!
//! This run uses a 5 by 5 subset of the Python example's grid, four batches,
//! one preparation worker and one QPU worker. The parent launches both workers
//! as copies of this executable and exchanges JSON records over their pipes.

use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use cudaq_pulse::{
    BuildInputs, BuildResult, LoopMode, Module, NS, PackedParameter, Param, ReadOptions,
    ScheduleOptions, Target,
    export::{ControllerProgram, EventKind, ExportOptions},
    kernel,
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde_json::{Value, json};

const FIXTURE: &str = include_str!("../../tests/parity/pipelined_calibration.json");
const SHOTS: usize = 100;
const SHOT_PERIOD: Duration = Duration::from_micros(50);

type Setting = [f64; 2];
type Prepared = (Vec<u8>, Vec<u8>);
type Observation = (f64, usize);

#[kernel]
fn pi_train() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let detuning = Param::<f64>::new(1, "detuning_hz");
    shift_frequency(line.tone(), &detuning)?;
    repeat(0..9, LoopMode::Recorded, {
        let wave = gaussian(NS.checked_scale(40.0)?, &amplitude, NS.checked_scale(10.0)?)?;
        drive(&mut line, wave)?;
    })
}

fn program(target: &Target) -> ExampleResult<Vec<u8>> {
    let kernel = pi_train(target)?;
    let parameters: Vec<_> = kernel
        .parameters()
        .iter()
        .map(|parameter| PackedParameter {
            name: &parameter.name,
            ty: parameter.dtype.name(),
        })
        .collect();
    let inputs = BuildInputs {
        name: Some("pi_train"),
        parameters: &parameters,
        ..BuildInputs::for_target(target, 1)
    };
    // Schedule the template once so the worker only needs to bind each setting.
    let module = Module::from_packed(kernel.packed_words(), &inputs)?;
    module.schedule(&ScheduleOptions {
        policy: "alap",
        ..ScheduleOptions::for_target(target)
    })?;
    Ok(module.serialize()?)
}

fn send(mut output: impl Write, value: &Value) -> ExampleResult {
    serde_json::to_writer(&mut output, value)?;
    writeln!(output)?;
    output.flush()?;
    Ok(())
}

fn receive(input: &mut impl BufRead) -> ExampleResult<Option<Value>> {
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(&line)?))
}

struct Worker {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Worker {
    fn start(role: &str) -> ExampleResult<Self> {
        let mut child = Command::new(std::env::current_exe()?)
            .arg(role)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take();
        let output = BufReader::new(child.stdout.take().expect("worker output pipe"));
        Ok(Self {
            child,
            input,
            output,
        })
    }

    fn send(&mut self, value: &Value) -> ExampleResult {
        send(self.input.as_mut().expect("worker input pipe"), value)
    }

    fn reply(&mut self) -> ExampleResult<Value> {
        receive(&mut self.output)?.ok_or_else(|| "worker closed before replying".into())
    }

    fn finish(&mut self) -> ExampleResult {
        self.input.take();
        let status = self.child.wait()?;
        if !status.success() {
            return Err(format!("worker exited with {status}").into());
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // A failed exchange may leave the worker waiting on either pipe.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn prepare_worker(mut input: impl BufRead, mut output: impl Write) -> ExampleResult {
    let bytes: Vec<u8> = serde_json::from_value(receive(&mut input)?.ok_or("missing bytecode")?)?;
    let generic = Module::read(&bytes, &ReadOptions::default())?;
    let target = transmon_target()?;
    let mut export = ExportOptions::new("transmon_surface17", &target);
    export.sample_rate_ghz = Some(2.0);
    while let Some(request) = receive(&mut input)? {
        let settings: Vec<Setting> = serde_json::from_value(request)?;
        let prepared: Vec<Prepared> = settings
            .into_iter()
            .map(|setting| {
                let bound = generic.bind_values(&setting)?;
                Ok((bound.serialize()?, bound.export_v2(&export)?))
            })
            .collect::<ExampleResult<_>>()?;
        send(&mut output, &json!(prepared))?;
    }
    Ok(())
}

fn binomial(probability: f64, uniform: f64) -> usize {
    // Start on the smaller-probability side to keep the first mass representable.
    let complemented = probability > 0.5;
    let (p, uniform) = if complemented {
        (1.0 - probability, 1.0 - uniform)
    } else {
        (probability, uniform)
    };
    let q = 1.0 - p;
    let mut mass = q.powi(SHOTS as i32);
    let mut cumulative = mass;
    let mut count = 0;
    while count < SHOTS && cumulative < uniform {
        count += 1;
        mass *= (SHOTS + 1 - count) as f64 * p / (count as f64 * q);
        cumulative += mass;
    }
    if complemented { SHOTS - count } else { count }
}

fn qpu_worker(mut input: impl BufRead, mut output: impl Write, fixture: &Value) -> ExampleResult {
    let sim = &fixture["simulation"];
    let number = |field| sim[field].as_f64().expect("simulation input");
    let frequency = number("frequency_hz");
    let thermal = number("thermal");
    let ratio = thermal / (1.0 - thermal);
    let weights = [1.0, ratio, ratio * ratio];
    let mut initial = [Complex64::default(); 9];
    for (level, weight) in weights.iter().enumerate() {
        initial[4 * level].real = weight / weights.iter().sum::<f64>();
    }
    while let Some(request) = receive(&mut input)? {
        let (prepared, uniforms): (Vec<Prepared>, Vec<f64>) = serde_json::from_value(request)?;
        assert_eq!(prepared.len(), uniforms.len());
        let started = Instant::now();
        let mut observations = Vec::with_capacity(prepared.len());
        for ((bytecode, controller), uniform) in prepared.iter().zip(uniforms) {
            let controller = ControllerProgram::from_bytes(controller)?;
            let [event] = controller.events.as_slice() else {
                return Err("expected one retained pulse train".into());
            };
            let expected = &fixture["schedule"];
            assert_eq!(event.kind, EventKind::Loop);
            assert_eq!(event.duration_cycles, expected["duration_cycles"].as_i64());
            assert_eq!(event.period_cycles, expected["period_cycles"].as_i64());
            assert_eq!(event.trips, expected["trips"].as_i64());
            assert_eq!(event.body.len(), 1);
            assert_eq!(event.body[0].kind, EventKind::Drive);

            let bound = Module::read(bytecode, &ReadOptions::default())?;
            // The drive tone stays at the compiled setting. The rotating frame
            // belongs to the detuned qudit being simulated.
            bound.set_attributes(&format!(
                "{{pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [{frequency:.17e}]>}}"
            ))?;
            let result = bound.propagate_cpu(&CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                anharmonicity_hz: &[number("anharmonicity_hz")],
                t1_ns: &[number("t1_ns")],
                t2_ns: &[number("t2_ns")],
                thermal_populations: &[thermal],
                drive_scale_rad_per_ns: &[number("scale_rad_per_ns")],
                initial_density: &initial,
                steps: 1440, // 360 ns at the Python example's 0.25 ns step.
                ..Default::default()
            })?;
            let probability = result.probability(1).expect("qutrit").clamp(0.0, 1.0);
            observations.push((probability, binomial(probability, uniform)));
        }
        let shot_time = SHOT_PERIOD * (observations.len() * SHOTS) as u32;
        thread::sleep(shot_time.saturating_sub(started.elapsed()));
        send(
            &mut output,
            &json!([observations, started.elapsed().as_secs_f64()]),
        )?;
    }
    Ok(())
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn cholesky(mut matrix: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    for row in 0..matrix.len() {
        for column in 0..row {
            matrix[row][column] = (matrix[row][column]
                - dot(&matrix[row][..column], &matrix[column][..column]))
                / matrix[column][column];
        }
        let diagonal = matrix[row][row] - dot(&matrix[row][..row], &matrix[row][..row]);
        assert!(diagonal > 0.0, "covariance must be positive definite");
        matrix[row][row] = diagonal.sqrt();
        matrix[row].truncate(row + 1);
    }
    matrix
}

fn forward(lower: &[Vec<f64>], mut values: Vec<f64>) -> Vec<f64> {
    for (row, coefficients) in lower.iter().enumerate() {
        values[row] = (values[row] - dot(coefficients, &values[..row])) / coefficients[row];
    }
    values
}

fn posterior(grid: &[Setting], observations: &[(usize, f64)]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let covariance = |a: usize, b: usize| {
        let squared: f64 = grid[a]
            .iter()
            .zip(grid[b])
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        0.1 * (-0.5 * squared / 0.12_f64.powi(2)).exp()
    };
    let prior: Vec<Vec<f64>> = (0..grid.len())
        .map(|a| (0..grid.len()).map(|b| covariance(a, b)).collect())
        .collect();
    if observations.is_empty() {
        return (vec![0.5; grid.len()], prior);
    }
    let offset = observations.iter().map(|(_, p)| p).sum::<f64>() / observations.len() as f64;
    let noisy = observations
        .iter()
        .enumerate()
        .map(|(i, (a, _))| {
            observations
                .iter()
                .enumerate()
                .map(|(j, (b, _))| covariance(*a, *b) + if i == j { 0.05_f64.powi(2) } else { 0.0 })
                .collect()
        })
        .collect();
    let lower = cholesky(noisy);
    let values = forward(
        &lower,
        observations.iter().map(|(_, p)| p - offset).collect(),
    );
    let cross: Vec<_> = (0..grid.len())
        .map(|a| {
            forward(
                &lower,
                observations
                    .iter()
                    .map(|(b, _)| covariance(a, *b))
                    .collect(),
            )
        })
        .collect();
    let mean = cross.iter().map(|row| offset + dot(row, &values)).collect();
    let covariance = prior
        .into_iter()
        .zip(&cross)
        .map(|(mut prior, a)| {
            for (value, b) in prior.iter_mut().zip(&cross) {
                *value -= dot(a, b);
            }
            prior
        })
        .collect();
    (mean, covariance)
}

fn best(values: impl IntoIterator<Item = f64>) -> usize {
    values
        .into_iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
        .expect("candidate settings")
        .0
}

fn next_batch(
    prep: &mut Worker,
    settings: &[Setting],
    grid: &[Setting],
    observations: &[(usize, f64)],
    draws: &Value,
) -> ExampleResult<(Vec<usize>, Value)> {
    let normals: Vec<Vec<f64>> = serde_json::from_value(draws.clone())?;
    let (mean, mut covariance) = posterior(grid, observations);
    for (i, row) in covariance.iter_mut().enumerate() {
        row[i] += 1e-6;
    }
    let root = cholesky(covariance);
    let indices: Vec<_> = normals
        .iter()
        .map(|normal| {
            best(
                mean.iter()
                    .zip(&root)
                    .map(|(mean, row)| mean + dot(row, normal)),
            )
        })
        .collect();
    let batch: Vec<_> = indices.iter().map(|&i| settings[i]).collect();
    prep.send(&json!(batch))?;
    Ok((indices, prep.reply()?))
}

fn calibrate(
    prep: &mut Worker,
    qpu: &mut Worker,
    fixture: &Value,
    settings: &[Setting],
    exact: &[f64],
    pipelined: bool,
) -> ExampleResult {
    let [a_min, f_min] = settings[0];
    let [a_max, f_max] = *settings.last().expect("calibration grid");
    let grid: Vec<_> = settings
        .iter()
        .map(|[a, f]| [(a - a_min) / (a_max - a_min), (f - f_min) / (f_max - f_min)])
        .collect();
    let normals = fixture["normals"].as_array().expect("batch draws");
    let name = if pipelined { "pipelined" } else { "serial" };
    let reference = &fixture["runs"][name];
    let expected: Vec<Vec<usize>> = serde_json::from_value(reference["chosen"].clone())?;
    let expected_counts: Vec<Vec<usize>> = serde_json::from_value(reference["counts"].clone())?;
    let started = Instant::now();
    let mut observations = Vec::new();
    let mut busy_s = 0.0;
    let (mut indices, mut prepared) =
        next_batch(prep, settings, &grid, &observations, &normals[0])?;
    for (batch, chosen) in expected.iter().enumerate() {
        assert_eq!(&indices, chosen, "{name} batch {batch}");
        qpu.send(&json!([prepared, fixture["uniforms"][batch]]))?;
        let next = normals.get(batch + 1);
        // This preparation uses the posterior available while the QPU is busy.
        let upcoming = next
            .filter(|_| pipelined)
            .map(|draws| next_batch(prep, settings, &grid, &observations, draws))
            .transpose()?;
        let (results, busy): (Vec<Observation>, f64) = serde_json::from_value(qpu.reply()?)?;
        busy_s += busy;
        assert_eq!(results.len(), indices.len());
        assert_eq!(results.len(), expected_counts[batch].len());
        for ((&index, (probability, count)), &expected_count) in
            indices.iter().zip(results).zip(&expected_counts[batch])
        {
            assert!((probability - exact[index]).abs() <= 1e-9);
            assert_eq!(
                count, expected_count,
                "{name} batch {batch}, setting {index}"
            );
            observations.push((index, count as f64 / SHOTS as f64));
        }
        if let Some(draws) = next {
            (indices, prepared) = match upcoming {
                Some(batch) => batch,
                None => next_batch(prep, settings, &grid, &observations, draws)?,
            };
        }
    }
    let index = best(posterior(&grid, &observations).0);
    assert_eq!(Some(index as u64), reference["best"].as_u64());
    let [amplitude, detuning] = settings[index];
    let probability = exact[index];
    println!(
        "{name}: amplitude {amplitude:.4}, detuning {:+.2} MHz, P(1) {probability:.6}",
        detuning / 1e6
    );
    println!(
        "  host elapsed {:.3} s, QPU worker busy {busy_s:.3} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExampleResult {
    let fixture = serde_json::from_str(FIXTURE)?;
    match std::env::args().nth(1).as_deref() {
        Some("--prepare-worker") => {
            return prepare_worker(std::io::stdin().lock(), std::io::stdout().lock());
        }
        Some("--qpu-worker") => {
            return qpu_worker(std::io::stdin().lock(), std::io::stdout().lock(), &fixture);
        }
        _ => {}
    }
    let bytecode = program(&transmon_target()?)?;
    println!(
        "Sending {} bytes of scheduled bytecode to the preparation worker",
        bytecode.len()
    );
    let mut preparation = Worker::start("--prepare-worker")?;
    preparation.send(&json!(bytecode))?;
    let mut qpu = Worker::start("--qpu-worker")?;

    // Warm both processes and check the full demonstration grid before timing.
    let settings: Vec<Setting> = serde_json::from_value(fixture["settings"].clone())?;
    preparation.send(&fixture["settings"])?;
    qpu.send(&json!([preparation.reply()?, vec![0.5; settings.len()]]))?;
    let (grid_run, _): (Vec<Observation>, f64) = serde_json::from_value(qpu.reply()?)?;
    let exact: Vec<_> = grid_run
        .into_iter()
        .map(|(population, _)| population)
        .collect();
    let python: Vec<f64> = serde_json::from_value(fixture["probabilities"].clone())?;
    assert_eq!(python.len(), settings.len());
    assert_eq!(exact.len(), python.len());
    for (index, (&actual, expected)) in exact.iter().zip(python).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-9,
            "{index}: {actual} vs Python {expected}"
        );
    }

    calibrate(
        &mut preparation,
        &mut qpu,
        &fixture,
        &settings,
        &exact,
        false,
    )?;
    calibrate(
        &mut preparation,
        &mut qpu,
        &fixture,
        &settings,
        &exact,
        true,
    )?;
    let index = best(exact.iter().copied());
    let [amplitude, detuning] = settings[index];
    println!(
        "grid optimum: amplitude {amplitude:.4}, detuning {:+.2} MHz, P(1) {:.6}",
        detuning / 1e6,
        exact[index]
    );
    preparation.finish()?;
    qpu.finish()?;
    Ok(())
}
