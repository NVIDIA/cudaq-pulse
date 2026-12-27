// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Follow a drifting transmon with a background calibration worker.
//!
//! The worker prepares updates during each batch and the host applies them
//! at the next batch boundary. D1's calibrated and simulated frequency
//! offsets use the same nominal dressed carrier.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
};

use cudaq_pulse::{
    BuildResult, CompileOptions, Module, NS, ReadOptions, S, Schedule, Target, US,
    classical::calibration::{frequency_update, ramsey_probability, ramsey_setting},
    compile, kernel,
    simulation::{Complex64, CpuProgramOptions},
    system::drift::{OrnsteinUhlenbeck, QuditParameter},
};
use cudaq_pulse_examples::{ExampleResult, shot_rng::Pcg64, transmon_target};
use serde::Deserialize;
use serde_json::{Value, json};

const BATCHES: usize = 200;
const SHOTS: usize = 400;
const SHOT_US: f64 = 50.0;
const CALIBRATION_SHOTS: usize = 16;
const PRIOR_SIGMA_HZ: f64 = 300e3;
const PROCESS_NOISE_HZ: f64 = 20e3;
const CALIBRATION_STEP_HZ: f64 = 25e3;
const STEP_NS: f64 = 0.25;
const PULSE_NS: f64 = 40.0;
const GAP_NS: f64 = 1000.0;
const SETTLED: usize = 10;

#[derive(Deserialize)]
struct Reference {
    seed_state: String,
    seed_increment: String,
    model: Model,
    counts: Counts,
    trace: Vec<Batch>,
}

#[derive(Deserialize)]
struct Model {
    nominal_hz: f64,
    carrier_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal: f64,
    drive_scale: f64,
    half_pi_amplitude: f64,
}

#[derive(Debug, Default, Deserialize, Eq, PartialEq)]
struct Counts {
    estimates: usize,
    unchanged: usize,
    compiled: usize,
    reused: usize,
}

#[derive(Deserialize)]
struct Batch {
    offset_hz: f64,
    written_hz: i64,
    fixed_error: f64,
    tracking_error: f64,
    mean_hz: f64,
    sigma_hz: f64,
}

#[derive(Clone, Copy)]
struct RamseyShot {
    wait_ns: f64,
    phase: f64,
    excited: bool,
}

struct Prepared {
    offset_hz: i64,
    bytes: Arc<[u8]>,
}

struct Update {
    mean_hz: f64,
    sigma_hz: f64,
    replacement: Option<Prepared>,
}

fn calibrated_target(base: &Value, frequency_hz: f64) -> ExampleResult<Target> {
    let mut description = base.clone();
    description["qudit_frequencies_hz"][0] = json!(frequency_hz);
    let tones = description["line_tones"]
        .as_array_mut()
        .ok_or("target needs a line tone table")?;
    let drive = tones
        .iter_mut()
        .find(|line| line["qudit"] == 0 && line["is_readout"] == false)
        .ok_or("target needs D1's drive tone table")?;
    let tone = drive["tones"]
        .as_array_mut()
        .ok_or("D1 needs a tone list")?
        .iter_mut()
        .find(|tone| tone["transition"] == json!([0, 1]))
        .ok_or("D1 needs a 0–1 drive tone")?;
    tone["frequency_hz"] = json!(frequency_hz);
    Ok(Target::from_json(description.to_string())?)
}

#[kernel]
fn fringe_top(half_pi_amplitude: f64) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut drive = drive_line(&qudit)?;
    let duration = NS.checked_scale(PULSE_NS)?;
    let sigma = NS.checked_scale(10.0)?;
    let pulse = gaussian(duration.clone(), half_pi_amplitude, sigma.clone())?;
    drive(&mut drive, pulse)?;
    wait(&mut drive, NS.checked_scale(GAP_NS)?)?;
    let pulse = gaussian(duration, half_pi_amplitude, sigma)?;
    drive(&mut drive, pulse)
}

fn fringe_top_bytes(target: &Target, half_pi_amplitude: f64) -> ExampleResult<Vec<u8>> {
    let kernel = fringe_top(target, half_pi_amplitude)?;
    let options = CompileOptions {
        schedule: Schedule::Alap,
        passes: &[],
        check_program_limits: false,
        ..CompileOptions::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?.serialize()?)
}

fn calibration_worker(
    model: &Model,
    base: &Value,
    shots: Receiver<[RamseyShot; CALIBRATION_SHOTS]>,
    programs: SyncSender<Update>,
) -> ExampleResult<Counts> {
    let target = calibrated_target(base, model.carrier_hz)?;
    let mut current = target.canonical_json();
    let initial: Arc<[u8]> = fringe_top_bytes(&target, model.half_pi_amplitude)?.into();
    let mut cached = BTreeMap::from([(current.clone(), Arc::clone(&initial))]);
    let mut counts = Counts::default();
    let (mut mean_hz, mut sigma_hz) = (0.0, PRIOR_SIGMA_HZ);
    programs.send(Update {
        mean_hz,
        sigma_hz,
        replacement: Some(Prepared {
            offset_hz: 0,
            bytes: initial,
        }),
    })?;

    for batch in shots {
        sigma_hz = sigma_hz.hypot(PROCESS_NOISE_HZ);
        for shot in batch {
            (mean_hz, sigma_hz) =
                frequency_update(mean_hz, sigma_hz, shot.excited, shot.wait_ns, shot.phase)?;
        }
        counts.estimates += 1;
        let offset_hz =
            ((mean_hz / CALIBRATION_STEP_HZ).round_ties_even() * CALIBRATION_STEP_HZ) as i64;
        let target = calibrated_target(base, model.carrier_hz + offset_hz as f64)?;
        let identity = target.canonical_json();
        let replacement = if identity == current {
            counts.unchanged += 1;
            None
        } else {
            let bytes = if let Some(program) = cached.get(&identity) {
                counts.reused += 1;
                Arc::clone(program)
            } else {
                counts.compiled += 1;
                let program: Arc<[u8]> = fringe_top_bytes(&target, model.half_pi_amplitude)?.into();
                cached.insert(identity.clone(), Arc::clone(&program));
                program
            };
            current = identity;
            Some(Prepared { offset_hz, bytes })
        };
        programs.send(Update {
            mean_hz,
            sigma_hz,
            replacement,
        })?;
    }
    Ok(counts)
}

fn run_batch(model: &Model, frame_hz: f64, module: &Module) -> ExampleResult<f64> {
    let ratio = model.thermal / (1.0 - model.thermal);
    let weights = [1.0, ratio, ratio * ratio];
    let sum: f64 = weights.iter().sum();
    let mut thermal_state = [Complex64::default(); 9];
    for (level, weight) in weights.into_iter().enumerate() {
        thermal_state[4 * level] = Complex64::new(weight / sum, 0.0);
    }
    let result = module.propagate_cpu(&CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        qudit_frequency_hz: &[frame_hz],
        anharmonicity_hz: &[model.anharmonicity_hz],
        t1_ns: &[model.t1_ns],
        t2_ns: &[model.t2_ns],
        thermal_populations: &[model.thermal],
        drive_scale_rad_per_ns: &[model.drive_scale],
        initial_density: &thermal_state,
        steps: ((2.0 * PULSE_NS + GAP_NS) / STEP_NS) as usize,
        ..Default::default()
    })?;
    Ok(1.0 - result.probability(1).ok_or("missing D1's excited level")?)
}

fn follow(
    model: &Model,
    base: &Value,
    mut rng: Pcg64,
) -> ExampleResult<(Vec<Batch>, Counts, usize)> {
    let drift = OrnsteinUhlenbeck::seeded(
        5,
        0,
        QuditParameter::FrequencyHz,
        200e3,
        S.checked_scale(10.0)?,
    )?;
    thread::scope(|scope| {
        let (records, received) = sync_channel(1);
        let (programs, updates) = sync_channel(1);
        let worker = scope.spawn(move || {
            calibration_worker(model, base, received, programs).map_err(|error| error.to_string())
        });
        let mut estimate = updates.recv()?;
        let start = estimate
            .replacement
            .take()
            .ok_or("worker needs an initial program")?;
        let read = |bytes: &[u8]| Module::read(bytes, &ReadOptions::default());
        let fixed = read(&start.bytes)?;
        let mut tracked = read(&start.bytes)?;
        let mut written_hz = start.offset_hz;

        let mut trace = Vec::with_capacity(BATCHES);
        let mut swaps = 0;
        for batch in 0..BATCHES {
            let age = US.checked_scale(batch as f64 * SHOTS as f64 * SHOT_US)?;
            let offset_hz = drift.at(model.nominal_hz, &age)? - model.nominal_hz;
            let (wait_ns, phase) =
                ramsey_setting(estimate.mean_hz, estimate.sigma_hz, 0.1, Some(2000.0));
            let probability = ramsey_probability(wait_ns, phase, offset_hz);
            records.send(std::array::from_fn(|_| RamseyShot {
                wait_ns,
                phase,
                excited: rng.draw() < probability,
            }))?;

            // Evolve this batch under the programs already in use. Only the
            // simulated frame follows the drift until a new compile arrives.
            let frame = model.carrier_hz + offset_hz;
            let fixed_error = run_batch(model, frame, &fixed)?;
            let tracking_error = run_batch(model, frame, &tracked)?;
            estimate = updates.recv()?;
            trace.push(Batch {
                offset_hz,
                written_hz,
                fixed_error,
                tracking_error,
                mean_hz: estimate.mean_hz,
                sigma_hz: estimate.sigma_hz,
            });
            if batch + 1 < BATCHES
                && let Some(replacement) = estimate.replacement.take()
            {
                tracked = read(&replacement.bytes)?;
                written_hz = replacement.offset_hz;
                swaps += 1;
            }
        }
        drop(records);
        let counts = worker
            .join()
            .map_err(|_| "calibration worker stopped unexpectedly")?
            .map_err(std::io::Error::other)?;
        Ok((trace, counts, swaps))
    })
}

fn report(trace: &[Batch], counts: &Counts, swaps: usize) {
    println!("=== {BATCHES} batches of 20 ms, drift sigma 200 kHz ===");
    println!("  time     true offset    calibration in use    fixed error    tracked error");
    for (index, batch) in trace.iter().enumerate().step_by(25) {
        let time_s = index as f64 * SHOTS as f64 * SHOT_US / 1e6;
        println!(
            "  {time_s:4.2} s  {:+8.1} kHz    {:+8.1} kHz          {:.4}         {:.4}",
            batch.offset_hz / 1e3,
            batch.written_hz as f64 / 1e3,
            batch.fixed_error,
            batch.tracking_error,
        );
    }
    let mean = |batches: &[Batch], error: fn(&Batch) -> f64| {
        batches.iter().map(error).sum::<f64>() / batches.len() as f64
    };
    let fixed = |batch: &Batch| batch.fixed_error;
    let tracked = |batch: &Batch| batch.tracking_error;
    let settled = &trace[SETTLED..];
    println!(
        "  mean error: fixed {:.4}, tracked {:.4}",
        mean(trace, fixed),
        mean(trace, tracked),
    );
    println!(
        "  after {SETTLED} batches: mean fixed {:.4}, tracked {:.4}; worst fixed {:.4}, tracked {:.4}",
        mean(settled, fixed),
        mean(settled, tracked),
        settled.iter().map(fixed).fold(0.0, f64::max),
        settled.iter().map(tracked).fold(0.0, f64::max),
    );
    let rms_hz = mean(settled, |row| {
        (row.offset_hz - row.written_hz as f64).powi(2)
    })
    .sqrt();
    println!("  on resonance the error is {:.4}", trace[0].fixed_error);
    println!("  settled tracking error: {:.1} kHz rms", rms_hz / 1e3);
    println!(
        "  {} estimates: {} unchanged, {} compiled, {} reused; {swaps} swaps at the next batch",
        counts.estimates, counts.unchanged, counts.compiled, counts.reused,
    );
}

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../../tests/parity/drift_following.json"))?;
    let base = serde_json::from_str(&transmon_target()?.canonical_json())?;
    let carrier = reference.model.carrier_hz;
    let initial = calibrated_target(&base, carrier)?.canonical_json();
    assert_eq!(initial, calibrated_target(&base, carrier)?.canonical_json());
    assert_ne!(
        initial,
        calibrated_target(&base, carrier + CALIBRATION_STEP_HZ)?.canonical_json(),
    );
    println!("D1's calibration key repeats at 0 kHz and changes at +25 kHz.");
    let rng = Pcg64::from_state(
        reference.seed_state.parse()?,
        reference.seed_increment.parse()?,
    );
    let (trace, counts, swaps) = follow(&reference.model, &base, rng)?;
    report(&trace, &counts, swaps);

    assert_eq!(counts, reference.counts);
    assert_eq!(trace.len(), reference.trace.len());
    assert_eq!(
        swaps,
        reference
            .trace
            .windows(2)
            .filter(|pair| pair[0].written_hz != pair[1].written_hz)
            .count(),
    );
    for (index, (actual, expected)) in trace.iter().zip(&reference.trace).enumerate() {
        assert_eq!(actual.written_hz, expected.written_hz, "batch {index}");
        assert!(
            (actual.offset_hz - expected.offset_hz).abs() < 1e-5,
            "batch {index} drift"
        );
        assert!(
            (actual.mean_hz - expected.mean_hz).abs() < 1e-5,
            "batch {index} mean"
        );
        assert!(
            (actual.sigma_hz - expected.sigma_hz).abs() < 1e-5,
            "batch {index} sigma"
        );
        for (a, b) in [
            (actual.fixed_error, expected.fixed_error),
            (actual.tracking_error, expected.tracking_error),
        ] {
            assert!(
                (a - b).abs() < 1e-4,
                "batch {index} error: Rust {a}, Python {b}"
            );
        }
    }
    Ok(())
}
