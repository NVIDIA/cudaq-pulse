// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare active reset and the duration of a surface-code round under five controllers.

use std::collections::{BTreeMap, BTreeSet};

use crate::ExampleResult;
use cudaq_pulse::{
    BuildError, BuildResult, CompileOptions, DriveLine, Gate, GateCalibration, Kernel,
    KernelBuilder, NS, Schedule, Scheduled, SimOptions, Target, Time, compile,
    simulation::{Complex64, CpuProgramOptions, ReadoutAssignment, simulate},
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
pub struct Fixture {
    pub cz_layers: [Vec<(usize, usize)>; 8],
    pub cz_ns: f64,
    pub z4: i64,
    z4_confusion: Vec<Vec<f64>>,
    calibration: Vec<Calibration>,
    pub setups: Vec<Setup>,
    unclocked_updates: BTreeMap<String, Value>,
    pub bare_idle_error: f64,
}

#[derive(Deserialize)]
pub struct Setup {
    pub name: String,
    schedule: String,
    pub expected: [f64; 4],
    target_updates: BTreeMap<String, Value>,
}

impl Fixture {
    pub fn load() -> ExampleResult<Self> {
        Ok(serde_json::from_str(include_str!(
            "../targets/control_systems_compared.json"
        ))?)
    }

    pub fn unclocked_target(&self, base: &Value) -> ExampleResult<Target> {
        modified_target(base, &self.unclocked_updates)
    }
}

impl Setup {
    pub fn target(&self, base: &Value) -> ExampleResult<Target> {
        modified_target(base, &self.target_updates)
    }

    pub fn schedule(&self) -> ExampleResult<Schedule> {
        match self.schedule.as_str() {
            "alap" => Ok(Schedule::Alap),
            "rcp" => Ok(Schedule::Rcp),
            unsupported => Err(format!("unsupported schedule {unsupported}").into()),
        }
    }
}

#[derive(Clone, Copy, Deserialize)]
struct Calibration {
    frame_hz: f64,
    anharmonicity_hz: f64,
    t1_us: f64,
    t2_star_us: f64,
    t2_echo_us: f64,
    thermal_population: f64,
    drive_scale: f64,
}

pub struct Physics {
    levels: Vec<i64>,
    frame_hz: Vec<f64>,
    anharmonicity_hz: Vec<f64>,
    t1_ns: Vec<f64>,
    t2_star_ns: Vec<f64>,
    t2_echo_ns: Vec<f64>,
    thermal: Vec<f64>,
    drive_scale: Vec<f64>,
}

impl Physics {
    pub fn new(fixture: &Fixture) -> Self {
        let calibration = &fixture.calibration;
        Self {
            levels: vec![3; calibration.len()],
            frame_hz: calibration.iter().map(|q| q.frame_hz).collect(),
            anharmonicity_hz: calibration.iter().map(|q| q.anharmonicity_hz).collect(),
            t1_ns: calibration.iter().map(|q| 1000.0 * q.t1_us).collect(),
            t2_star_ns: calibration.iter().map(|q| 1000.0 * q.t2_star_us).collect(),
            t2_echo_ns: calibration.iter().map(|q| 1000.0 * q.t2_echo_us).collect(),
            thermal: calibration.iter().map(|q| q.thermal_population).collect(),
            drive_scale: calibration.iter().map(|q| q.drive_scale).collect(),
        }
    }

    fn program<'a>(&'a self, modes: &'a [i64], t2_ns: &'a [f64]) -> CpuProgramOptions<'a> {
        CpuProgramOptions {
            modes,
            level_counts: &self.levels,
            qudit_frequency_hz: &self.frame_hz,
            anharmonicity_hz: &self.anharmonicity_hz,
            t1_ns: &self.t1_ns,
            t2_ns,
            thermal_populations: &self.thermal,
            drive_scale_rad_per_ns: &self.drive_scale,
            ..Default::default()
        }
    }
}

fn modified_target(base: &Value, updates: &BTreeMap<String, Value>) -> ExampleResult<Target> {
    let mut raw = base.clone();
    for (key, value) in updates {
        raw[key] = value.clone();
    }
    Ok(Target::from_json(serde_json::to_vec(&raw)?)?)
}

pub fn active_reset(target: &Target, carrier: i64) -> BuildResult<Kernel<'_>> {
    Kernel::new("active_reset", target, |builder| {
        let qudit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        let probe = readout.calibration(builder, [0, 1])?;
        builder.drive_calibrated(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let outcome = builder.readout_calibrated(&mut readout, probe)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.if_(outcome, |builder, excited| {
            if excited {
                builder.drive_calibrated(&mut drive, flip)?;
            }
            Ok(())
        })
    })
}

pub fn compile_reset(
    target: &Target,
    carrier: i64,
    schedule: Schedule,
) -> ExampleResult<Scheduled> {
    let reset = active_reset(target, carrier)?;
    Ok(compile(
        &reset,
        &CompileOptions {
            schedule,
            ..CompileOptions::default()
        },
    )?
    .lower(&[])?)
}

fn sync_drives(builder: &mut KernelBuilder<'_>, drives: &mut [DriveLine]) -> BuildResult<()> {
    builder.sync(&mut drives.iter_mut().map(Into::into).collect::<Vec<_>>())
}

pub fn qec_round<'a>(target: &'a Target, fixture: &Fixture) -> BuildResult<Kernel<'a>> {
    Kernel::new("qec_round", target, |builder| {
        let qudits = (0..fixture.calibration.len() as i64)
            .map(|carrier| builder.qudit(carrier))
            .collect::<BuildResult<Vec<_>>>()?;
        let mut drives = qudits
            .iter()
            .map(|qudit| builder.drive_line(qudit))
            .collect::<BuildResult<Vec<_>>>()?;
        let mut readouts = qudits
            .iter()
            .map(|qudit| builder.readout_line(qudit))
            .collect::<BuildResult<Vec<_>>>()?;
        let flips = drives
            .iter()
            .map(|line| line.calibration(builder, Gate::X, [0, 1]))
            .collect::<BuildResult<Vec<_>>>()?;
        let half_flips = drives
            .iter()
            .map(|line| line.calibration(builder, Gate::X90, [0, 1]))
            .collect::<BuildResult<Vec<_>>>()?;
        let data = fixture
            .cz_layers
            .iter()
            .flatten()
            .map(|&(_, data)| data)
            .collect::<BTreeSet<_>>();
        let auxiliary = fixture
            .cz_layers
            .iter()
            .flatten()
            .map(|&(aux, _)| aux)
            .collect::<BTreeSet<_>>();
        let slot = NS.checked_scale(fixture.cz_ns)?;
        for (half, layers) in fixture.cz_layers.chunks_exact(4).enumerate() {
            let mut turned = layers
                .iter()
                .flatten()
                .map(|&(aux, _)| aux)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            if half == 1 {
                turned.extend(data.iter().copied());
            }
            for &index in &turned {
                builder.drive_calibrated(&mut drives[index], half_flips[index])?;
            }
            for (step, layer) in layers.iter().enumerate() {
                sync_drives(builder, &mut drives)?;
                for &(aux, data) in layer {
                    builder.wait(&mut drives[aux], slot.clone())?;
                    builder.wait(&mut drives[data], slot.clone())?;
                }
                if step == 1 {
                    sync_drives(builder, &mut drives)?;
                    for &index in &data {
                        builder.drive_calibrated(&mut drives[index], flips[index])?;
                    }
                }
            }
            sync_drives(builder, &mut drives)?;
            for index in turned {
                builder.drive_calibrated(&mut drives[index], half_flips[index])?;
            }
        }
        let mut all_lines = drives
            .iter_mut()
            .map(Into::into)
            .chain(readouts.iter_mut().map(Into::into))
            .collect::<Vec<_>>();
        builder.sync(&mut all_lines)?;
        let mut outcomes = Vec::new();
        for &index in &auxiliary {
            let probe = readouts[index].calibration(builder, [0, 1])?;
            outcomes.push(builder.readout_calibrated(&mut readouts[index], probe)?);
        }
        let mut all_lines = drives
            .iter_mut()
            .map(Into::into)
            .chain(readouts.iter_mut().map(Into::into))
            .collect::<Vec<_>>();
        builder.sync(&mut all_lines)?;
        for (index, outcome) in auxiliary.into_iter().zip(outcomes) {
            builder.if_(outcome, |builder, excited| {
                if excited {
                    builder.drive_calibrated(&mut drives[index], flips[index])?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })
}

pub fn compile_round(
    target: &Target,
    fixture: &Fixture,
    schedule: Schedule,
) -> ExampleResult<Scheduled> {
    let cycle = qec_round(target, fixture)?;
    Ok(compile(
        &cycle,
        &CompileOptions {
            schedule,
            ..CompileOptions::default()
        },
    )?
    .lower(&[])?)
}

pub fn hold(base: &Target, carrier: i64, half_wait: Time) -> BuildResult<Kernel<'_>> {
    Kernel::new("hold", base, |builder| {
        let qudit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qudit)?;
        let pi = drive.calibration(builder, Gate::X, [0, 1])?;
        let half_pi = drive.calibration(builder, Gate::X90, [0, 1])?;
        builder.drive_calibrated(&mut drive, half_pi)?;
        builder.wait(&mut drive, half_wait.clone())?;
        builder.drive_calibrated(&mut drive, pi)?;
        builder.wait(&mut drive, half_wait)?;
        builder.drive_calibrated(&mut drive, half_pi)
    })
}

pub fn idle_error(
    base: &Target,
    fixture: &Fixture,
    physics: &Physics,
    duration_ns: f64,
) -> ExampleResult<f64> {
    let data = fixture
        .cz_layers
        .iter()
        .flatten()
        .map(|&(_, data)| data as i64)
        .collect::<BTreeSet<_>>();
    let mut error = 0.0;
    for &carrier in &data {
        let Some(GateCalibration::Drag(flip)) = base.gate_calibration(carrier, Gate::X, [0, 1])
        else {
            return Err(BuildError::Calibration("X gate needs a DRAG pulse").into());
        };
        let wait_ns = (duration_ns - 3.0 * flip.duration_ns).max(0.0) / 2.0;
        let hold = hold(base, carrier, NS.checked_scale(wait_ns)?)?;
        let program = compile(&hold, &CompileOptions::default())?.lower(&[])?;
        let result = simulate(
            &program,
            &SimOptions {
                program: physics.program(&[carrier], &physics.t2_echo_ns),
                initial_state_vector: Some(&[
                    Complex64::new(1.0, 0.0),
                    Complex64::default(),
                    Complex64::default(),
                ]),
                dt_ns: Some(0.05),
                ..Default::default()
            },
        )?;
        error += 1.0
            - result
                .level_population(carrier, 0)
                .ok_or("missing data-qubit population")?;
    }
    Ok(error / data.len() as f64)
}

/// Simulate a program on Z4 with its calibrated thermal, coherence and readout model.
pub fn simulate_z4(
    scheduled: &Scheduled,
    fixture: &Fixture,
    physics: &Physics,
) -> ExampleResult<cudaq_pulse::SimulationResult> {
    let carrier = fixture.z4;
    let assignment = fixture
        .z4_confusion
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    Ok(simulate(
        scheduled,
        &SimOptions {
            program: physics.program(&[carrier], &physics.t2_star_ns),
            readout_assignments: &[ReadoutAssignment {
                qudit: carrier,
                probabilities: &assignment,
            }],
            dt_ns: Some(0.05),
            ..Default::default()
        },
    )?)
}

pub fn reset_ground(reset: &Scheduled, fixture: &Fixture, physics: &Physics) -> ExampleResult<f64> {
    simulate_z4(reset, fixture, physics)?
        .level_population(fixture.z4, 0)
        .ok_or_else(|| "missing reset population".into())
}
