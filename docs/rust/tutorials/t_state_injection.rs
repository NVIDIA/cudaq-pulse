// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_1_SQRT_2;

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, DriveCalibration, DriveLine, EventKind, Gate, GateCalibration, Kernel,
    KernelBuilder, ReadoutLine, Scheduled, SimOptions, SimulationResult, Target, compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{Complex64, CpuProgramOptions, ReadoutAssignment, simulate},
};
use serde::Deserialize;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Reference {
    carrier: i64,
    label: String,
    frame_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal_population: f64,
    drive_scale: f64,
    confusion: Vec<Vec<f64>>,
    control_system: serde_json::Value,
    herald_timing: [i64; 3],
    ground_infidelity: [f64; 2],
    thermal_infidelity: [f64; 2],
}

// [docs:tomography]
#[derive(Clone, Copy)]
enum Axis {
    X,
    Y,
    Z,
}

fn measure_t(
    builder: &mut KernelBuilder<'_>,
    drive: &mut DriveLine,
    readout: &mut ReadoutLine,
    axis: Axis,
) -> BuildResult<()> {
    let DriveCalibration::Drag(y90) = drive.calibration(builder, Gate::Y90, [0, 1])? else {
        return Err(BuildError::Calibration("Y90 needs a DRAG calibration"));
    };
    let t = drive.calibration(builder, Gate::T, [0, 1])?;
    let x90 = drive.calibration(builder, Gate::X90, [0, 1])?;
    let measurement = readout.calibration(builder, [0, 1])?;

    builder.drive_calibrated(drive, DriveCalibration::Drag(y90))?;
    builder.drive_calibrated(drive, t)?;
    match axis {
        Axis::X => {
            let inverse = DriveCalibration::Drag(cudaq_pulse::DragCalibration {
                amplitude: -y90.amplitude,
                ..y90
            });
            builder.drive_calibrated(drive, inverse)?;
        }
        Axis::Y => builder.drive_calibrated(drive, x90)?,
        Axis::Z => {}
    }
    builder.sync(&mut [(&mut *drive).into(), (&mut *readout).into()])?;
    builder.readout_calibrated(readout, measurement)?;
    Ok(())
}

fn tomography(target: &Target, carrier: i64, axis: Axis) -> BuildResult<Kernel<'_>> {
    Kernel::new("t_tomography", target, |builder| {
        let qubit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qubit)?;
        let mut readout = builder.readout_line(&qubit)?;
        measure_t(builder, &mut drive, &mut readout, axis)
    })
}
// [/docs:tomography]

// [docs:repeat]
fn attempt(
    builder: &mut KernelBuilder<'_>,
    drive: &mut DriveLine,
    readout: &mut ReadoutLine,
    herald: &ClassicalFunction,
    attempts: usize,
    axis: Axis,
) -> BuildResult<()> {
    let flip = drive.calibration(builder, Gate::X, [0, 1])?;
    let measurement = readout.calibration(builder, [0, 1])?;
    let outcome = builder.readout_calibrated(readout, measurement)?;
    let mut call =
        builder.submit_classical(herald, &[ClassicalArgument::Measurements(&[outcome])])?;
    let reply = builder.wait_classical(&mut call, None)?;
    let [ClassicalAnswer::Bit(accepted)] = reply.answers.as_slice() else {
        return Err(BuildError::InvalidInput("the herald returns one bit"));
    };
    builder.sync(&mut [(&mut *drive).into(), (&mut *readout).into()])?;
    builder.if_(*accepted, |builder, success| {
        if success {
            measure_t(builder, drive, readout, axis)?;
        } else {
            builder.drive_calibrated(drive, flip)?;
            builder.sync(&mut [(&mut *drive).into(), (&mut *readout).into()])?;
            if attempts > 1 {
                attempt(builder, drive, readout, herald, attempts - 1, axis)?;
            }
        }
        Ok(())
    })
}
// [/docs:repeat]

// [docs:bloch]
fn bloch_component(result: &SimulationResult) -> f64 {
    let excited: f64 = result
        .branches
        .iter()
        .filter(|branch| {
            branch
                .levels
                .iter()
                .rev()
                .find(|&&level| level >= 0)
                .is_some_and(|&level| level > 0)
        })
        .map(|branch| branch.probability)
        .sum();
    1.0 - 2.0 * excited
}

fn fidelity([x, y, z]: [f64; 3]) -> f64 {
    let length = x.hypot(y).hypot(z).max(1.0);
    (1.0 + (x + y) * FRAC_1_SQRT_2 / length) / 2.0
}
// [/docs:bloch]

fn measured_fidelity(programs: &[Scheduled; 3], options: SimOptions<'_>) -> Result<f64> {
    let mut bloch = [0.0; 3];
    for (axis, program) in bloch.iter_mut().zip(programs) {
        *axis = bloch_component(&simulate(program, &options)?);
    }
    Ok(fidelity(bloch))
}

fn main() -> Result {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/t_state_injection.json"))?;
    let options = CompileOptions::default();

    // [docs:t_gate]
    docs_snippets::region("t_gate"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let carrier = 4; // D5
    let Some(t_gate @ GateCalibration::VirtualZ { .. }) =
        target.gate_calibration(carrier, Gate::T, [0, 1])
    else {
        return Err("D5 needs a virtual T calibration".into());
    };
    println!("{t_gate:?}");
    // [/docs:t_gate]
    assert_eq!(reference.carrier, carrier);
    assert_eq!(reference.label, "D5");

    // [docs:prepare_t]
    docs_snippets::region("prepare_t"); // docs:hide
    let prepare_t = Kernel::new("prepare_t", &target, |builder| {
        let qubit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qubit)?;
        let y90 = drive.calibration(builder, Gate::Y90, [0, 1])?;
        let t = drive.calibration(builder, Gate::T, [0, 1])?;
        builder.drive_calibrated(&mut drive, y90)?;
        builder.drive_calibrated(&mut drive, t)
    })?;
    let scheduled_t = compile(&prepare_t, &options)?.lower(&[])?;
    println!("{:8} {:>6} {:>6}", "kind", "start", "length");
    for event in scheduled_t.events(1000)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(length),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            if kind == "drive" {
                println!("{kind:8} {start:6} {length:6}");
            }
        }
    }
    // [/docs:prepare_t]
    assert_eq!(scheduled_t.duration_cycles()?, 80);

    // Physics arrays address physical carrier IDs, while only D5 evolves.
    let for_d5 = |value| {
        let mut values = [0.0; 5];
        values[4] = value;
        values
    };
    let ground = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
    ];
    let physics = SimOptions {
        program: CpuProgramOptions {
            modes: &[carrier],
            level_counts: &[3; 5],
            qudit_frequency_hz: &for_d5(reference.frame_hz),
            anharmonicity_hz: &for_d5(reference.anharmonicity_hz),
            t1_ns: &for_d5(reference.t1_ns),
            t2_ns: &for_d5(reference.t2_ns),
            thermal_populations: &for_d5(reference.thermal_population),
            drive_scale_rad_per_ns: &for_d5(reference.drive_scale),
            ..Default::default()
        },
        dt_ns: Some(0.05),
        ..Default::default()
    };

    // [docs:frame]
    docs_snippets::region("frame"); // docs:hide
    let plus = Kernel::new("plus", &target, |builder| {
        let qubit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qubit)?;
        let y90 = drive.calibration(builder, Gate::Y90, [0, 1])?;
        builder.drive_calibrated(&mut drive, y90)
    })?;
    let scheduled_plus = compile(&plus, &options)?.lower(&[])?;
    let ground_options = SimOptions {
        initial_state_vector: Some(&ground),
        ..physics
    };
    let with_t = simulate(&scheduled_t, &ground_options)?;
    let without_t = simulate(&scheduled_plus, &ground_options)?;
    let same = with_t
        .density
        .density()
        .iter()
        .zip(without_t.density.density())
        .all(|(a, b)| (a.real - b.real).hypot(a.imaginary - b.imaginary) < 1e-9);
    println!("same state with and without T: {same}");
    // [/docs:frame]
    assert!(same);

    docs_snippets::region("tomography");
    let settings = [Axis::X, Axis::Y, Axis::Z];
    let programs = settings.map(|axis| -> Result<Scheduled> {
        Ok(compile(&tomography(&target, carrier, axis)?, &options)?.lower(&[])?)
    });
    let [x, y, z] = programs;
    let programs = [x?, y?, z?];
    docs_snippets::region("bloch");

    // [docs:ground]
    docs_snippets::region("ground"); // docs:hide
    let rows = reference
        .confusion
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let assignment = [ReadoutAssignment {
        qudit: carrier,
        probabilities: &rows,
    }];
    let modes: [(&str, &[ReadoutAssignment<'_>]); 2] = [("ideal", &[]), ("model", &assignment)];
    println!("readout  infidelity");
    for (index, (mode, readout_assignments)) in modes.into_iter().enumerate() {
        let measure = SimOptions {
            readout_assignments,
            ..ground_options
        };
        let error = 1.0 - measured_fidelity(&programs, measure)?;
        println!("{mode:7}  {error:.1e}");
        assert!((error - reference.ground_infidelity[index]).abs() < 1e-9); // docs:hide
    }
    // [/docs:ground]

    // [docs:thermal]
    docs_snippets::region("thermal"); // docs:hide
    println!("excited at the start: {:.3}", reference.thermal_population);
    println!("readout  infidelity");
    for (index, (mode, readout_assignments)) in modes.into_iter().enumerate() {
        let measure = SimOptions {
            readout_assignments,
            ..physics
        };
        let error = 1.0 - measured_fidelity(&programs, measure)?;
        println!("{mode:7}  {error:.1e}");
        assert!((error - reference.thermal_infidelity[index]).abs() < 1e-9); // docs:hide
    }
    // [/docs:thermal]

    // [docs:controller_link]
    docs_snippets::region("controller_link"); // docs:hide
    let mut controller: serde_json::Value = serde_json::from_str(&target.canonical_json())?;
    controller["control_system"] = reference.control_system.clone();
    let controller_target = Target::from_json(serde_json::to_vec(&controller)?)?;
    // [/docs:controller_link]

    // [docs:herald]
    docs_snippets::region("herald"); // docs:hide
    let mut herald = ClassicalFunction::new("herald__1", 40.0);
    herald.minimum_ns = 20.0;
    herald.nominal_ns = 30.0;
    herald.link = 0;
    herald.args = vec![ClassicalType::Bits(1)];
    herald.results = vec![ClassicalType::Bits(1)];
    // [/docs:herald]

    docs_snippets::region("repeat");
    // [docs:compile_herald]
    docs_snippets::region("compile_herald"); // docs:hide
    let lower = |attempts| -> Result<Scheduled> {
        let heralded_t = Kernel::new("heralded_t", &controller_target, |builder| {
            let qubit = builder.qudit(carrier)?;
            let mut drive = builder.drive_line(&qubit)?;
            let mut readout = builder.readout_line(&qubit)?;
            attempt(
                builder,
                &mut drive,
                &mut readout,
                &herald,
                attempts,
                Axis::Z,
            )
        })?;
        Ok(compile(&heralded_t, &options)?.lower(&[])?)
    };
    let scheduled = lower(1)?;
    // [/docs:compile_herald]
    assert!(lower(2)?.duration_cycles()? > scheduled.duration_cycles()?);

    // [docs:answer_timing]
    docs_snippets::region("answer_timing"); // docs:hide
    let bytes = scheduled.export_v2(&ExportOptions::new(
        "transmon_surface17",
        &controller_target,
    ))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    let [call] = program.calls.as_slice() else {
        return Err("one attempt has one herald call".into());
    };
    let sent = call
        .submit_cycles
        .ok_or("the launch needs a scheduled time")?;
    let due = call.due_cycles.ok_or("the answer needs a scheduled time")?;
    let used = call.first_use_cycles.ok_or("the branch needs the answer")?;
    let [sent_ns, due_ns] = [sent, due].map(|cycles| cycles as f64 / program.clock_ghz);
    let slack = used - due;
    println!("function  sent (ns)  due (ns)  slack");
    println!("{:8}  {sent_ns:9.1}  {due_ns:8.1}  {slack:5}", "herald");
    // [/docs:answer_timing]
    assert_eq!([sent, due, slack], reference.herald_timing);
    Ok(())
}
