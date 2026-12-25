// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

// [docs:chain_imports]
use cudaq_pulse::system::QuantumSystem;
use serde_json::json;
// [/docs:chain_imports]

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, DriveCalibration, DriveLine, Error, EventKind, Gate, GateCalibration, Kernel,
    KernelBuilder, NS, ReadoutLine, Scheduled, SimOptions, SimulationResult, Target, compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{
        Branch, ClassicalHandler, Complex64, CpuProgramOptions, ReadoutAssignment, simulate,
    },
    wire::Value,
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
    heralds: [[f64; 3]; 5],
    ground_infidelity: [f64; 2],
    thermal_infidelity: [f64; 2],
    cnots: [CnotReference; 2],
    chain_drive_scales: [f64; 3],
    chain_frame_hz: [f64; 3],
    chain_state: [f64; 2],
    injection_duration_cycles: i64,
    injection_calls: [[i64; 3]; 2],
    injected: [[f64; 4]; 2],
}

#[derive(Deserialize)]
struct CnotReference {
    carrier: i64,
    frame_hz: [f64; 3],
    gate: [f64; 2],
    flipped: [f64; 2],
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
fn herald_until(
    builder: &mut KernelBuilder<'_>,
    drive: &mut DriveLine,
    readout: &mut ReadoutLine,
    herald: &ClassicalFunction,
    attempts: usize,
    on_success: &impl Fn(&mut KernelBuilder<'_>, &mut DriveLine, &mut ReadoutLine) -> BuildResult<()>,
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
            on_success(builder, drive, readout)?;
        } else {
            builder.drive_calibrated(drive, flip)?;
            builder.sync(&mut [(&mut *drive).into(), (&mut *readout).into()])?;
            if attempts > 1 {
                herald_until(builder, drive, readout, herald, attempts - 1, on_success)?;
            }
        }
        Ok(())
    })
}
// [/docs:repeat]

// [docs:succeeded]
fn herald_answer(request: &[Value]) -> std::result::Result<Vec<Value>, Error> {
    if let [Value::U8(bits)] = request
        && let [bit] = bits.as_slice()
    {
        return Ok(vec![Value::U8(vec![u8::from(*bit == 0)])]);
    }
    Err(Error::InvalidSimulationInput(
        "the herald takes one readout bit".into(),
    ))
}

fn succeeded(branch: &Branch) -> bool {
    matches!(branch.answers("herald__1").last(), Some([Value::U8(bits)]) if bits == &[1])
}
// [/docs:succeeded]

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

fn tone_bloch(result: &SimulationResult, phase: f64) -> [f64; 3] {
    let rho = result.density.density();
    let stride = result.density.dimension() + 1;
    let (sin, cos) = phase.sin_cos();
    let x = 2.0 * rho[1].real;
    let y = -2.0 * rho[1].imaginary;
    [
        cos * x - sin * y,
        sin * x + cos * y,
        rho[0].real - rho[stride].real,
    ]
}

fn measured_fidelity(programs: &[Scheduled; 3], options: SimOptions<'_>) -> Result<f64> {
    let mut bloch = [0.0; 3];
    for (axis, program) in bloch.iter_mut().zip(programs) {
        *axis = bloch_component(&simulate(program, &options)?);
    }
    Ok(fidelity(bloch))
}

// [docs:heralded_fidelity]
fn heralded_fidelity(
    lower: impl Fn(usize, Axis) -> Result<Scheduled>,
    attempts: usize,
    options: SimOptions<'_>,
) -> Result<[f64; 3]> {
    let mut bloch = [0.0; 3];
    let mut acceptance = 0.0;
    let mut taken = 0.0;
    for (component, axis) in bloch.iter_mut().zip([Axis::X, Axis::Y, Axis::Z]) {
        let result = simulate(&lower(attempts, axis)?, &options)?;
        let kept = result.postselect(succeeded)?;
        *component = bloch_component(&kept);
        acceptance = kept.acceptance;
        taken = result
            .branches
            .iter()
            .map(|branch| branch.probability * branch.answers("herald__1").count() as f64)
            .sum();
    }
    Ok([acceptance, 1.0 - fidelity(bloch), taken])
}
// [/docs:heralded_fidelity]

// [docs:chain]
fn t_chain() -> Result<QuantumSystem> {
    let transmon = |index, frequency_hz, thermal_population| {
        json!({
            "index": index,
            "frequency_hz": frequency_hz,
            "t1_us": 100.0,
            "t2_star_us": 80.0,
            "anharmonicity_hz": -2.2e8,
            "thermal_population": thermal_population,
            "readout": {"kind": "dispersive", "confusion": [[0.995, 0.005], [0.01, 0.99]]},
            "calibrations": [
                {"gate": "x", "duration_ns": 40.0, "sigma_ns": 10.0, "amplitude": null},
                {"gate": "readout", "duration_ns": 300.0, "amplitude": 0.05},
            ],
        })
    };
    Ok(QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "t_chain",
        "model": {"kind": "transmon"},
        "qudits": [
            transmon(0, 5.15e9, 0.0),
            transmon(1, 5.25e9, 0.027),
            transmon(2, 5.35e9, 0.0),
        ],
        "couplings": [
            {"qudits": [0, 1], "strength_hz": 4.0e6},
            {"qudits": [1, 2], "strength_hz": 4.0e6},
        ],
    }))?)
}
// [/docs:chain]

// [docs:cnot]
fn controlled_turn(
    builder: &mut KernelBuilder<'_>,
    control: &mut DriveLine,
    target: &mut DriveLine,
    amplitude: f64,
) -> BuildResult<()> {
    let flip = control.calibration(builder, Gate::X, [0, 1])?;
    let duration = NS.checked_scale(180.0)?;
    let sigma = NS.checked_scale(10.0)?;
    let width = NS.checked_scale(100.0)?;
    let forward =
        builder.gaussian_square(duration.clone(), amplitude, sigma.clone(), width.clone())?;
    let backward = builder.gaussian_square(duration, -amplitude, sigma, width)?;
    let tone = target.tone();
    builder.sync(&mut [(&mut *control).into(), (&mut *target).into()])?;
    builder.drive_with_tone(control, forward, tone)?;
    builder.drive_calibrated(control, flip)?;
    builder.drive_with_tone(control, backward, tone)?;
    builder.drive_calibrated(control, flip)?;
    builder.sync(&mut [control.into(), target.into()])
}

fn cnot(
    builder: &mut KernelBuilder<'_>,
    control: &mut DriveLine,
    target: &mut DriveLine,
    [amplitude, axis_rad]: [f64; 2],
) -> BuildResult<()> {
    controlled_turn(builder, control, target, amplitude)?;
    let quarter_turn = target.calibration(builder, Gate::X90, [0, 1])?;
    builder.shift_phase(target.tone(), -axis_rad)?;
    builder.drive_calibrated(target, quarter_turn)?;
    builder.shift_phase(target.tone(), axis_rad)
}
// [/docs:cnot]

// [docs:calibrate]
fn calibrate_cnot(
    mut population: impl FnMut(bool, f64, Option<f64>) -> Result<f64>,
) -> Result<[f64; 2]> {
    let mut amplitude = 0.15;
    for _ in 0..2 {
        let excited = population(false, amplitude, None)?;
        amplitude *= FRAC_PI_2 / (2.0 * excited.sqrt().asin());
    }
    let along = population(false, amplitude, Some(0.0))?;
    let across = population(false, amplitude, Some(FRAC_PI_2))?;
    let axis_rad = (across - 0.5).atan2(along - 0.5) + PI;
    Ok([amplitude, axis_rad])
}
// [/docs:calibrate]

// [docs:encoding_axis]
#[derive(Clone, Copy)]
enum CodeAxis {
    Z,
    T,
}
// [/docs:encoding_axis]

// [docs:encode]
fn encode_and_measure(
    builder: &mut KernelBuilder<'_>,
    source_drive: &mut DriveLine,
    source_readout: &mut ReadoutLine,
    cnots: [[f64; 2]; 2],
    axis: CodeAxis,
) -> BuildResult<()> {
    let first = builder.qudit(0)?;
    let second = builder.qudit(2)?;
    let [mut first_drive, mut second_drive] =
        [builder.drive_line(&first)?, builder.drive_line(&second)?];
    let [mut first_readout, mut second_readout] = [
        builder.readout_line(&first)?,
        builder.readout_line(&second)?,
    ];
    let y90 = source_drive.calibration(builder, Gate::Y90, [0, 1])?;
    let t = source_drive.calibration(builder, Gate::T, [0, 1])?;
    builder.drive_calibrated(source_drive, y90)?;
    builder.drive_calibrated(source_drive, t)?;
    cnot(builder, source_drive, &mut first_drive, cnots[0])?;
    cnot(builder, source_drive, &mut second_drive, cnots[1])?;
    builder.sync(&mut [
        (&mut first_drive).into(),
        (&mut *source_drive).into(),
        (&mut second_drive).into(),
    ])?;
    if matches!(axis, CodeAxis::T) {
        builder.shift_phase(source_drive.tone(), -FRAC_PI_4)?;
        for line in [&mut first_drive, &mut *source_drive, &mut second_drive] {
            let DriveCalibration::Drag(y90) = line.calibration(builder, Gate::Y90, [0, 1])? else {
                return Err(BuildError::Calibration("Y90 needs a DRAG calibration"));
            };
            builder.drive_calibrated(
                line,
                DriveCalibration::Drag(cudaq_pulse::DragCalibration {
                    amplitude: -y90.amplitude,
                    ..y90
                }),
            )?;
        }
    }
    builder.sync(&mut [
        (&mut first_drive).into(),
        source_drive.into(),
        (&mut second_drive).into(),
        (&mut first_readout).into(),
        (&mut *source_readout).into(),
        (&mut second_readout).into(),
    ])?;
    for line in [&mut first_readout, source_readout, &mut second_readout] {
        let measurement = line.calibration(builder, [0, 1])?;
        builder.readout_calibrated(line, measurement)?;
    }
    Ok(())
}
// [/docs:encode]

// [docs:logical]
fn code_readouts(levels: &[i64]) -> [bool; 3] {
    let mut reads = levels.iter().rev().filter(|&&level| level >= 0);
    let [second, source, first] = std::array::from_fn(|_| {
        *reads
            .next()
            .expect("the code measurement reads three qubits")
            != 0
    });
    [first, source, second]
}

fn in_code_space(result: &SimulationResult) -> f64 {
    result
        .branches
        .iter()
        .filter(|branch| {
            let [first, source, second] = code_readouts(&branch.levels);
            first == source && source == second
        })
        .map(|branch| branch.probability)
        .sum()
}

fn parity(result: &SimulationResult) -> f64 {
    result
        .branches
        .iter()
        .map(|branch| {
            let [first, source, second] = code_readouts(&branch.levels);
            let sign = if first ^ source ^ second { -1.0 } else { 1.0 };
            sign * branch.probability
        })
        .sum()
}

fn encoded_fidelity(z_setting: &SimulationResult, t_setting: &SimulationResult) -> f64 {
    (in_code_space(z_setting) + parity(t_setting)) / 2.0
}
// [/docs:logical]

// [docs:inject]
fn injected_t<'a>(
    target: &'a Target,
    herald: &ClassicalFunction,
    attempts: usize,
    cnots: [[f64; 2]; 2],
    axis: CodeAxis,
) -> BuildResult<Kernel<'a>> {
    Kernel::new("injected_t", target, |builder| {
        let source = builder.qudit(1)?;
        let mut drive = builder.drive_line(&source)?;
        let mut readout = builder.readout_line(&source)?;
        herald_until(
            builder,
            &mut drive,
            &mut readout,
            herald,
            attempts,
            &|builder, drive, readout| encode_and_measure(builder, drive, readout, cnots, axis),
        )
    })
}
// [/docs:inject]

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

    let one_pulse = Kernel::new("prepare_t_one_pulse", &target, |builder| {
        let qudit = builder.qudit(carrier)?;
        let mut drive = builder.drive_line(&qudit)?;
        let x90 = drive.calibration(builder, Gate::X90, [0, 1])?;
        let phase = 3.0 * FRAC_PI_4;
        builder.shift_phase(drive.tone(), -phase)?;
        builder.drive_calibrated(&mut drive, x90)?;
        builder.shift_phase(drive.tone(), phase)
    })?;
    let one_pulse = compile(&one_pulse, &options)?.lower(&[])?;
    let result = simulate(&one_pulse, &ground_options)?;
    let from_virtual_t = tone_bloch(&with_t, FRAC_PI_4);
    check_values(tone_bloch(&result, 0.0), from_virtual_t, 1e-4);
    assert!(fidelity(from_virtual_t) > 0.999);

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
    let lower = |attempts, axis| -> Result<Scheduled> {
        let heralded_t = Kernel::new("heralded_t", &controller_target, |builder| {
            let qubit = builder.qudit(carrier)?;
            let mut drive = builder.drive_line(&qubit)?;
            let mut readout = builder.readout_line(&qubit)?;
            herald_until(
                builder,
                &mut drive,
                &mut readout,
                &herald,
                attempts,
                &|builder, drive, readout| measure_t(builder, drive, readout, axis),
            )
        })?;
        Ok(compile(&heralded_t, &options)?.lower(&[])?)
    };
    let scheduled = lower(1, Axis::Z)?;
    // [/docs:compile_herald]
    assert!(lower(2, Axis::Z)?.duration_cycles()? > scheduled.duration_cycles()?);

    docs_snippets::region("succeeded");
    docs_snippets::region("heralded_fidelity");
    // [docs:run_herald]
    docs_snippets::region("run_herald"); // docs:hide
    let handlers = [ClassicalHandler {
        function: "herald__1",
        handle: &herald_answer,
    }];
    println!("readout  at most  succeeded  infidelity  attempts");
    let mut expected = reference.heralds.into_iter(); // docs:hide
    for ((mode, readout_assignments), most) in modes.into_iter().zip([3, 2]) {
        for attempts in 1..=most {
            let result = heralded_fidelity(
                lower,
                attempts,
                SimOptions {
                    readout_assignments,
                    handlers: &handlers,
                    ..physics
                },
            )?;
            let [acceptance, error, taken] = result;
            println!("{mode:7}  {attempts:7}  {acceptance:9.4}  {error:10.1e}  {taken:8.3}");
            check_values(result, expected.next().unwrap(), 1e-6); // docs:hide
        }
    }
    // [/docs:run_herald]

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

    docs_snippets::region("chain_imports");
    docs_snippets::region("chain");
    let chain = t_chain()?;
    let target = chain.target()?;
    docs_snippets::region("encoding_axis");
    docs_snippets::region("cnot");
    docs_snippets::region("calibrate");

    // [docs:check_cnot]
    docs_snippets::region("check_cnot"); // docs:hide
    let [first, source, second] = [0, 1, 2];
    let couplings = [
        chain
            .coupling(first, source)
            .ok_or("the first coupling is required")?
            .clone(),
        chain
            .coupling(source, second)
            .ok_or("the second coupling is required")?
            .clone(),
    ];
    let mut ground = [Complex64::default(); 8];
    ground[0] = Complex64::new(1.0, 0.0);
    let chain_physics = CpuProgramOptions {
        level_counts: &[2; 3],
        t1_ns: &[100_000.0; 3],
        t2_ns: &[80_000.0; 3],
        drive_scale_rad_per_ns: &reference.chain_drive_scales,
        ..Default::default()
    };
    // The fixture records each pair's frame after omitting the other neighbor.
    let pair_frames = reference.cnots.each_ref().map(|row| row.frame_hz);
    let mut cnots = [[0.0; 2]; 2];
    println!("target  amplitude  axis (deg)  flipped: control 0, control 1");
    for (index, (name, neighbor)) in [("first", first), ("second", second)]
        .into_iter()
        .enumerate()
    {
        let expected = &reference.cnots[index]; // docs:hide
        assert_eq!(neighbor, expected.carrier); // docs:hide
        let pair = SimOptions {
            program: CpuProgramOptions {
                modes: &[source, neighbor],
                qudit_frequency_hz: &pair_frames[index],
                couplings: &couplings[index..=index],
                ..chain_physics
            },
            initial_state_vector: Some(&ground[..4]),
            dt_ns: Some(0.5),
            ..Default::default()
        };
        let population = |excite, amplitude, axis_rad| -> Result<f64> {
            let check = Kernel::new("check_cnot", &target, |builder| {
                let control = builder.qudit(source)?;
                let neighbor = builder.qudit(neighbor)?;
                let mut control = builder.drive_line(&control)?;
                let mut neighbor = builder.drive_line(&neighbor)?;
                if excite {
                    let flip = control.calibration(builder, Gate::X, [0, 1])?;
                    builder.drive_calibrated(&mut control, flip)?;
                }
                match axis_rad {
                    Some(axis_rad) => {
                        cnot(builder, &mut control, &mut neighbor, [amplitude, axis_rad])
                    }
                    None => controlled_turn(builder, &mut control, &mut neighbor, amplitude),
                }
            })?;
            let program = compile(&check, &options)?.lower(&[])?;
            let result = simulate(&program, &pair)?;
            Ok(result
                .level_populations(neighbor)
                .ok_or("the target needs populations")?[1])
        };
        let [amplitude, axis_rad] = calibrate_cnot(population)?;
        let flipped = [
            population(false, amplitude, Some(axis_rad))?,
            population(true, amplitude, Some(axis_rad))?,
        ];
        let degrees = axis_rad.to_degrees().rem_euclid(360.0);
        println!(
            "{name:6}  {amplitude:9.4}  {degrees:10.1}  {:18.3}  {:9.3}",
            flipped[0], flipped[1]
        );
        assert!(
            (amplitude - expected.gate[0]).abs() < 1e-5,
            "{amplitude} != {}",
            expected.gate[0]
        ); // docs:hide
        assert!(
            (axis_rad - expected.gate[1]).abs() < 1e-5,
            "{axis_rad} != {}",
            expected.gate[1]
        ); // docs:hide
        assert!(
            flipped
                .into_iter()
                .zip(expected.flipped)
                .all(|(a, b)| (a - b).abs() < 1e-4),
            "{flipped:?} != {:?}",
            expected.flipped
        ); // docs:hide
        cnots[index] = [amplitude, axis_rad];
    }
    // [/docs:check_cnot]

    docs_snippets::region("encode");
    docs_snippets::region("logical");
    let encode = |axis| -> Result<SimulationResult> {
        let program = Kernel::new("encode", &target, |builder| {
            let source = builder.qudit(source)?;
            let mut drive = builder.drive_line(&source)?;
            let mut readout = builder.readout_line(&source)?;
            encode_and_measure(builder, &mut drive, &mut readout, cnots, axis)
        })?;
        let scheduled = compile(&program, &options)?.lower(&[])?;
        Ok(simulate(
            &scheduled,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[first, source, second],
                    qudit_frequency_hz: &reference.chain_frame_hz,
                    couplings: &couplings,
                    ..chain_physics
                },
                initial_state_vector: Some(&ground),
                dt_ns: Some(0.5),
                ..Default::default()
            },
        )?)
    };
    let z_setting = encode(CodeAxis::Z)?;
    let t_setting = encode(CodeAxis::T)?;
    let [space, along_t] = [in_code_space(&z_setting), parity(&t_setting)];
    let [space_expected, parity_expected] = reference.chain_state;
    assert!(
        (space - space_expected).abs() < 1e-5,
        "{space} != {space_expected}"
    );
    assert!(
        (along_t - parity_expected).abs() < 1e-5,
        "{along_t} != {parity_expected}"
    );
    assert!(
        (encoded_fidelity(&z_setting, &t_setting) - (space_expected + parity_expected) / 2.0).abs()
            < 1e-5
    );

    docs_snippets::region("inject");
    let mut chain_control: serde_json::Value = serde_json::from_str(&target.canonical_json())?;
    chain_control["control_system"] = reference.control_system.clone();
    let chain_target = Target::from_json(serde_json::to_vec(&chain_control)?)?;
    let injection = injected_t(&chain_target, &herald, 2, cnots, CodeAxis::T)?;
    let scheduled = compile(&injection, &options)?.lower(&[])?;
    assert_eq!(
        scheduled.duration_cycles()?,
        reference.injection_duration_cycles
    );
    let program = ControllerProgram::from_bytes(
        &scheduled.export_v2(&ExportOptions::new("t_chain", &chain_target))?,
    )?;
    let calls = program
        .calls
        .iter()
        .map(|call| -> Result<[i64; 3]> {
            let submit = call.submit_cycles.ok_or("herald needs a submission")?;
            let due = call.due_cycles.ok_or("herald needs an answer")?;
            let used = call
                .first_use_cycles
                .ok_or("herald result needs a branch")?;
            Ok([submit, due, used - due])
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(calls, reference.injection_calls);

    // [docs:injected_ideal]
    docs_snippets::region("injected_ideal"); // docs:hide
    let injected = |axis, readout_assignments| -> Result<SimulationResult> {
        let kernel = injected_t(&chain_target, &herald, 2, cnots, axis)?;
        let program = compile(&kernel, &options)?.lower(&[])?;
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[first, source, second],
                    qudit_frequency_hz: &reference.chain_frame_hz,
                    thermal_populations: &[0.0, 0.027, 0.0],
                    couplings: &couplings,
                    ..chain_physics
                },
                dt_ns: Some(0.5),
                handlers: &handlers,
                readout_assignments,
                ..Default::default()
            },
        )?;
        Ok(result.postselect(succeeded)?)
    };
    let report = |z_setting: &SimulationResult, t_setting: &SimulationResult| {
        let succeeded = z_setting.acceptance;
        let space = in_code_space(z_setting);
        let along_t = parity(t_setting);
        let fidelity = encoded_fidelity(z_setting, t_setting);
        println!("shots that succeeded: {succeeded:.4}");
        println!("in the code space:    {space:.3}");
        println!("parity along T:       {along_t:.3}");
        println!("fidelity with |T_L>:  {fidelity:.3}");
        [succeeded, space, along_t, fidelity]
    };
    let z_setting = injected(CodeAxis::Z, &[])?;
    let t_setting = injected(CodeAxis::T, &[])?;
    let ideal = report(&z_setting, &t_setting);
    check_values(ideal, reference.injected[0], 1e-5); // docs:hide
    // [/docs:injected_ideal]

    // [docs:injected_model]
    docs_snippets::region("injected_model"); // docs:hide
    let probabilities: &[&[f64]] = &[&[0.995, 0.005], &[0.01, 0.99]];
    let assignments = [first, source, second].map(|qudit| ReadoutAssignment {
        qudit,
        probabilities,
    });
    let z_model = injected(CodeAxis::Z, &assignments)?;
    let t_model = injected(CodeAxis::T, &assignments)?;
    let modeled = report(&z_model, &t_model);
    check_values(modeled, reference.injected[1], 1e-5); // docs:hide
    // [/docs:injected_model]
    Ok(())
}

fn check_values<const N: usize>(actual: [f64; N], expected: [f64; N], tolerance: f64) {
    assert!(
        actual
            .into_iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < tolerance),
        "{actual:?} differs from Python {expected:?} by more than {tolerance}"
    );
}
