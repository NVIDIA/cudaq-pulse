// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_1_SQRT_2;

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Cond, Error, Gate, Kernel, Target, compile,
    export::{ControllerProgram, ExportOptions},
    simulation::{ClassicalHandler, Complex64, CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
    wire::Value as WireValue,
};
use cudaq_pulse_examples::{ExampleResult, surface17, transmon_target};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Reference {
    carrier: i64,
    frame_hz: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_star_ns: f64,
    thermal: f64,
    drive_scale: f64,
    control_system: Value,
    timing_cycles: [i64; 3],
    times_ns: [f64; 2],
    branches: Vec<BranchReference>,
    ground: f64,
}

#[derive(Deserialize)]
struct BranchReference {
    levels: Vec<i64>,
    probability: f64,
    in_time: bool,
    answer: Option<bool>,
}

// [docs:declare]
fn decoder() -> ClassicalFunction {
    let mut decode = ClassicalFunction::new("decode__1", 4500.0);
    decode.minimum_ns = 2900.0;
    decode.nominal_ns = 3800.0;
    decode.link = 0; // gpu
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    decode
}

fn decode_bit(request: &[WireValue]) -> Result<Vec<WireValue>, Error> {
    if let [WireValue::U8(syndrome)] = request
        && let [bit] = syndrome.as_slice()
    {
        Ok(vec![WireValue::U8(vec![u8::from(*bit != 0)])])
    } else {
        Err(Error::InvalidSimulationInput(
            "decoder expects one syndrome bit".into(),
        ))
    }
}
// [/docs:declare]

// [docs:deadline]
fn correct_if_needed<'target>(
    target: &'target Target,
    carrier: i64,
    decode: &ClassicalFunction,
) -> BuildResult<Kernel<'target>> {
    Kernel::new("correct_if_needed", target, |kernel| {
        let qudit = kernel.qudit(carrier)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;

        let outcome = kernel.readout_calibrated(&mut readout, measurement)?;
        let mut request =
            kernel.submit_classical(decode, &[ClassicalArgument::Measurements(&[outcome])])?;
        let reply = kernel.wait_classical(&mut request, Some(4000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(answer)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "decoder needs one reply bit and a timeout flag",
            ));
        };

        let arrived = Cond::from(in_time);
        let needs_flip = (arrived.clone() & *answer) | (!arrived & Cond::from(outcome));
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.if_cond(&needs_flip, |kernel, reached| {
            if reached {
                kernel.drive_calibrated(&mut drive, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:deadline]

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../targets/classical_calls.json"))?;
    docs_snippets::region("declare");
    docs_snippets::region("deadline");

    // [docs:link_and_compile]
    docs_snippets::region("link_and_compile"); // docs:hide
    let mut system = surface17::physical_system()?.as_dict();
    system["control_system"] = json!({"links": {"gpu": {"feedback_ns": 50}}});
    let linked = QuantumSystem::from_dict(&system)?.target()?;
    let linked: Value = serde_json::from_str(&linked.canonical_json())?;
    let base = transmon_target()?;
    let mut description: Value = serde_json::from_str(&base.canonical_json())?;
    description["control_system"] = linked["control_system"].clone();
    let target = Target::from_json(description.to_string())?;
    let decode = decoder();
    let carrier = reference.carrier;
    let kernel = correct_if_needed(&target, carrier, &decode)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    // [/docs:link_and_compile]
    assert_eq!(description["control_system"], reference.control_system);

    // [docs:timing]
    docs_snippets::region("timing"); // docs:hide
    let bytes = scheduled.export_v2(&ExportOptions::new("transmon_surface17", &target))?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    let [call] = program.calls.as_slice() else {
        return Err("the kernel needs one decoder call".into());
    };
    let submit = call
        .submit_cycles
        .ok_or("decoder submission needs a time")?;
    let due = call.due_cycles.ok_or("decoder answer needs a deadline")?;
    let first_use = call.first_use_cycles.ok_or("correction uses the answer")?;
    let link = call.link_name.as_deref().ok_or("decoder needs a link")?;
    let function = call.function.strip_suffix("__1").unwrap_or(&call.function);
    let [submit_ns, due_ns] = [submit, due].map(|cycles| cycles as f64 / program.clock_ghz);
    let slack = first_use - due;

    println!("function:      {function} on {link}");
    println!("request sent:  {submit_ns:.1} ns");
    println!("answer due:    {due_ns:.1} ns");
    println!("slack:         {slack} cycles");
    // [/docs:timing]
    assert_eq!([submit, due, slack], reference.timing_cycles);

    // [docs:simulate]
    docs_snippets::region("simulate"); // docs:hide
    let equal_superposition = [
        Complex64::new(FRAC_1_SQRT_2, 0.0),
        Complex64::new(FRAC_1_SQRT_2, 0.0),
        Complex64::default(),
    ];
    let handlers = [ClassicalHandler {
        function: &decode.name,
        handle: &decode_bit,
    }];
    let result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[carrier],
                level_counts: &[3],
                qudit_frequency_hz: &[reference.frame_hz],
                anharmonicity_hz: &[reference.anharmonicity_hz],
                drive_scale_rad_per_ns: &[reference.drive_scale],
                t1_ns: &[reference.t1_ns],
                t2_ns: &[reference.t2_star_ns],
                thermal_populations: &[reference.thermal],
                ..Default::default()
            },
            initial_state_vector: Some(&equal_superposition),
            dt_ns: Some(0.05),
            handlers: &handlers,
            latency_branching: true,
            ..Default::default()
        },
    )?;
    let in_time: f64 = result
        .branches
        .iter()
        .filter(|branch| branch.calls[0].in_time)
        .map(|branch| branch.probability)
        .sum();
    let ground = result
        .level_population(carrier, 0)
        .ok_or("missing carrier")?;
    println!("answers in time:    {in_time:.3}");
    println!("ground state after: {ground:.3}");
    // [/docs:simulate]
    assert_eq!(result.times_ns, reference.times_ns);
    assert_eq!(result.branches.len(), reference.branches.len());
    for expected in reference.branches {
        let branch = result
            .branches
            .iter()
            .find(|branch| {
                branch.levels == expected.levels && branch.calls[0].in_time == expected.in_time
            })
            .ok_or("missing decoder branch")?;
        let answer = match branch.calls[0].answer.as_slice() {
            [] => None,
            [WireValue::U8(bits)] => Some(bits[0] != 0),
            _ => return Err("expected one reply bit or a timeout".into()),
        };
        assert_eq!(answer, expected.answer);
        assert!(
            (branch.probability - expected.probability).abs() < 1e-6,
            "levels {:?}: Rust probability {}, Python {}",
            branch.levels,
            branch.probability,
            expected.probability,
        );
    }
    assert!(
        (ground - reference.ground).abs() < 1e-5,
        "Rust ground population {ground}, Python {}",
        reference.ground,
    );
    Ok(())
}
