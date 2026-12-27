// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    Comparison, CompileOptions, Expr, IrLevel, MS, NS, NumericType, S,
    classical::{
        calibration::{GoldenSection, golden_section_step, t1_update, t1_wait},
        calibration_loop::ParameterStore,
        emulation::{EmulationOptions, LinkSelector, ServiceTime, Transport, emulate},
        random_index,
    },
    compile, kernel,
    simulation::{
        BranchCoverage, ClassicalHandler, Complex64, CpuProgramOptions, SimOptions,
        SimulationResult, simulate,
    },
    system::{
        QuantumSystem,
        drift::{Drift, DriftLaw, DriftParameter, QuditParameter, ReadoutParameter},
    },
    wire::Value,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct TimeoutReference {
    clock_ghz: f64,
    timeout_ns: f64,
    timing: Timing,
    branches: Vec<Branch>,
    nominal_latencies: Vec<bool>,
    sampled_in_time_weight: f64,
    late_population: f64,
    times_ns: [f64; 2],
}

#[derive(Deserialize)]
struct Timing {
    submit_cycles: i64,
    due_cycles: i64,
    taken_cycles: i64,
}

#[derive(Deserialize)]
struct Branch {
    levels: Vec<i64>,
    probability: f64,
    in_time: bool,
    answer: Option<bool>,
    start_ns: f64,
}

fn decoded(answer: &[Value]) -> Option<bool> {
    match answer {
        [] => None,
        [Value::U8(bits)] => Some(bits[0] != 0),
        _ => unreachable!("the decoder replies with one bit"),
    }
}

fn check_drift_batch(
    fixture: &serde_json::Value,
    batch: usize,
    truth: [f64; 3],
    result: &SimulationResult,
) {
    let expected = &fixture["guide"]["points"][batch];
    for (field, (actual, tolerance)) in truth.into_iter().zip([2e-6, 1e-7, 1e-7]).enumerate() {
        let python = expected[field + 1].as_f64().unwrap();
        assert!((actual - python).abs() < tolerance);
    }
    let python = expected[4].as_f64().unwrap();
    let excited = result.level_population(0, 1).unwrap();
    assert!(
        (excited - python).abs() < 1e-5,
        "batch {batch}: Rust P(1) {excited}, Python {python}"
    );
}

fn check_search_feedback(result: &SimulationResult, reference: &serde_json::Value) {
    let mut excited_after_convergence = 0.0;
    for branch in &result.branches {
        let expected = reference["feedback"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| {
                let outcomes = case["outcomes"].as_array().unwrap();
                outcomes
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .eq(branch.levels.iter().copied())
            })
            .expect("one reference for every measurement path");
        assert_eq!(branch.calls.len(), 4);
        for (call, answer) in branch
            .calls
            .iter()
            .zip(expected["answers"].as_array().unwrap())
        {
            let [Value::F64(state), Value::F64(point), Value::F64(done)] = call.answer.as_slice()
            else {
                panic!("expected state, point and convergence flag")
            };
            for (&actual, value) in state.iter().zip(answer[0].as_array().unwrap()) {
                if let Some(expected) = value.as_f64() {
                    assert!((actual - expected).abs() < 1e-8);
                } else {
                    assert_eq!(actual, -1.0);
                }
            }
            assert!((point[0] - answer[1].as_f64().unwrap()).abs() < 1e-8);
            assert_eq!(done[0], answer[2].as_f64().unwrap());
        }
        assert_eq!(branch.calls[2].answer[2], Value::F64(vec![1.0]));
        assert_eq!(branch.calls[3].answer, branch.calls[2].answer);
        if branch.levels[3] == 1 {
            excited_after_convergence += branch.probability;
        }
    }
    assert!(excited_after_convergence < 1e-6);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn declaration_examples(functions: &[ClassicalFunction]) {
        for function in functions {
            declare_classical(function)?;
        }
    }
    let mut declarations = Vec::new();

    // [docs:declare]
    docs_snippets::region("declare"); // docs:hide
    let mut decode = ClassicalFunction::new("decode__1", 4500.0);
    decode.minimum_ns = 3000.0;
    decode.nominal_ns = 3500.0;
    decode.link = 0; // gpu
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    declarations.push(decode.clone()); // docs:hide
    // [/docs:declare]

    // [docs:variable_signature]
    docs_snippets::region("variable_signature"); // docs:hide
    for length in [1, 3] {
        let mut flip = ClassicalFunction::new(format!("flip__{length}"), 100.0);
        flip.args = vec![ClassicalType::Bits(length)];
        flip.results = vec![ClassicalType::Bits(length)];
        declarations.push(flip); // docs:hide
    }
    // [/docs:variable_signature]

    // [docs:fixed_signature]
    docs_snippets::region("fixed_signature"); // docs:hide
    let mut frozen = ClassicalFunction::new("frozen", 4500.0);
    frozen.link = 0; // gpu
    frozen.args = vec![ClassicalType::Bits(24), ClassicalType::I32Array(4)];
    frozen.results = vec![ClassicalType::Bits(4)];
    declarations.push(frozen); // docs:hide
    // [/docs:fixed_signature]

    // [docs:external]
    docs_snippets::region("external"); // docs:hide
    let mut table = ClassicalFunction::new("table", 50.0);
    table.link = 2; // feedback
    table.args = vec![ClassicalType::Bits(3)];
    table.results = vec![ClassicalType::F64];
    declarations.push(table); // docs:hide

    let mut decode_six = ClassicalFunction::new("decode__6", 4500.0);
    decode_six.link = 0; // gpu
    decode_six.args = vec![ClassicalType::Bits(6)];
    decode_six.results = vec![ClassicalType::F64, ClassicalType::Bits(2)];
    declarations.push(decode_six); // docs:hide

    let mut echo = ClassicalFunction::new("echo__6", 4500.0);
    echo.link = 0; // gpu
    echo.args = vec![ClassicalType::Bits(6)];
    echo.results = vec![ClassicalType::Bits(6)];
    declarations.push(echo); // docs:hide
    // [/docs:external]

    // [docs:deadline]
    docs_snippets::region("deadline"); // docs:hide
    let mut correct = ClassicalFunction::new("correct", 800.0);
    correct.reaction_deadline_ns = Some(1500.0);
    correct.link = 2; // feedback
    correct.args = vec![ClassicalType::Bits(8)];
    correct.results = vec![ClassicalType::Bits(8)];
    declarations.push(correct); // docs:hide
    // [/docs:deadline]

    // [docs:links]
    docs_snippets::region("links"); // docs:hide
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "classical-links",
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -200.0e6,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {
            "links": {
                "gpu": {"fixed_ns": 100.0, "bytes_per_ns": 10.0, "feedback_ns": 50.0},
                "controller": {"fixed_ns": 4.0, "feedback_ns": 8.0, "slots": 4},
            },
        },
    }))?;
    let target = system.target()?;
    // [/docs:links]
    // The target assigns indices to its named links.
    let target_json: serde_json::Value = serde_json::from_str(&target.canonical_json())?;
    let links = target_json["control_system"]["links"]
        .as_array()
        .ok_or("no links")?;
    decode.link = u32::try_from(
        links
            .iter()
            .position(|link| link["name"] == "gpu")
            .ok_or("no gpu link")?,
    )?;

    // [docs:feed_forward]
    docs_snippets::region("feed_forward"); // docs:hide
    #[kernel]
    fn feed_forward(decode: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = readout(&mut acquisition, probe)?;
        let mut submitted =
            submit_classical(decode, &[ClassicalArgument::Measurements(&[measurement])])?;
        let reply = wait_classical(&mut submitted, Some(4000.0))?;
        let (Some(in_time), [ClassicalAnswer::Bit(correction)]) =
            (reply.in_time, reply.answers.as_slice())
        else {
            return Err(BuildError::InvalidInput(
                "expected one correction and a timeout flag",
            ));
        };
        sync(&mut control, &mut acquisition)?;
        let flip = square(NS.checked_scale(20.0)?, 0.16)?;
        if in_time {
            if *correction {
                drive(&mut control, flip)?;
            }
        } else if measurement {
            drive(&mut control, flip)?;
        }
        Ok(())
    }
    let scheduled =
        compile(&feed_forward(&target, &decode)?, &CompileOptions::default())?.lower(&[])?;
    // [/docs:feed_forward]
    let ir = scheduled.mlir(IrLevel::Pulse)?;
    assert!(ir.contains("classical.submit"));
    assert!(ir.contains("classical.wait"));

    // [docs:simulate_timeout]
    docs_snippets::region("simulate_timeout"); // docs:hide
    let handler = |request: &[Value]| {
        let [Value::U8(bits)] = request else {
            return Err(cudaq_pulse::Error::InvalidSimulationInput(
                "expected one bit field".into(),
            ));
        };
        Ok(vec![Value::U8(vec![u8::from(bits[0] != 0)])])
    };
    let plus = [Complex64::new(FRAC_1_SQRT_2, 0.0); 2];
    let handlers = [ClassicalHandler {
        function: &decode.name,
        handle: &handler,
    }];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        initial_state_vector: Some(&plus),
        dt_ns: Some(0.05),
        handlers: &handlers,
        latency_branching: true,
        ..Default::default()
    };
    let result = simulate(&scheduled, &options)?;
    for branch in &result.branches {
        let call = &branch.calls[0];
        println!(
            "{:?} {:.6} {:?}",
            branch.levels,
            branch.probability,
            decoded(&call.answer)
        );
    }
    // [/docs:simulate_timeout]

    let reference: TimeoutReference =
        serde_json::from_str(include_str!("../../../tests/parity/classical_timeout.json"))?;
    assert_eq!(result.branches.len(), reference.branches.len());
    assert_eq!(result.times_ns, reference.times_ns);
    for expected in &reference.branches {
        let branch = result
            .branches
            .iter()
            .find(|branch| {
                branch.levels == expected.levels && branch.calls[0].in_time == expected.in_time
            })
            .ok_or("missing timeout branch")?;
        let [call] = branch.calls.as_slice() else {
            unreachable!("one decoder call")
        };
        assert!((branch.probability - expected.probability).abs() < 1e-12);
        assert_eq!(decoded(&call.answer), expected.answer);
        assert_eq!(call.start_ns, expected.start_ns);
        assert_eq!(
            call.start_ns,
            reference.timing.submit_cycles as f64 / reference.clock_ghz
        );
        assert_eq!(
            call.timing.due_ns,
            reference.timing.due_cycles as f64 / reference.clock_ghz
        );
        assert_eq!(
            call.timing.taken_ns,
            Some(reference.timing.taken_cycles as f64 / reference.clock_ghz)
        );
        assert_eq!(call.timing.timeout_ns, Some(reference.timeout_ns));
    }
    let fallback = result.postselect(|branch| !branch.calls[0].in_time)?;
    let late_population = fallback.level_population(0, 1).unwrap();
    assert!(
        (late_population - reference.late_population).abs() < 1e-6,
        "Rust {late_population}, Python {}",
        reference.late_population
    );
    let nominal = simulate(
        &scheduled,
        &SimOptions {
            latency_branching: false,
            ..options
        },
    )?;
    assert_eq!(
        nominal
            .branches
            .iter()
            .map(|b| b.calls[0].in_time)
            .collect::<Vec<_>>(),
        reference.nominal_latencies
    );
    let sampled = simulate(
        &scheduled,
        &SimOptions {
            latency_branching: false,
            branches: BranchCoverage::Sampled,
            shots_count: Some(2000),
            seed: Some(19),
            ..options
        },
    )?;
    let sampled_in_time: f64 = sampled
        .branches
        .iter()
        .filter(|branch| branch.calls[0].in_time)
        .map(|branch| branch.probability)
        .sum();
    assert_eq!(sampled.records.as_ref().unwrap().len(), 2000);
    assert!((sampled_in_time - reference.sampled_in_time_weight).abs() < 0.045);

    // [docs:emulate_decoder]
    docs_snippets::region("emulate_decoder"); // docs:hide
    let transports = [(
        LinkSelector::Name("gpu"),
        Transport {
            fixed_ns: 1_500.0,
            jitter_ns: 300.0,
            ..Transport::default()
        },
    )];
    let run = emulate(
        &scheduled,
        &EmulationOptions {
            shots_count: 200,
            handlers: &handlers,
            link_transports: &transports,
            service_time: ServiceTime::None,
            seed: Some(1),
            ..EmulationOptions::default()
        },
    )?;
    let late_fraction = run.late_fraction();
    let calls_per_second = run.calls_per_second();
    // [/docs:emulate_decoder]
    assert_eq!(run.calls.len(), 200);
    assert!((0.0..1.0).contains(&late_fraction));
    assert!(calls_per_second > 0.0);

    // [docs:variable_wait]
    docs_snippets::region("variable_wait"); // docs:hide
    let mut update = ClassicalFunction::new("update_t1__1", 200.0);
    update.args = vec![
        ClassicalType::Bits(1),
        ClassicalType::F64,
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    update.results = vec![ClassicalType::F64; 3];
    #[kernel]
    fn bounded_wait(update: &ClassicalFunction, clock: f64) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(NS.checked_scale(500.0)?, 0.05)?;
        let measurement = readout(&mut acquisition, probe)?;
        let mut submitted = submit_classical(
            update,
            &[
                ClassicalArgument::Measurements(&[measurement]),
                ClassicalArgument::Numbers(&[1.0.into()]),
                ClassicalArgument::Numbers(&[1.0.into()]),
                ClassicalArgument::Numbers(&[2000.0.into()]),
            ],
        )?;
        let reply = wait_classical(&mut submitted, None)?;
        let [_, _, ClassicalAnswer::Number(tau_ns)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a wait duration"));
        };
        sync(&mut control, &mut acquisition)?;
        variable_wait(&mut control, tau_ns.clone() * clock, 200, Some(40_000))
    }
    let wait = bounded_wait(&target, &update, target.clock_ghz())?;
    let scheduled = compile(&wait, &CompileOptions::default())?.lower(&[])?;
    // [/docs:variable_wait]
    assert!(
        scheduled
            .mlir(IrLevel::Pulse)?
            .contains("pulse.variable_wait")
    );

    let qec_system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1", "name": "two-ancillas", "clock_ghz": 2.0,
        "qudits": [
            {"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0},
            {"index": 1, "frequency_hz": 5.1e9, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0},
        ],
        "control_system": {"links": {"gpu": {"fixed_ns": 100.0, "bytes_per_ns": 10.0}}},
    }))?;
    let qec_target = qec_system.target()?;
    let deadline_ns = 75_000.0;
    // [docs:qec_messages]
    docs_snippets::region("qec_messages"); // docs:hide
    use cudaq_pulse::classical::qec::DecoderEndpoint;

    let decoder = DecoderEndpoint::new(0, 0)?; // decoder 0 on the GPU link
    #[kernel]
    fn qec_round(decoder: DecoderEndpoint, deadline_ns: f64) {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut first_line = readout_line(&first)?;
        let mut second_line = readout_line(&second)?;
        let pulse = square(NS.checked_scale(400.0)?, 0.05)?;
        let s0 = readout(&mut first_line, pulse)?;
        let s1 = readout(&mut second_line, pulse)?;
        qec_enqueue_syndromes(decoder, &[s0, s1], 0)?;
        let mut call = qec_get_corrections(decoder, 3, false, 75_000.0)?;
        let reply = wait_classical(&mut call, Some(deadline_ns))?;
        assert_eq!(reply.answers.len(), 3);
    }
    let qec_round = qec_round(&qec_target, decoder, deadline_ns)?;
    let scheduled = compile(&qec_round, &CompileOptions::default())?.lower(&[])?;
    // [/docs:qec_messages]
    let ir = scheduled.mlir(IrLevel::Pulse)?;
    assert!(ir.contains("enqueue_syndromes__0_2"));
    assert!(ir.contains("get_corrections__0_3"));

    let controller = links
        .iter()
        .position(|link| link["name"] == "controller")
        .ok_or("no controller link")?;
    let controller = u32::try_from(controller)?;
    // [docs:t1_estimator]
    docs_snippets::region("t1_estimator"); // docs:hide
    let mut t1 = ClassicalFunction::new("t1_estimator", 200.0);
    t1.link = controller;
    t1.args = vec![
        ClassicalType::Bits(1),
        ClassicalType::F64,
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    t1.results = vec![ClassicalType::F64; 3];
    declarations.push(t1); // docs:hide
    let estimate_t1 = |survived, alpha, beta, wait_ns| {
        let (alpha, beta) = t1_update(alpha, beta, survived, wait_ns)?;
        let next_wait = t1_wait(alpha, beta, 1.0).clamp(100.0, 10_000.0);
        Ok::<_, cudaq_pulse::classical::calibration::CalibrationError>([alpha, beta, next_wait])
    };
    let [alpha, beta, wait] = estimate_t1(true, 2.0, 4000.0, 2000.0)?;
    println!("{alpha:.1} {beta:.1} {wait:.1}");
    // [/docs:t1_estimator]
    assert!(
        !declaration_examples(&target, &declarations)?
            .packed_words()
            .is_empty()
    );

    // [docs:converged_search]
    docs_snippets::region("converged_search"); // docs:hide
    let mut golden_step = ClassicalFunction::new("golden_step", 400.0);
    golden_step.link = controller;
    golden_step.args = vec![ClassicalType::Bits(1), ClassicalType::F64Array(7)];
    golden_step.results = vec![
        ClassicalType::F64Array(7),
        ClassicalType::F64,
        ClassicalType::F64,
    ];
    let initial = GoldenSection::start(-4e6, 4e6, 3.1e6)?;
    let wire_state = |state: GoldenSection| {
        state
            .as_floats()
            .map(|value| if value.is_nan() { -1.0 } else { value })
    };
    #[kernel]
    fn converged_search(
        golden_step: &ClassicalFunction,
        initial_state: [f64; 7],
        initial_point: f64,
    ) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let mut state = initial_state
            .into_iter()
            .map(Expr::from)
            .collect::<Vec<_>>();
        let mut point = Expr::from(initial_point);
        let mut done = Expr::from(0.0);
        for _ in 0..4 {
            let searching = compare_classical(Comparison::Less, done, 0.5, NumericType::F64)?;
            if searching {
                shift_frequency(control.tone(), point.clone())?;
                let probe = square(800, PI / 400.0)?;
                drive(&mut control, probe)?;
                shift_frequency(control.tone(), -point.clone())?;
            }
            sync(&mut control, &mut acquisition)?;
            let probe = square(400, 0.05)?;
            let measured = readout(&mut acquisition, probe)?;
            let mut call = submit_classical(
                golden_step,
                &[
                    ClassicalArgument::Measurements(&[measured]),
                    ClassicalArgument::Numbers(&state),
                ],
            )?;
            let reply = wait_classical(&mut call, None)?;
            let [
                packed @ ..,
                ClassicalAnswer::Number(next),
                ClassicalAnswer::Number(flag),
            ] = reply.answers.as_slice()
            else {
                return Err(BuildError::InvalidInput(
                    "expected optimizer state, point and convergence flag",
                ));
            };
            state = packed
                .iter()
                .map(|value| match value {
                    ClassicalAnswer::Number(value) => Ok(value.clone()),
                    _ => Err(BuildError::InvalidInput(
                        "expected floating-point optimizer state",
                    )),
                })
                .collect::<Result<_, _>>()?;
            point = next.clone();
            done = flag.clone();
            sync(&mut control, &mut acquisition)?;
            if measured {
                let reset = square(40, PI / 20.0)?;
                drive(&mut control, reset)?;
            }
        }
        Ok(())
    }
    let search = converged_search(
        &target,
        &golden_step,
        wire_state(initial),
        initial.next_point(),
    )?;
    let search = compile(&search, &CompileOptions::default())?.lower(&[])?;
    let handle = |arguments: &[Value]| {
        let [Value::U8(outcome), Value::F64(packed)] = arguments else {
            return Err(cudaq_pulse::Error::InvalidSimulationInput(
                "expected a bit and optimizer state".into(),
            ));
        };
        let [lo, hi, c, d, fc, fd, tolerance] = packed.as_slice() else {
            return Err(cudaq_pulse::Error::InvalidSimulationInput(
                "expected seven optimizer values".into(),
            ));
        };
        let cost = |value: f64| if value == -1.0 { f64::NAN } else { value };
        let state =
            GoldenSection::from_floats(&[*lo, *hi, *c, *d, cost(*fc), cost(*fd), *tolerance])
                .map_err(|error| cudaq_pulse::Error::InvalidSimulationInput(error.to_string()))?;
        let (state, point, done) = golden_section_step(state, 1.0 - f64::from(outcome[0]));
        Ok(vec![
            Value::F64(wire_state(state).to_vec()),
            Value::F64(vec![point]),
            Value::F64(vec![f64::from(u8::from(done))]),
        ])
    };
    let search_result = simulate(
        &search,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            dt_ns: Some(1.0),
            handlers: &[ClassicalHandler {
                function: &golden_step.name,
                handle: &handle,
            }],
            ..Default::default()
        },
    )?;
    // [/docs:converged_search]
    let expected = serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_search.json"
    ))?;
    check_search_feedback(&search_result, &expected);

    // [docs:random_index]
    docs_snippets::region("random_index"); // docs:hide
    let mut coin = random_index(2)?;
    coin.link = controller;

    #[kernel]
    fn maybe_flip(coin: &ClassicalFunction) -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        let mut call = submit_classical(coin, &[])?;
        let reply = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(index)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a random index"));
        };
        if compare_classical(Comparison::Equal, index.clone(), 1_i64, NumericType::I64)? {
            drive(&mut line, square(20, 0.1)?)?;
        }
        Ok(())
    }

    let coin_program =
        compile(&maybe_flip(&target, &coin)?, &CompileOptions::default())?.lower(&[])?;
    let ensemble = simulate(
        &coin_program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    assert_eq!(ensemble.branches.len(), 2);
    assert!(
        ensemble
            .branches
            .iter()
            .all(|branch| (branch.probability - 0.5).abs() < 1e-12)
    );
    // [/docs:random_index]

    // [docs:parameter_store]
    docs_snippets::region("parameter_store"); // docs:hide
    let mut store = ParameterStore::new([("wait_ns", 2000.0)])?;
    let reader = store.reader("wait_ns", controller, 20.0, Some([0.0, 20_000.0]))?;
    #[kernel]
    fn read_a_wait(reader: &ClassicalFunction, clock: f64) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut submitted = submit_classical(reader, &[])?;
        let reply = wait_classical(&mut submitted, None)?;
        let [ClassicalAnswer::Number(wait_ns)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected one wait duration"));
        };
        variable_wait(&mut control, wait_ns.clone() * clock, 0, Some(40_000))
    }
    let shot = read_a_wait(&target, reader.function(), target.clock_ghz())?;
    let program = compile(&shot, &CompileOptions::default())?.lower(&[])?;
    for (iteration, next_wait) in [3000.0, 1000.0].into_iter().enumerate() {
        let handle = |_: &[Value]| {
            reader
                .answer(&store)
                .map(|answer| vec![answer])
                .map_err(|error| cudaq_pulse::Error::InvalidSimulationInput(error.to_string()))
        };
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    ..Default::default()
                },
                handlers: &[ClassicalHandler {
                    function: &reader.function().name,
                    handle: &handle,
                }],
                ..Default::default()
            },
        )?;
        let call = &result.branches[0].calls[0];
        let [Value::F64(wait_ns)] = call.answer.as_slice() else {
            return Err("expected one wait duration".into());
        };
        println!("wait: {:.0} ns", wait_ns[0]);
        store.set("wait_ns", next_wait, Some(i64::try_from(iteration)?))?;
    }
    // [/docs:parameter_store]

    let drift_gold: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/nested_drift.json"))?;
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "drift-probe",
        "model": {"kind": "transmon"},
        "qudits": [{
            "index": 0, "frequency_hz": 3_885_000_000.0, "anharmonicity_hz": -184.0e6,
            "t1_us": 0.0, "t2_star_us": 0.0,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}
        }],
    }))?;
    let target = system.target()?;
    #[kernel]
    fn drifted_ramsey() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let half_pi = square(40, PI / 40.0)?;
        drive(&mut control, half_pi)?;
        wait(&mut control, 2000)?;
        drive(&mut control, half_pi)?;
    }
    let scheduled = compile(&drifted_ramsey(&target)?, &CompileOptions::default())?.lower(&[])?;

    // [docs:nested_drift]
    docs_snippets::region("nested_drift"); // docs:hide
    let chip = QuantumSystem::from_spec("transmon_surface17")?;
    let hour = S.checked_scale(3600.0)?;
    let drift = Drift::new(
        [
            (
                DriftParameter::Qudit(0, QuditParameter::FrequencyHz),
                DriftLaw::OrnsteinUhlenbeck {
                    sigma: 200e3,
                    correlation_time: S.checked_scale(10.0)?,
                },
            ),
            (
                DriftParameter::Readout(3, ReadoutParameter::DispersiveShiftHz),
                DriftLaw::RandomWalk {
                    sigma: 20e3,
                    per: hour.clone(),
                },
            ),
            (
                DriftParameter::CouplingStrength([14, 4]),
                DriftLaw::OrnsteinUhlenbeck {
                    sigma: 5e4,
                    correlation_time: hour,
                },
            ),
        ],
        5,
    )?;
    let bare_calibration = chip.qudits()[&0].frequency.compiler_hz();
    let calibrated_frame = target.qudit_frequencies_hz()[0];
    let mut age = S.checked_scale(0.0)?;
    let batch_time = MS.checked_scale(20.0)?;
    for batch in 0..100 {
        let qpu = drift.at(&chip, &age)?;
        let true_frequency = qpu.true_qudits()[&0].frequency.compiler_hz();
        let true_shift = qpu.true_qudits()[&3]
            .readout
            .as_ref()
            .and_then(|readout| readout.fields()["dispersive_shift_hz"].as_f64())
            .ok_or("missing dispersive shift")?;
        let true_coupling = qpu
            .true_couplings()
            .iter()
            .find(|edge| matches!(edge.qudits, [4, 14] | [14, 4]))
            .and_then(|edge| edge.strength_hz)
            .ok_or("missing coupling strength")?;
        let offset_hz = true_frequency - bare_calibration;
        let result = simulate(
            &scheduled,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    qudit_frequency_hz: &[calibrated_frame + offset_hz],
                    drive_scale_rad_per_ns: &[1.0],
                    ..Default::default()
                },
                dt_ns: Some(0.25),
                shots_count: Some(400),
                seed: Some(5),
                ..Default::default()
            },
        )?;
        let snapshot = [true_frequency, true_shift, true_coupling];
        check_drift_batch(&drift_gold, batch, snapshot, &result); // docs:hide
        let _batch = (result, snapshot);
        age = age.checked_add(&batch_time)?;
    }
    // [/docs:nested_drift]
    Ok(())
}
