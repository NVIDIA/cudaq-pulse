// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalCallTiming,
    ClassicalFunction, ClassicalType, CompileOptions, Error, ErrorKind, Param, PulseWarning,
    Schedule, Scheduled, Target, compile, kernel,
    simulation::{
        BranchCoverage, CallRecord, ClassicalHandler, ClassicalHandlerWithHistory, Complex64,
        CpuProgramOptions, ReadoutAssignment, SimOptions, SimulationIntegrator, SimulationResult,
        qubit_gate_metrics, simulate, simulate_sweep,
    },
    system::QuantumSystem,
    wire::Value,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    target: serde_json::Value,
    cases: Vec<Case>,
}

#[cfg(feature = "macros")]
#[test]
fn a_bare_kernel_pads_unreached_loop_readouts() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    use cudaq_pulse::{ExitWhen, LoopExit, LoopMode};

    #[kernel]
    fn until_zero(exit: LoopExit) {
        let carrier = qudit(0)?;
        let mut acquisition = readout_line(&carrier)?;
        let probe = square(40, 0.05)?;
        repeat(0..3, LoopMode::Recorded, {
            let result = readout(&mut acquisition, probe)?;
            leave_if(result, ExitWhen::False, exit)?;
        })?;
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let options = CompileOptions::default();
    let leave = compile(&until_zero(&target, LoopExit::Leave)?, &options).unwrap_err();
    assert!(leave.to_string().contains("a loop that is left"), "{leave}");

    let program = compile(&until_zero(&target, LoopExit::RunOut)?, &options)?.lower(&[])?;
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            readout_assignments: &[ReadoutAssignment {
                qudit: 0,
                probabilities: &[&[0.5, 0.5], &[0.5, 0.5]],
            }],
            ..Default::default()
        },
    )?;
    let mut probabilities = BTreeMap::new();
    for branch in &result.branches {
        *probabilities.entry(branch.levels.as_slice()).or_insert(0.0) += branch.probability;
    }
    assert_eq!(probabilities.len(), 4);
    for (levels, probability) in [
        ([0, -1, -1], 0.5),
        ([1, 0, -1], 0.25),
        ([1, 1, 0], 0.125),
        ([1, 1, 1], 0.125),
    ] {
        close(probabilities[levels.as_slice()], probability);
    }
    Ok(())
}

#[test]
fn qubit_gate_metrics_rotate_the_output_into_the_requested_reference() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    #[kernel]
    fn gate_reference() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        wait(&mut line, 8)
    }
    let idle = gate_reference(&target).unwrap();
    let program = compile(&idle, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            ..Default::default()
        },
        ..Default::default()
    };
    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let turn = 0.7_f64;
    let identity = [[one, zero], [zero, one]];
    let metrics = qubit_gate_metrics(&program, &options, identity, turn).unwrap();
    let phase_error = (turn / 2.0).sin().powi(2);
    close(metrics.error, 2.0 * phase_error / 3.0);
    close(metrics.leakage, 0.0);
    close(metrics.process_fidelity, 1.0 - phase_error);
    close(metrics.pauli_errors[0], 0.0);
    close(metrics.pauli_errors[1], 0.0);
    close(metrics.pauli_errors[2], phase_error);

    let expected = [[one, zero], [zero, Complex64::new(turn.cos(), -turn.sin())]];
    let metrics = qubit_gate_metrics(&program, &options, expected, turn).unwrap();
    close(metrics.error, 0.0);
}

#[test]
fn active_reset_follows_either_readout_path() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    #[kernel]
    fn active_reset() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        let probe = square(32, 0.05)?;
        let measured = readout(&mut r, probe)?;
        sync(&mut d, &mut r)?;
        if measured {
            let inversion = square(40, std::f64::consts::PI / 20.0)?;
            drive(&mut d, inversion)?;
        }
        Ok(())
    }
    let kernel = active_reset(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let settings = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        ..CpuProgramOptions::default()
    };
    let vector = [Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0); 2];
    let options = SimOptions {
        program: settings,
        initial_state_vector: Some(&vector),
        shots_count: Some(96),
        seed: Some(7),
        ..SimOptions::default()
    };
    let exact = simulate(&scheduled, &options).unwrap();
    close(exact.level_population(0, 0).unwrap(), 1.0);
    for branch in exact.branches {
        close(branch.probability, 0.5);
    }
    let sampled = simulate(
        &scheduled,
        &SimOptions {
            branches: BranchCoverage::Sampled,
            ..options
        },
    )
    .unwrap();
    close(sampled.level_population(0, 0).unwrap(), 1.0);
    assert_eq!(sampled.records.as_ref().unwrap().len(), 96);
    assert_eq!(sampled.true_records(), sampled.records.as_deref());
    for branch in &sampled.branches {
        let count = sampled
            .records
            .as_ref()
            .unwrap()
            .iter()
            .filter(|row| **row == branch.levels)
            .count();
        close(branch.probability, count as f64 / 96.0);
    }

    let noisy = SimOptions {
        readout_assignments: &[ReadoutAssignment {
            qudit: 0,
            probabilities: &[&[0.8, 0.2], &[0.3, 0.7]],
        }],
        ..options
    };
    let exact = simulate(&scheduled, &noisy).unwrap();
    close(exact.level_population(0, 0).unwrap(), 0.75);
    for (branch, probability) in exact.branches.iter().zip([0.4, 0.1, 0.15, 0.35]) {
        close(branch.probability, probability);
    }
    assert_eq!(exact.branches.len(), 4);
    let keep_correct =
        |branch: &cudaq_pulse::simulation::Branch| branch.levels == branch.true_levels();
    let ambiguous = exact.postselect(keep_correct).unwrap();
    assert!(ambiguous.records.is_none());
    assert!(ambiguous.true_records().is_none());
    let correct = exact.postselect_with_shot_identity(keep_correct).unwrap();
    close(correct.acceptance, ambiguous.acceptance);
    assert_eq!(correct.density, ambiguous.density);
    close(correct.acceptance, 0.75);
    close(correct.level_population(0, 0).unwrap(), 1.0);
    assert!(
        correct
            .records
            .as_ref()
            .is_some_and(|records| !records.is_empty())
    );
    assert_eq!(correct.records.as_deref(), correct.true_records());

    let sampled = simulate(
        &scheduled,
        &SimOptions {
            branches: BranchCoverage::Sampled,
            ..noisy
        },
    )
    .unwrap();
    let records = sampled.records.as_ref().unwrap();
    let true_records = sampled.true_records().unwrap();
    assert_eq!(records.len(), 96);
    assert_eq!(true_records.len(), records.len());
    assert!(
        records
            .iter()
            .zip(true_records)
            .any(|(reported, actual)| reported != actual)
    );
    let same = records
        .iter()
        .zip(true_records)
        .filter(|(reported, actual)| reported == actual)
        .count();
    close(sampled.level_population(0, 0).unwrap(), same as f64 / 96.0);
    assert!(
        simulate(
            &scheduled,
            &SimOptions {
                initial_state_vector: Some(&[Complex64::new(1.0, 0.0); 2]),
                ..options
            },
        )
        .is_err()
    );
}

#[derive(Deserialize)]
struct Case {
    angle: f64,
    measurements: Vec<(i64, Vec<i64>, i64, f64, f64)>,
    branches: Vec<(Vec<i64>, f64, Vec<f64>)>,
    density: Vec<[f64; 2]>,
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-9, "{actual} != {expected}");
}

#[test]
fn relaxation_preserves_the_thermal_state() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    #[kernel]
    fn thermal_wait() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        wait(&mut line, 200)
    }
    let kernel = thermal_wait(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let equilibrium = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        t1_ns: &[80.0],
        t2_ns: &[120.0],
        thermal_populations: &[0.2],
        ..CpuProgramOptions::default()
    };
    let options = SimOptions {
        program: equilibrium,
        dt_ns: Some(0.25),
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &options).unwrap();
    close(result.level_population(0, 1).unwrap(), 0.2);
    let mut excited = [Complex64::default(); 4];
    excited[3].real = 1.0;
    for t1_ns in [80.0, 40.0, 80.0] {
        let program = CpuProgramOptions {
            initial_density: &excited,
            t1_ns: &[t1_ns],
            ..equilibrium
        };
        let result = simulate(&scheduled, &SimOptions { program, ..options }).unwrap();
        close(
            result.level_population(0, 1).unwrap(),
            0.2 + 0.8 * (-100.0_f64 / t1_ns).exp(),
        );
    }
}

#[test]
fn expectation_stops_and_readout_match_the_python_ensemble() {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let z = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-1.0, 0.0),
    ];
    #[kernel]
    fn turn_and_read() -> BuildResult<()> {
        let angle = Param::<f64>::new(0, "angle");
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        let wave = square(40, angle.expr() / 20.0)?;
        drive(&mut d, wave)?;
        expectation(&[q], "pauli_z")?;
        sync(&mut d, &mut r)?;
        let wave = square(32, 0.05)?;
        readout(&mut r, wave)?;
        expectation(&[q], "pauli_z")?;
        Ok(())
    }
    let operators = [(0, z.as_slice()), (1, z.as_slice())];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..CpuProgramOptions::default()
        },
        shots_count: Some(12),
        seed: Some(43),
        expectations: &operators,
        ..SimOptions::default()
    };
    let kernel = turn_and_read(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let arguments = fixture
        .cases
        .iter()
        .map(|case| [Argument::Float(case.angle)]);
    let sweep = simulate_sweep(&compiled, &[fixture.cases.len()], arguments, &options).unwrap();
    assert_eq!(sweep.shape(), [fixture.cases.len()]);
    assert_eq!(sweep.members().len(), fixture.cases.len());
    for (result, case) in sweep.members().iter().zip(fixture.cases) {
        assert_eq!(result.measurements.len(), case.measurements.len());
        for (actual, (readout, iteration, qudit, start, end)) in
            result.measurements.iter().zip(case.measurements)
        {
            assert_eq!(actual.readout, readout);
            assert_eq!(actual.iteration, iteration);
            assert_eq!(actual.qudit, qudit);
            close(actual.start_ns, start);
            close(actual.end_ns, end);
        }
        assert_eq!(result.branches.len(), case.branches.len());
        for (actual, (levels, probability, values)) in result.branches.iter().zip(case.branches) {
            assert_eq!(actual.levels, levels);
            close(actual.probability, probability);
            for (number, expected) in values.into_iter().enumerate() {
                close(actual.values[&(number as i64)].real, expected);
            }
        }
        for (actual, [real, imag]) in result.density.density().iter().zip(case.density) {
            close(actual.real, real);
            close(actual.imaginary, imag);
        }
        assert_eq!(result.records.as_ref().unwrap().len(), 12);
    }

    let scheduled = compiled.lower(&[Argument::Float(1.0)]).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let cases = &fixture["simulate_expectation_options"];
    for (name, options) in [
        (
            "iq",
            SimOptions {
                iq: true,
                ..options
            },
        ),
        (
            "sampled",
            SimOptions {
                branches: BranchCoverage::Sampled,
                ..options
            },
        ),
    ] {
        let error = simulate(&scheduled, &options).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{name}");
        assert_eq!(error.to_string(), cases[name].as_str().unwrap(), "{name}");
        assert!(error.location().is_none());
        assert_eq!(error.problems().count(), 0);
    }
}

#[test]
fn typed_returned_expectations_match_python() {
    use cudaq_pulse::{
        Error, Expectation, KernelRunError, Measurement,
        simulation::{ExpectationStatistics, ExpectationWeight},
    };
    use serde_json::{Value, json};

    #[kernel]
    fn returned_expectations() -> BuildResult<(Expectation, [Expectation; 1], i64)> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        drive(&mut line, square(8, 0.0)?)?;
        let first = expectation_value(&[q], "pauli_z")?;
        wait(&mut line, 32)?;
        let second = expectation_value(&[q], "pauli_z")?;
        Ok((first, [second], 7))
    }

    #[kernel]
    fn mixed_return() -> BuildResult<(Measurement, Expectation)> {
        let q = qudit(0)?;
        let mut line = readout_line(&q)?;
        let measured = readout(&mut line, square(16, 0.05)?)?;
        let mean = expectation_value(&[q], "pauli_z")?;
        Ok((measured, mean))
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_ensemble.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/returned_expectations.json"
    ))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    let z = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-1.0, 0.0),
    ];
    let program = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        ..CpuProgramOptions::default()
    };
    let options = CompileOptions::default();
    let simulation = SimOptions {
        program,
        dt_ns: Some(0.05),
        expectations: &[(0, &z), (1, &z)],
        ..SimOptions::default()
    };
    let kernel = returned_expectations(&target).unwrap();
    let result = kernel
        .evaluate_returned(&options, &[], &[], &simulation)
        .unwrap();
    let (first, [second], constant) = result.returned;
    let weight = |value: ExpectationStatistics| match value.weight {
        ExpectationWeight::Probability(probability) => json!(probability),
        ExpectationWeight::Shots(shots) => json!(shots),
        ExpectationWeight::Trajectories(count) => json!(count),
    };
    assert_eq!(
        json!([first.value.real, [second.value.real], constant]),
        expected["returned"]
    );
    assert_eq!(
        json!([first.error, [second.error], Value::Null]),
        expected["errors"]
    );
    assert!(expected["counts"][2].is_null());
    close(
        weight(first).as_f64().unwrap(),
        expected["counts"][0].as_f64().unwrap(),
    );
    close(
        weight(second).as_f64().unwrap(),
        expected["counts"][1][0].as_f64().unwrap(),
    );

    let kernel = mixed_return(&target).unwrap();
    let sampled = SimOptions {
        shots_count: Some(3),
        seed: Some(7),
        expectations: &[(0, &z)],
        ..simulation
    };
    let shots = kernel
        .simulate_returned(&options, &[], &[], &sampled)
        .unwrap()
        .returned;
    let levels = shots.iter().map(|(level, _)| *level).collect::<Vec<_>>();
    let stats = shots[0].1;
    assert!(shots.iter().all(|(_, other)| *other == stats));
    assert_eq!(json!([levels, stats.value.real]), expected["sampled"]);
    assert_eq!(
        json!([Value::Null, stats.error]),
        expected["sampled_errors"]
    );
    assert_eq!(
        json!([Value::Null, weight(stats)]),
        expected["sampled_counts"]
    );
    assert!(matches!(
        kernel.evaluate_returned(&options, &[], &[], &sampled),
        Err(KernelRunError::Simulation(Error::InvalidSimulationInput(_)))
    ));

    let cutoff = SimOptions {
        program: CpuProgramOptions {
            window_ns: Some([0.0, 5.0]),
            ..program
        },
        ..simulation
    };
    let late_expectation = returned_expectations(&target)
        .unwrap()
        .evaluate_returned(&options, &[], &[], &cutoff)
        .err()
        .unwrap();
    assert!(matches!(
        late_expectation,
        KernelRunError::Simulation(Error::MissingReturnExpectation(1))
    ));

    let sampled_cutoff = SimOptions {
        program: CpuProgramOptions {
            window_ns: Some([0.0, 1.0]),
            ..program
        },
        ..sampled
    };
    let late_measurement = kernel
        .simulate_returned(&options, &[], &[], &sampled_cutoff)
        .err()
        .unwrap();
    assert!(matches!(
        late_measurement,
        KernelRunError::Simulation(Error::MissingReturnMeasurement(0))
    ));
    for (error, name) in [
        (late_expectation, "expectation_cutoff"),
        (late_measurement, "measurement_cutoff"),
    ] {
        let KernelRunError::Simulation(error) = error else {
            panic!("expected a simulation error reading a returned value");
        };
        let diagnostic = &expected[name];
        assert_eq!(diagnostic["kind"], "ExecutionError");
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(
            error.to_string(),
            diagnostic["exact_message"]
                .as_str()
                .unwrap()
                .replace("t_end", "window_ns")
        );
        assert!(error.error_code().is_none() && diagnostic["code"].is_null());
        assert!(error.location().is_none() && diagnostic["location"].is_null());
        assert_eq!(
            error.problems().count(),
            diagnostic["problems"].as_array().unwrap().len()
        );
    }
}

#[derive(Deserialize)]
struct OptionCase {
    dims: Vec<usize>,
    times_ns: [f64; 2],
    measurements: Vec<(i64, Vec<i64>, i64, f64, f64)>,
    branches: Vec<(Vec<i64>, f64)>,
    density: Vec<[f64; 2]>,
}

fn check_simulation_options(result: &SimulationResult, case: &OptionCase) {
    assert_eq!(result.dims, case.dims);
    assert_eq!(result.times_ns, case.times_ns);
    assert_eq!(result.measurements.len(), case.measurements.len());
    for (measurement, (readout, iteration, qudit, start, end)) in
        result.measurements.iter().zip(&case.measurements)
    {
        assert_eq!(measurement.readout, *readout);
        assert_eq!(measurement.iteration, *iteration);
        assert_eq!(measurement.qudit, *qudit);
        close(measurement.start_ns, *start);
        close(measurement.end_ns, *end);
    }
    assert_eq!(result.branches.len(), case.branches.len());
    for (branch, (levels, probability)) in result.branches.iter().zip(&case.branches) {
        assert_eq!(branch.levels, *levels);
        close(branch.probability, *probability);
    }
    assert_eq!(result.density.density().len(), case.density.len());
    for (entry, [real, imaginary]) in result.density.density().iter().zip(&case.density) {
        close(entry.real, *real);
        close(entry.imaginary, *imaginary);
    }
}

#[test]
fn simulation_call_records_match_python() -> Result<(), Box<dyn std::error::Error>> {
    #[derive(Deserialize)]
    struct RecordCase {
        qudits: Vec<i64>,
        acceptance: f64,
        records: Vec<Vec<i64>>,
        true_records: Vec<Vec<i64>>,
        calls: Vec<ExpectedCall>,
        answers: Vec<i64>,
        missing: String,
    }

    #[derive(Deserialize)]
    struct ExpectedCall {
        function: String,
        compiled_name: String,
        inputs: Vec<Vec<u8>>,
        answer: i64,
        start_ns: f64,
        in_time: bool,
    }

    #[kernel]
    fn read_and_call(one: &ClassicalFunction, two: &ClassicalFunction) -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let probe = square(32, 0.05)?;
        let first = readout(&mut line, probe)?;
        let mut pending = submit_classical(one, &[ClassicalArgument::Measurements(&[first])])?;
        wait_classical(&mut pending, None)?;
        let second = readout(&mut line, probe)?;
        let mut pending =
            submit_classical(two, &[ClassicalArgument::Measurements(&[first, second])])?;
        wait_classical(&mut pending, None)?;
        Ok(())
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_ensemble.json"
    ))?;
    let reference = include_str!("../../../tests/parity/simulation_records.json");
    let case: RecordCase = serde_json::from_str(reference)?;
    let expected_options: OptionCase = serde_json::from_str(reference)?;
    let target = Target::from_json(fixture.target.to_string())?;
    let [one, two] = [1, 2].map(|width| {
        let mut function = ClassicalFunction::new(format!("inspect_bits__{width}"), 20.0);
        function.args = vec![ClassicalType::Bits(width)];
        function.results = vec![ClassicalType::I64];
        function
    });
    let kernel = read_and_call(&target, &one, &two)?;
    let program = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )?
    .lower(&[])?;
    let inspect_bits = |request: &[Value]| {
        let [Value::U8(bits)] = request else {
            panic!("expected one vector of bits")
        };
        Ok(vec![Value::I64(vec![
            bits.iter().copied().map(i64::from).sum(),
        ])])
    };
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            initial_state_vector: Some(&[Complex64::new(1.0, 0.0), Complex64::default()]),
            handlers: &[&one, &two].map(|function| ClassicalHandler {
                function: &function.name,
                handle: &inspect_bits,
            }),
            readout_assignments: &[ReadoutAssignment {
                qudit: 0,
                probabilities: &[&[0.0, 1.0], &[1.0, 0.0]],
            }],
            shots_count: Some(2),
            seed: Some(7),
            ..Default::default()
        },
    )?;
    check_simulation_options(&result, &expected_options);
    assert_eq!(result.qudits, case.qudits);
    close(result.acceptance, case.acceptance);
    assert_eq!(result.records.as_deref(), Some(case.records.as_slice()));
    assert_eq!(result.true_records(), Some(case.true_records.as_slice()));
    let [branch] = result.branches.as_slice() else {
        panic!("expected one deterministic branch")
    };
    assert_eq!(branch.calls.len(), case.calls.len());
    for (actual, expected) in branch.calls.iter().zip(case.calls) {
        assert_eq!(actual.declared_name(), expected.function);
        assert_eq!(actual.function, expected.compiled_name);
        assert_eq!(
            actual.arguments,
            expected
                .inputs
                .into_iter()
                .map(Value::U8)
                .collect::<Vec<_>>()
        );
        assert_eq!(actual.answer, [Value::I64(vec![expected.answer])]);
        close(actual.start_ns, expected.start_ns);
        assert_eq!(actual.in_time, expected.in_time);
    }
    let answers: Vec<_> = case
        .answers
        .into_iter()
        .map(|answer| [Value::I64(vec![answer])])
        .collect();
    let expected_answers: Vec<_> = answers.iter().map(|answer| answer.as_slice()).collect();
    assert_eq!(branch.answers_for("inspect_bits")?, expected_answers);
    assert_eq!(
        branch.answers("inspect_bits__1").next(),
        Some(answers[0].as_slice())
    );
    let error = branch.answers_for("missing").unwrap_err();
    assert!(matches!(error, Error::NotFound(_)));
    assert_eq!(error.to_string(), case.missing);
    Ok(())
}

#[test]
fn stateful_simulation_callback_sees_only_its_measurement_branch()
-> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn call_then_recall(
        remember: &ClassicalFunction,
        recall: &ClassicalFunction,
    ) -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let probe = square(32, 0.05)?;
        let measured = readout(&mut line, probe)?;
        let mut call = submit_classical(remember, &[ClassicalArgument::Measurements(&[measured])])?;
        let reply = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(value)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a numeric reply"));
        };
        let mut call = submit_classical(
            recall,
            &[ClassicalArgument::Numbers(std::slice::from_ref(value))],
        )?;
        wait_classical(&mut call, None)?;
        Ok(())
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_ensemble.json"
    ))?;
    let target = Target::from_json(fixture.target.to_string())?;
    let mut remember = ClassicalFunction::new("remember_bit", 12.0);
    remember.args = vec![ClassicalType::Bits(1)];
    remember.results = vec![ClassicalType::I64];
    let mut recall = ClassicalFunction::new("recall_bit", 12.0);
    recall.args = vec![ClassicalType::I64];
    recall.results = vec![ClassicalType::I64];
    let program = compile(
        &call_then_recall(&target, &remember, &recall)?,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )?
    .lower(&[])?;
    let remember_bit = |arguments: &[Value]| {
        let [Value::U8(bits)] = arguments else {
            panic!("expected one measurement argument");
        };
        let [bit] = bits.as_slice() else {
            panic!("expected one measured bit");
        };
        Ok(vec![Value::I64(vec![11 + i64::from(*bit)])])
    };
    let recall_bit = |arguments: &[Value], history: &[CallRecord]| {
        let [prior] = history else {
            panic!("expected one earlier call from this branch");
        };
        assert_eq!(prior.declared_name(), "remember_bit");
        assert!(prior.in_time);
        assert_eq!(prior.answer.as_slice(), arguments);
        let [Value::I64(values)] = prior.answer.as_slice() else {
            panic!("expected one numeric answer");
        };
        let [value] = values.as_slice() else {
            panic!("expected one numeric result");
        };
        Ok(vec![Value::I64(vec![100 + *value])])
    };
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            initial_state_vector: Some(&[Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0); 2]),
            handlers: &[ClassicalHandler {
                function: &remember.name,
                handle: &remember_bit,
            }],
            handlers_with_history: &[ClassicalHandlerWithHistory {
                function: &recall.name,
                handle: &recall_bit,
            }],
            ..Default::default()
        },
    )?;
    assert!(result.records.is_none());
    assert_eq!(result.branches.len(), 2);
    for (level, bit) in [(0, 0), (1, 1)] {
        let branch = result
            .branches
            .iter()
            .find(|b| b.levels == [level])
            .unwrap();
        close(branch.probability, 0.5);
        let [first, second] = branch.calls.as_slice() else {
            panic!("expected the two callbacks on each branch");
        };
        assert_eq!(first.arguments, [Value::U8(vec![bit])]);
        assert_eq!(second.declared_name(), "recall_bit");
        assert_eq!(second.answer, [Value::I64(vec![111 + level])]);
    }
    Ok(())
}

#[test]
fn simulation_timeout_uses_nominal_latency_without_shots_unless_requested()
-> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn timed_call(inspect: &ClassicalFunction) -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let probe = square(32, 0.05)?;
        let measured = readout(&mut line, probe)?;
        let mut call = submit_classical(inspect, &[ClassicalArgument::Measurements(&[measured])])?;
        wait_classical(&mut call, Some(20.0))?;
        Ok(())
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_ensemble.json"
    ))?;
    let target = Target::from_json(fixture.target.to_string())?;
    let mut inspect = ClassicalFunction::new("timed_inspect", 50.0);
    inspect.minimum_ns = 10.0;
    inspect.nominal_ns = 20.0;
    inspect.args = vec![ClassicalType::Bits(1)];
    inspect.results = vec![ClassicalType::I64];
    let program = compile(
        &timed_call(&target, &inspect)?,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )?
    .lower(&[])?;
    let reply = |_: &[Value]| Ok(vec![Value::I64(vec![19])]);
    let handlers = [ClassicalHandler {
        function: &inspect.name,
        handle: &reply,
    }];
    // At the mode, the triangular CDF is (20 - 10) / (50 - 10).
    for (shots_count, latency_branching, timely_probability) in [
        (None, false, 1.0),
        (None, true, 0.25),
        (Some(12), false, 0.25),
    ] {
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    ..Default::default()
                },
                initial_state_vector: Some(&[Complex64::new(1.0, 0.0), Complex64::default()]),
                handlers: &handlers,
                shots_count,
                seed: Some(7),
                latency_branching,
                ..Default::default()
            },
        )?;
        assert_eq!(result.records.as_ref().map(Vec::len), shots_count);
        for (in_time, weight) in [
            (true, timely_probability),
            (false, 1.0 - timely_probability),
        ] {
            let mut matching = result
                .branches
                .iter()
                .filter(|branch| branch.calls[0].in_time == in_time);
            if weight == 0.0 {
                assert!(matching.next().is_none());
                continue;
            }
            let branch = matching.next().unwrap();
            assert!(matching.next().is_none());
            close(branch.probability, weight);
            let [call] = branch.calls.as_slice() else {
                panic!("expected one timed callback per branch");
            };
            assert_eq!(call.timing.timeout_ns, Some(20.0));
            if in_time {
                assert_eq!(call.answer, [Value::I64(vec![19])]);
            } else {
                assert!(call.answer.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn triangular_latency_cdf_handles_both_sides_and_degenerate_bounds() {
    for ([minimum_ns, nominal_ns, maximum_ns], timeout_ns, expected) in [
        ([10.0, 20.0, 50.0], None, 1.0),
        ([10.0, 20.0, 50.0], Some(9.0), 0.0),
        ([10.0, 20.0, 50.0], Some(10.0), 0.0),
        ([10.0, 20.0, 50.0], Some(15.0), 1.0 / 16.0),
        ([10.0, 20.0, 50.0], Some(35.0), 13.0 / 16.0),
        ([10.0, 20.0, 50.0], Some(50.0), 1.0),
        ([10.0, 10.0, 50.0], Some(30.0), 0.75),
        ([10.0, 50.0, 50.0], Some(30.0), 0.25),
        ([20.0, 20.0, 20.0], Some(19.0), 0.0),
        ([20.0, 20.0, 20.0], Some(20.0), 1.0),
    ] {
        let timing = ClassicalCallTiming {
            minimum_ns,
            nominal_ns,
            maximum_ns,
            timeout_ns,
            due_ns: 0.0,
            taken_ns: None,
        };
        close(timing.in_time_probability(), expected);
    }
}

#[test]
fn code_state_qudits_and_cat_basis_match_python() -> Result<(), Box<dyn std::error::Error>> {
    #[derive(Deserialize)]
    struct CodeStatesFixture {
        system: serde_json::Value,
        initial_state: Vec<[f64; 2]>,
        projections: Vec<Projection>,
        cat_vectors: Vec<CatVectors>,
        cat_buffer_error: String,
    }
    #[derive(Deserialize)]
    struct Projection {
        qudit: i64,
        density: [[f64; 2]; 4],
        leakage: f64,
    }
    #[derive(Deserialize)]
    struct CatVectors {
        qudit: i64,
        levels: usize,
        vectors: [Vec<f64>; 2],
    }

    #[kernel]
    fn wait_on_two_carriers() -> BuildResult<()> {
        let mut first = drive_line(&qudit(0)?)?;
        let mut second = drive_line(&qudit(2)?)?;
        wait(&mut first, 32)?;
        wait(&mut second, 32)
    }

    let fixture: CodeStatesFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_code_states.json"
    ))?;
    let system = QuantumSystem::from_dict(&fixture.system)?;
    let target = system.target()?;
    let program =
        compile(&wait_on_two_carriers(&target)?, &CompileOptions::default())?.lower(&[])?;
    let initial_state: Vec<_> = fixture
        .initial_state
        .into_iter()
        .map(|[re, im]| Complex64::new(re, im))
        .collect();
    let result = simulate(
        &program,
        &SimOptions {
            initial_state_vector: Some(&initial_state),
            ..Default::default()
        },
    )?;
    for expected in fixture.projections {
        let actual = result.code_state(expected.qudit)?;
        close(actual.leakage, expected.leakage);
        for (actual, [re, im]) in actual
            .density_matrix
            .into_iter()
            .flatten()
            .zip(expected.density)
        {
            close(actual.real, re);
            close(actual.imaginary, im);
        }
    }

    let cat_system = QuantumSystem::from_dict(&serde_json::from_str(include_str!(
        "../../../tests/parity/systems/cat-model.json"
    ))?)?;
    let cat = cat_system.model().cat().unwrap();
    for expected in fixture.cat_vectors {
        let basis = cat.code_states(expected.qudit, expected.levels)?;
        for (actual, expected) in basis.into_iter().zip(expected.vectors) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual.real - expected).abs() <= 1e-12);
                assert_eq!(actual.imaginary, 0.0);
            }
        }
    }
    let error = cat.code_states(3, 4).unwrap_err();
    let Error::InvalidSimulationInput(reason) = error else {
        panic!("expected a buffer code-state error, got {error}")
    };
    assert_eq!(reason, fixture.cat_buffer_error);
    Ok(())
}

#[test]
fn simulation_options_match_python() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_ensemble.json"
    ))
    .unwrap();
    let cases: std::collections::BTreeMap<String, OptionCase> = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_options.json"
    ))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    #[kernel]
    fn delayed_readout() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut r = readout_line(&q)?;
        wait(&mut r, 32)?;
        let probe = square(32, 0.05)?;
        readout(&mut r, probe)?;
        Ok(())
    }
    let program = compile(
        &delayed_readout(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.75_f64.sqrt()),
    ];
    let common = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..CpuProgramOptions::default()
        },
        initial_state_vector: Some(&state),
        dt_ns: Some(0.05),
        ..SimOptions::default()
    };
    let exact_options = SimOptions {
        branches: BranchCoverage::All,
        shots_count: Some(1),
        seed: Some(17),
        integrator: Some(SimulationIntegrator::Rk4),
        ..common
    };
    let exact = simulate(&program, &exact_options).unwrap();
    check_simulation_options(&exact, &cases["exact"]);
    let exact_records = exact.records.as_ref().unwrap();
    assert_eq!(exact_records.len(), 1);
    assert!(
        exact
            .branches
            .iter()
            .any(|branch| branch.levels == exact_records[0]),
        "{exact_records:?}"
    );
    for (integrator, name) in [
        (SimulationIntegrator::Rk1, "rk1"),
        (SimulationIntegrator::Rk2, "rk2"),
        (SimulationIntegrator::Magnus, "magnus"),
        (SimulationIntegrator::CrankNicolson, "crank_nicolson"),
    ] {
        let error = simulate(
            &program,
            &SimOptions {
                integrator: Some(integrator),
                ..exact_options
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(&format!("integrator='{name}' is for backend='gpu'"))
        );
    }
    for branches in [BranchCoverage::All, BranchCoverage::Sampled] {
        let replay = |seed| {
            simulate(
                &program,
                &SimOptions {
                    branches,
                    shots_count: Some(32),
                    seed: Some(seed),
                    ..exact_options
                },
            )
            .unwrap()
            .records
            .unwrap()
        };
        let first = replay(0);
        let last = replay(u64::MAX);
        assert_eq!(first, replay(0));
        assert_eq!(last, replay(u64::MAX));
        assert_ne!(first, last);
    }

    let sampled = simulate(
        &program,
        &SimOptions {
            branches: BranchCoverage::Sampled,
            ..exact_options
        },
    )
    .unwrap();
    let [branch] = sampled.branches.as_slice() else {
        panic!("one shot must produce exactly one branch");
    };
    close(branch.probability, 1.0);
    assert_eq!(
        sampled.records.as_deref(),
        Some(std::slice::from_ref(&branch.levels))
    );
    let conditioned = exact
        .postselect(|path| path.levels == branch.levels)
        .unwrap();
    let sampled_density = sampled.density.density();
    let expected_density = conditioned.density.density();
    assert_eq!(sampled_density.len(), expected_density.len());
    for (actual, expected) in sampled_density.iter().zip(expected_density) {
        close(actual.real, expected.real);
        close(actual.imaginary, expected.imaginary);
    }

    let mut initial_density = [Complex64::default(); 9];
    initial_density[0].real = 0.25;
    initial_density[4].real = 0.5;
    initial_density[8].real = 0.25;
    let mixed = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                level_counts: &[3],
                initial_density: &initial_density,
                ..common.program
            },
            initial_state_vector: None,
            ..common
        },
    )
    .unwrap();
    check_simulation_options(&mixed, &cases["mixed"]);
    assert!(mixed.records.is_none());

    let cutoff = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                window_ns: Some([0.0, 4.0]),
                ..common.program
            },
            ..common
        },
    )
    .unwrap();
    check_simulation_options(&cutoff, &cases["cutoff"]);
    assert!(cutoff.records.is_none());

    let near_limit = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5005),
        Complex64::new(0.0, -0.5005),
        Complex64::new(0.5, 0.0),
    ];
    let near_limit = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                window_ns: Some([0.0, 0.0]),
                initial_density: &near_limit,
                ..common.program
            },
            initial_state_vector: None,
            ..common
        },
    )
    .unwrap();
    check_simulation_options(&near_limit, &cases["near_limit"]);
    assert!(near_limit.records.is_none());

    let diagonal = [
        Complex64::new(1.002, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-0.002, 0.0),
    ];
    let coherent = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.502),
        Complex64::new(0.0, -0.502),
        Complex64::new(0.5, 0.0),
    ];
    let wrong_size = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
    ];
    let invalid = [
        (
            SimOptions {
                accuracy: Some(0.0),
                dt_ns: None,
                ..common
            },
            "accuracy must be a positive finite number",
        ),
        (
            SimOptions {
                accuracy: Some(1e-10),
                ..common
            },
            "got both dt_ns and accuracy",
        ),
        (
            SimOptions {
                dt_ns: Some(0.0),
                ..common
            },
            "dt_ns must be finite and positive",
        ),
        (
            SimOptions {
                dt_ns: Some(f64::NAN),
                ..common
            },
            "dt_ns must be finite and positive",
        ),
        (
            SimOptions {
                dt_ns: Some(f64::INFINITY),
                ..common
            },
            "dt_ns must be finite and positive",
        ),
        (
            SimOptions {
                shots_count: Some(0),
                ..common
            },
            "shots_count must be a positive int",
        ),
        (
            SimOptions {
                branches: BranchCoverage::Sampled,
                ..common
            },
            "sampled branches require positive shots",
        ),
        (
            SimOptions {
                program: CpuProgramOptions {
                    level_counts: &[1],
                    ..common.program
                },
                initial_state_vector: None,
                ..common
            },
            "needs at least two levels",
        ),
        (
            SimOptions {
                initial_state_vector: Some(&wrong_size),
                ..common
            },
            "match the register",
        ),
    ];
    for (options, message) in invalid
        .into_iter()
        .chain([&diagonal, &coherent].map(|density| {
            (
                SimOptions {
                    program: CpuProgramOptions {
                        initial_density: density,
                        ..common.program
                    },
                    initial_state_vector: None,
                    ..common
                },
                "no eigenvalue below -0.001",
            )
        }))
    {
        let error = simulate(&program, &options).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidValue);
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[derive(Deserialize)]
struct DefaultsFixture {
    system: serde_json::Value,
    cases: std::collections::BTreeMap<String, DefaultsCase>,
}

#[derive(Deserialize)]
struct DefaultsCase {
    qudits: Vec<i64>,
    options: OptionCase,
}

#[test]
fn simulation_infers_carriers_levels_and_thermal_state_like_python() {
    let fixture: DefaultsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_defaults.json"
    ))
    .unwrap();
    let system = cudaq_pulse::system::QuantumSystem::from_dict(&fixture.system).unwrap();
    let target = system.target().unwrap();
    #[kernel]
    fn wait_on_two_carriers() -> BuildResult<()> {
        let high = qudit(5)?;
        let low = qudit(2)?;
        let mut high_drive = drive_line(&high)?;
        let mut low_drive = drive_line(&low)?;
        wait(&mut high_drive, 32)?;
        wait(&mut low_drive, 32)
    }
    let program = compile(
        &wait_on_two_carriers(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();

    let mut state = [Complex64::default(); 6];
    state[1].real = 1.0;
    for (name, options) in [
        ("defaults", SimOptions::default()),
        (
            "override_level",
            SimOptions {
                program: CpuProgramOptions {
                    level_counts: &[0, 0, 0, 0, 0, 2],
                    ..CpuProgramOptions::default()
                },
                ..SimOptions::default()
            },
        ),
        (
            "override_state",
            SimOptions {
                initial_state_vector: Some(&state),
                ..SimOptions::default()
            },
        ),
    ] {
        let result = simulate(&program, &options).unwrap();
        let case = &fixture.cases[name];
        assert_eq!(result.qudits, case.qudits);
        check_simulation_options(&result, &case.options);
    }

    let explicit = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[5, 2],
                level_counts: &[0, 0, 2, 0, 0, 3],
                ..CpuProgramOptions::default()
            },
            ..SimOptions::default()
        },
    )
    .unwrap();
    assert_eq!(explicit.qudits, [5, 2]);
    assert_eq!(explicit.dims, [3, 2]);
    close(explicit.density.probability(0).unwrap(), 1.0);
}

#[derive(Deserialize)]
struct TargetDynamicsFixture {
    systems: std::collections::BTreeMap<String, serde_json::Value>,
    cases: std::collections::BTreeMap<String, DefaultsCase>,
    missing_echo: std::collections::BTreeMap<String, String>,
    missing_carrier: String,
    coarse_step_warnings: std::collections::BTreeMap<String, String>,
}

#[test]
fn bare_simulation_target_dynamics_matches_python() {
    use cudaq_pulse::system::{Coupling, QuantumSystem, ResidualZZ};

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let bare = QuantumSystem::from_dict(&fixture.systems["bare"])
        .unwrap()
        .target()
        .unwrap();
    let dressed = QuantumSystem::from_dict(&fixture.systems["dressed"])
        .unwrap()
        .target()
        .unwrap();
    let dressed_complete = QuantumSystem::from_dict(&fixture.systems["dressed_complete"])
        .unwrap()
        .target()
        .unwrap();
    let moved = QuantumSystem::from_dict(&fixture.systems["moved"]).unwrap();
    #[kernel]
    fn wait_pair() -> BuildResult<()> {
        let high = qudit(1)?;
        let low = qudit(0)?;
        let mut high_drive = drive_line(&high)?;
        let mut low_drive = drive_line(&low)?;
        wait(&mut high_drive, 32)?;
        wait(&mut low_drive, 32)
    }
    #[kernel]
    fn wait_single() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        wait(&mut line, 32)
    }
    #[kernel]
    fn drive_single() -> BuildResult<()> {
        let carrier = qudit(1)?;
        let mut line = drive_line(&carrier)?;
        let wave = square(32, 0.06)?;
        drive(&mut line, wave)
    }
    let compile_options = CompileOptions::default();
    let pair = compile(&wait_pair(&bare).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let single = compile(&wait_single(&bare).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let dressed_single = compile(&drive_single(&dressed).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let moved_drive = compile(&drive_single(&bare).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();

    let dressed_pair = compile(&wait_pair(&dressed_complete).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();

    let single_state = [
        Complex64::new(0.4_f64.sqrt(), 0.0),
        Complex64::new(0.0, 0.6_f64.sqrt()),
    ];
    let pair_state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, 0.5),
    ];
    let defaults = SimOptions {
        dt_ns: Some(0.02),
        ..SimOptions::default()
    };
    let overridden_exchange = [Coupling {
        qudits: [0, 1],
        strength_hz: Some(0.0),
        calibrations: Vec::new(),
    }];
    let overridden_zz = [ResidualZZ {
        qudits: [0, 1],
        rate_hz: 0.0,
        levels: None,
    }];
    for (name, scheduled, options) in [
        (
            "decay",
            &single,
            SimOptions {
                initial_state_vector: Some(&single_state),
                ..defaults
            },
        ),
        (
            "coupled",
            &pair,
            SimOptions {
                initial_state_vector: Some(&pair_state),
                ..defaults
            },
        ),
        (
            "overrides",
            &pair,
            SimOptions {
                program: CpuProgramOptions {
                    t1_ns: &[0.0, 120.0, 60.0],
                    t2_ns: &[90.0, 25.0, 110.0],
                    couplings: &overridden_exchange,
                    residual_zz: &overridden_zz,
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(&pair_state),
                ..defaults
            },
        ),
        (
            "dressed_complete",
            &dressed_pair,
            SimOptions {
                initial_state_vector: Some(&pair_state),
                ..defaults
            },
        ),
        (
            "alternate_removed_interactions",
            &pair,
            SimOptions {
                program: CpuProgramOptions {
                    level_counts: &[2, 2],
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(&pair_state),
                quantum_system: Some(&moved),
                dt_ns: Some(0.005),
                ..SimOptions::default()
            },
        ),
        (
            "alternate_detuned_drive",
            &moved_drive,
            SimOptions {
                quantum_system: Some(&moved),
                dt_ns: Some(0.005),
                ..SimOptions::default()
            },
        ),
        (
            "dressed_spectators",
            &dressed_single,
            SimOptions {
                initial_state_vector: Some(&single_state),
                ..defaults
            },
        ),
    ] {
        let result =
            simulate(scheduled, &options).unwrap_or_else(|error| panic!("{name}: {error}"));
        let case = &fixture.cases[name];
        assert_eq!(result.qudits, case.qudits, "{name}");
        check_simulation_options(&result, &case.options);
    }
    let incomplete = QuantumSystem::from_dict(&fixture.systems["chain"]).unwrap();
    let error = simulate(
        &pair,
        &SimOptions {
            quantum_system: Some(&incomplete),
            ..SimOptions::default()
        },
    )
    .unwrap_err();
    let cudaq_pulse::Error::InvalidSimulationInput(message) = error else {
        panic!("{error}");
    };
    assert_eq!(message, fixture.missing_carrier);
}

#[test]
fn target_readout_assignments_match_python() {
    use cudaq_pulse::{ReadoutMode, system::QuantumSystem};

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = |name: &str| {
        QuantumSystem::from_dict(&fixture.systems[name])
            .unwrap()
            .target()
            .unwrap()
    };
    #[kernel]
    fn readout_pair() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut first = readout_line(&a)?;
        let mut second = readout_line(&b)?;
        readout(&mut first, square(32, 0.05)?)?;
        readout(&mut second, square(32, 0.05)?)?;
        Ok(())
    }
    #[kernel]
    fn readout_atom() -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut line = readout_line(&atom)?;
        wait(&mut line, 32)?;
        readout(&mut line, square(32, 0.05)?)?;
        Ok(())
    }
    let compile_options = CompileOptions::default();
    let pair = compile(
        &readout_pair(&target("dispersive")).unwrap(),
        &compile_options,
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let atom = compile(
        &readout_atom(&target("fluorescence")).unwrap(),
        &compile_options,
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let ground = Complex64::default();
    let excited = Complex64::new(1.0, 0.0);
    let pair_state = [ground, ground, ground, excited];
    let atom_state = [ground, excited];
    let assignments = [ReadoutAssignment {
        qudit: 0,
        probabilities: &[&[1.0, 0.0], &[0.0, 1.0]],
    }];
    for (name, program, state, overrides) in [
        ("modeled_dispersive", &pair, pair_state.as_slice(), &[][..]),
        (
            "modeled_custom_assignment",
            &pair,
            pair_state.as_slice(),
            assignments.as_slice(),
        ),
        (
            "modeled_fluorescence",
            &atom,
            atom_state.as_slice(),
            &[][..],
        ),
    ] {
        let result = simulate(
            program,
            &SimOptions {
                initial_state_vector: Some(state),
                dt_ns: Some(0.05),
                readout: ReadoutMode::Model,
                readout_assignments: overrides,
                ..SimOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = &fixture.cases[name];
        assert_eq!(result.qudits, expected.qudits, "{name}");
        check_simulation_options(&result, &expected.options);
    }
    let sampled = simulate(
        &pair,
        &SimOptions {
            initial_state_vector: Some(&pair_state),
            shots_count: Some(3),
            seed: Some(17),
            dt_ns: Some(0.05),
            readout: ReadoutMode::Model,
            ..SimOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        sampled.records.as_deref(),
        Some(&[vec![0, 0], vec![0, 0], vec![0, 0]][..])
    );
    assert_eq!(
        sampled.true_records(),
        Some(&[vec![1, 1], vec![1, 1], vec![1, 1]][..])
    );
}

#[test]
fn alternate_system_interactions_match_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    #[kernel]
    fn wait_pair() -> BuildResult<()> {
        let high = qudit(1)?;
        let low = qudit(0)?;
        let mut high_line = drive_line(&high)?;
        let mut low_line = drive_line(&low)?;
        wait(&mut high_line, 32)?;
        wait(&mut low_line, 32)
    }
    let zero = Complex64::default();
    let cat_state = [zero, zero, Complex64::new(1.0, 0.0), zero, zero, zero];
    let atom_state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, 0.5),
    ];
    for (case, original, alternate, state) in [
        (
            "alternate_cat",
            "cat_baseline",
            "cat_alternative",
            cat_state.as_slice(),
        ),
        (
            "alternate_neutral_atoms",
            "neutral_atoms_baseline",
            "neutral_atoms_alternative",
            atom_state.as_slice(),
        ),
    ] {
        let target = QuantumSystem::from_dict(&fixture.systems[original])
            .unwrap()
            .target()
            .unwrap();
        let alternate = QuantumSystem::from_dict(&fixture.systems[alternate]).unwrap();
        let program = compile(&wait_pair(&target).unwrap(), &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let result = simulate(
            &program,
            &SimOptions {
                quantum_system: Some(&alternate),
                initial_state_vector: Some(state),
                dt_ns: Some(0.005),
                ..SimOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{case}: {error}"));
        let expected = &fixture.cases[case];
        assert_eq!(result.qudits, expected.qudits, "{case}");
        check_simulation_options(&result, &expected.options);
    }
}

#[test]
fn time_dependent_cat_elimination_matches_python() {
    use cudaq_pulse::{CouplingPump, system::QuantumSystem};

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let system = |name: &str| QuantumSystem::from_dict(&fixture.systems[name]).unwrap();
    let target = system("shaped_cat").target().unwrap();
    let eliminated = system("eliminated_cat");
    let eliminated_target = eliminated.target().unwrap();

    #[kernel]
    fn shape_cat_pump(offset: f64) -> BuildResult<()> {
        let storage = qudit(0)?;
        let buffer = qudit(1)?;
        let mut storage_line = drive_line(&storage)?;
        let mut buffer_line = drive_line(&buffer)?;
        let mut pump = coupling_line(&[storage, buffer])?;
        let tone = coupling_tone(
            &pump,
            CouplingPump {
                frequency_hz: 1.0e9,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        sync(&mut storage_line, &mut buffer_line, &mut pump)?;
        shift_frequency(buffer_line.tone(), offset)?;
        drive_coupling_with_tone(&mut pump, gaussian(80, 0.8, 20)?, tone)?;
        drive(&mut buffer_line, gaussian(80, -0.16, 20)?)
    }

    let schedule = |target: &Target, offset: f64| {
        compile(
            &shape_cat_pump(target, offset).unwrap(),
            &CompileOptions::default(),
        )
        .unwrap()
        .lower(&[])
        .unwrap()
    };
    let options = SimOptions {
        quantum_system: Some(&eliminated),
        dt_ns: Some(0.025),
        ..SimOptions::default()
    };
    for (name, offset) in [("eliminated_cat", 0.0), ("detuned_eliminated_cat", 1e6)] {
        let program = schedule(&target, offset);
        let result = simulate(&program, &options).unwrap();
        let case = &fixture.cases[name];
        assert_eq!(result.qudits, case.qudits);
        check_simulation_options(&result, &case.options);
    }
    let program = schedule(&target, 0.0);
    let compiled_eliminated = schedule(&eliminated_target, 0.0);
    let result = simulate(
        &compiled_eliminated,
        &SimOptions {
            quantum_system: None,
            ..options
        },
    )
    .unwrap();
    check_simulation_options(&result, &fixture.cases["eliminated_cat"].options);

    let error = simulate(
        &program,
        &SimOptions {
            shots_count: Some(1),
            ..options
        },
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("does not simulate shots"),
        "{error}"
    );
}

#[test]
fn shaped_pulse_accuracy_matches_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.systems["accuracy"])
        .unwrap()
        .target()
        .unwrap();
    #[kernel]
    fn weak_shaped_drive() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        drive(&mut line, gaussian(800, 0.001, 120)?)
    }
    let program = compile(
        &weak_shaped_drive(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let options = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[2],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    let default = simulate(&program, &options).unwrap();
    let adaptive = simulate(
        &program,
        &SimOptions {
            accuracy: Some(1e-10),
            ..options
        },
    )
    .unwrap();
    let case = &fixture.cases["accuracy_shaped_drive"];
    assert_eq!(adaptive.qudits, case.qudits);
    check_simulation_options(&adaptive, &case.options);
    let explicit_modes = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                ..options.program
            },
            accuracy: Some(1e-10),
            ..options
        },
    )
    .unwrap();
    assert_eq!(explicit_modes.density, adaptive.density);
    assert_ne!(adaptive.density, default.density);
    for (left, right) in adaptive
        .density
        .density()
        .iter()
        .zip(default.density.density())
    {
        assert!((left.real - right.real).hypot(left.imaginary - right.imaginary) < 1e-10);
    }

    let large_options = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[5],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    let large = simulate(&program, &large_options).unwrap();
    let case = &fixture.cases["adaptive_large_shaped_drive"];
    assert_eq!(large.qudits, case.qudits);
    check_simulation_options(&large, &case.options);
    let fixed = simulate(
        &program,
        &SimOptions {
            dt_ns: Some(0.5 / 12.0),
            ..large_options
        },
    )
    .unwrap();
    assert_ne!(large.density, fixed.density);
}

#[test]
fn dense_cpu_divergence_matches_python() {
    use std::error::Error as _;

    use cudaq_pulse::NativeError;

    #[derive(Deserialize)]
    struct Fixture {
        coarse_dt_ns: f64,
        fine_dt_ns: f64,
        message: String,
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/simulation_divergence.json"
    ))
    .unwrap();
    let dynamics: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&dynamics.systems["accuracy"])
        .unwrap()
        .target()
        .unwrap();
    #[kernel]
    fn weak_shaped_drive() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        drive(&mut line, gaussian(400, 1e-6, 80.0)?)
    }
    let program = compile(
        &weak_shaped_drive(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let options = SimOptions {
        dt_ns: Some(fixture.coarse_dt_ns),
        program: CpuProgramOptions {
            level_counts: &[5],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    let error = simulate(&program, &options).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(error.to_string(), fixture.message);
    assert_eq!(error.error_code(), None);
    assert_eq!(error.location(), None);
    assert_eq!(error.problems().count(), 0);
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<NativeError>()
        .unwrap();
    assert_eq!(source.kind(), ErrorKind::InvalidValue);
    assert_eq!(
        source.message.as_deref(),
        Some("CPU simulation diverged; use smaller time steps")
    );

    let fine = simulate(
        &program,
        &SimOptions {
            dt_ns: Some(fixture.fine_dt_ns),
            ..options
        },
    )
    .unwrap();
    assert!(fine.coarse_step_warning().is_none());
    assert!(
        fine.density
            .density()
            .iter()
            .all(|entry| { entry.real.is_finite() && entry.imaginary.is_finite() })
    );
}

#[test]
fn explicit_timestep_warnings_match_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = |name: &str| {
        QuantumSystem::from_dict(&fixture.systems[name])
            .unwrap()
            .target()
            .unwrap()
    };
    #[kernel]
    fn wait_one() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        wait(&mut line, 32)
    }
    #[kernel]
    fn wait_pair() -> BuildResult<()> {
        let high = qudit(1)?;
        let low = qudit(0)?;
        let mut high_line = drive_line(&high)?;
        let mut low_line = drive_line(&low)?;
        wait(&mut high_line, 32)?;
        wait(&mut low_line, 32)
    }
    let compile_options = CompileOptions::default();
    let ladder = compile(&wait_one(&target("chain")).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let exchange = compile(&wait_pair(&target("bare")).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let ladder_state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, -0.5),
    ];
    let exchange_state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, 0.5),
    ];
    for (name, program, state, dt_ns) in [
        ("coarse_ladder", &ladder, &ladder_state, 0.25),
        ("coarse_exchange", &exchange, &exchange_state, 8.0),
    ] {
        let options = SimOptions {
            initial_state_vector: Some(state),
            dt_ns: Some(dt_ns),
            ..SimOptions::default()
        };
        let result = simulate(program, &options).unwrap();
        check_simulation_options(&result, &fixture.cases[name].options);
        assert_eq!(
            result.coarse_step_warning().unwrap().to_string(),
            fixture.coarse_step_warnings[name]
        );
        let fine = simulate(
            program,
            &SimOptions {
                dt_ns: Some(0.005),
                ..options
            },
        )
        .unwrap();
        assert!(fine.coarse_step_warning().is_none());
    }
}

#[test]
fn default_timestep_resolves_fast_exchange_like_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.systems["separated"])
        .unwrap()
        .target()
        .unwrap();
    #[kernel]
    fn separated_pair() -> BuildResult<()> {
        let high = qudit(1)?;
        let low = qudit(0)?;
        let mut high_line = drive_line(&high)?;
        let mut low_line = drive_line(&low)?;
        drive(&mut high_line, square(32, 0.02)?)?;
        wait(&mut low_line, 32)
    }
    let program = compile(
        &separated_pair(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, 0.5),
    ];
    let options = SimOptions {
        initial_state_vector: Some(&state),
        ..SimOptions::default()
    };
    let implicit = simulate(&program, &options).unwrap();
    check_simulation_options(&implicit, &fixture.cases["default_timestep"].options);
    assert!(implicit.coarse_step_warning().is_none());
    let explicit = simulate(
        &program,
        &SimOptions {
            dt_ns: Some(0.5 / 21.0),
            ..options
        },
    )
    .unwrap();
    assert_eq!(explicit.density, implicit.density);
}

#[test]
fn transition_resolved_decay_matches_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    #[kernel]
    fn wait_for_decay() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        wait(&mut line, 32)
    }
    let state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, -0.5),
    ];
    let uniform = 1.0 / 3.0_f64.sqrt();
    let truncated = [
        Complex64::new(uniform, 0.0),
        Complex64::new(0.0, uniform),
        Complex64::new(-uniform, 0.0),
    ];
    for (name, system, state, levels) in [
        ("chain", "chain", state.as_slice(), &[][..]),
        ("clique", "clique", state.as_slice(), &[][..]),
        ("disconnected", "disconnected", state.as_slice(), &[][..]),
        ("truncated_chain", "chain", truncated.as_slice(), &[3][..]),
    ] {
        let target = QuantumSystem::from_dict(&fixture.systems[system])
            .unwrap()
            .target()
            .unwrap();
        let program = compile(
            &wait_for_decay(&target).unwrap(),
            &CompileOptions::default(),
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    level_counts: levels,
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(state),
                dt_ns: Some(0.005),
                ..SimOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let case = &fixture.cases[name];
        assert_eq!(result.qudits, case.qudits, "{name}");
        check_simulation_options(&result, &case.options);
    }
}

#[test]
fn dephasing_calibration_matches_python() {
    use cudaq_pulse::{
        Dephasing, Error, S,
        system::{
            QuantumSystem,
            drift::{Drift, DriftLaw, DriftParameter, QuditParameter},
        },
    };

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    #[kernel]
    fn wait_for_echo() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        wait(&mut line, 32)
    }
    let schedule = |system: &str| {
        let target = QuantumSystem::from_dict(&fixture.systems[system])
            .unwrap()
            .target()
            .unwrap();
        compile(&wait_for_echo(&target).unwrap(), &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap()
    };
    let scalar = [
        Complex64::new(0.4_f64.sqrt(), 0.0),
        Complex64::new(0.0, 0.6_f64.sqrt()),
    ];
    let transition = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, -0.5),
    ];
    for (case, system, state, dt_ns, t2_ns) in [
        ("echo_scalar", "bare", scalar.as_slice(), 0.02, &[][..]),
        (
            "echo_transition",
            "chain",
            transition.as_slice(),
            0.005,
            &[][..],
        ),
        ("decay", "bare", scalar.as_slice(), 0.02, &[43.0][..]),
    ] {
        let result = simulate(
            &schedule(system),
            &SimOptions {
                program: CpuProgramOptions {
                    t2_ns,
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(state),
                dt_ns: Some(dt_ns),
                dephasing: Dephasing::HahnEcho,
                ..SimOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{case}: {error}"));
        let expected = &fixture.cases[case];
        assert_eq!(result.qudits, expected.qudits, "{case}");
        check_simulation_options(&result, &expected.options);
    }
    let calibrated = QuantumSystem::from_dict(&fixture.systems["bare"]).unwrap();
    let drift = Drift::new(
        [(
            DriftParameter::Qudit(0, QuditParameter::T2EchoUs),
            DriftLaw::ConstantRate {
                sigma: 0.015,
                per: S,
            },
        )],
        5,
    )
    .unwrap();
    let snapshot = drift
        .at(&calibrated, &S.checked_scale(0.8).unwrap())
        .unwrap();
    let result = snapshot
        .simulate(
            &schedule("bare"),
            &SimOptions {
                initial_state_vector: Some(&scalar),
                dt_ns: Some(0.02),
                dephasing: Dephasing::HahnEcho,
                ..SimOptions::default()
            },
        )
        .unwrap();
    check_simulation_options(&result, &fixture.cases["echo_drift"].options);
    for (system, expected) in &fixture.missing_echo {
        let error = simulate(
            &schedule(system),
            &SimOptions {
                dephasing: Dephasing::HahnEcho,
                ..SimOptions::default()
            },
        )
        .unwrap_err();
        let Error::InvalidSimulationInput(message) = error else {
            panic!("{system}: {error}");
        };
        assert_eq!(&message, expected, "{system}");
    }
}

#[test]
fn a_dressed_layout_warning_matches_python_when_neighbors_are_omitted() {
    #[kernel]
    fn wait_pair() {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut first = drive_line(&first)?;
        let mut second = drive_line(&second)?;
        wait(&mut first, 32)?;
        wait(&mut second, 32)?;
    }

    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let expected = &fixture["simulate_dressed_layout_warning"];
    for frames in ["dressed", "bare"] {
        let mut source = expected["system"].clone();
        source["frames"] = frames.into();
        let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
        let program = compile(&wait_pair(&target).unwrap(), &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let result = simulate(&program, &SimOptions::default()).unwrap();
        let actual = result.dressed_layout_warning().map(|warning| {
            let view: &dyn PulseWarning = warning;
            view.to_string()
        });
        let expected = (frames == "dressed").then(|| expected["exact_message"].as_str().unwrap());
        assert_eq!(actual.as_deref(), expected, "{frames}");
    }
}

#[test]
fn partial_dressed_layout_dynamics_match_python() {
    use cudaq_pulse::system::QuantumSystem;

    let fixture: TargetDynamicsFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_target_dynamics.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.systems["mixed_layout"])
        .unwrap()
        .target()
        .unwrap();
    #[kernel]
    fn wait_pair() -> BuildResult<()> {
        let high = qudit(1)?;
        let low = qudit(0)?;
        let mut high_line = drive_line(&high)?;
        let mut low_line = drive_line(&low)?;
        wait(&mut high_line, 32)?;
        wait(&mut low_line, 32)
    }
    #[kernel]
    fn wait_triple() -> BuildResult<()> {
        let high = qudit(2)?;
        let middle = qudit(1)?;
        let low = qudit(0)?;
        let mut high_line = drive_line(&high)?;
        let mut middle_line = drive_line(&middle)?;
        let mut low_line = drive_line(&low)?;
        wait(&mut high_line, 32)?;
        wait(&mut middle_line, 32)?;
        wait(&mut low_line, 32)
    }
    let compile_options = CompileOptions::default();
    let pair = compile(&wait_pair(&target).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let triple = compile(&wait_triple(&target).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let zero = Complex64::default();
    let pair_state = [
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.0, 0.5),
    ];
    let uniform = 1.0 / 3.0_f64.sqrt();
    let qutrit_state = [
        Complex64::new(uniform, 0.0),
        zero,
        Complex64::new(0.0, uniform),
        zero,
        zero,
        zero,
        Complex64::new(-uniform, 0.0),
        zero,
        zero,
    ];
    let triple_state = [
        zero,
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, 0.5),
        Complex64::new(-0.5, 0.0),
        Complex64::new(0.5, 0.0),
        zero,
        zero,
        zero,
    ];
    for (name, program, state, levels) in [
        (
            "partial_dressed_pair",
            &pair,
            pair_state.as_slice(),
            &[][..],
        ),
        (
            "partial_dressed_qutrits",
            &pair,
            qutrit_state.as_slice(),
            &[3, 3][..],
        ),
        (
            "partial_dressed_triple",
            &triple,
            triple_state.as_slice(),
            &[][..],
        ),
    ] {
        let result = simulate(
            program,
            &SimOptions {
                program: CpuProgramOptions {
                    level_counts: levels,
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(state),
                dt_ns: Some(0.005),
                ..SimOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let case = &fixture.cases[name];
        assert_eq!(result.qudits, case.qudits, "{name}");
        check_simulation_options(&result, &case.options);
    }
}

#[derive(Deserialize)]
struct Postselection {
    acceptance: f64,
    expectation: [f64; 3],
    density: Vec<[f64; 2]>,
    branches: Vec<(Vec<i64>, f64, Vec<f64>)>,
}

#[derive(Deserialize)]
struct PostselectionFixture {
    cases: std::collections::BTreeMap<String, Postselection>,
    empty_message: String,
}

fn postselection_program(record_expectation: bool) -> Scheduled {
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_ensemble.json"
    )))
    .unwrap();
    let target = Target::from_json(fixture.target.to_string()).unwrap();
    #[kernel]
    fn measure_twice_and_turn(record_expectation: bool) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut d = drive_line(&qudit)?;
        let mut r = readout_line(&qudit)?;
        for angle in [std::f64::consts::FRAC_PI_3, std::f64::consts::FRAC_PI_2] {
            let waveform = square(40, angle / 20.0)?;
            drive(&mut d, waveform)?;
            sync(&mut d, &mut r)?;
            let waveform = square(32, 0.05)?;
            readout(&mut r, waveform)?;
            sync(&mut d, &mut r)?;
        }
        if record_expectation {
            expectation(&[qudit], "pauli_z")?;
        }
        let waveform = square(40, std::f64::consts::FRAC_PI_2 / 20.0)?;
        drive(&mut d, waveform)
    }
    let kernel = measure_twice_and_turn(&target, record_expectation).unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn check_postselection(actual: &SimulationResult, expected: &Postselection) {
    close(actual.acceptance, expected.acceptance);
    assert_eq!(actual.branches.len(), expected.branches.len());
    for (branch, (levels, probability, values)) in actual.branches.iter().zip(&expected.branches) {
        assert_eq!(&branch.levels, levels);
        close(branch.probability, *probability);
        for (number, mean) in values.iter().enumerate() {
            close(branch.values[&(number as i64)].real, *mean);
        }
    }
    assert_eq!(actual.density.density().len(), expected.density.len());
    for (entry, [real, imaginary]) in actual.density.density().iter().zip(&expected.density) {
        close(entry.real, *real);
        close(entry.imaginary, *imaginary);
    }
}

#[test]
fn postselection_matches_python_conditional_states_and_acceptance() {
    let fixture: PostselectionFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/simulation_postselect.json"
    ))
    .unwrap();
    let expected = &fixture.cases;
    let z = [
        Complex64::new(1.0, 0.0),
        Complex64::default(),
        Complex64::default(),
        Complex64::new(-1.0, 0.0),
    ];
    let program = postselection_program(true);
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..CpuProgramOptions::default()
        },
        shots_count: Some(96),
        seed: Some(7),
        dt_ns: Some(0.05),
        expectations: &[(0, &z)],
        ..SimOptions::default()
    };
    let result = simulate(&program, &options).unwrap();
    let first = result.postselect(|branch| branch.levels[0] == 1).unwrap();
    check_postselection(&first, &expected["first"]);
    let both = first.postselect(|branch| branch.levels[1] == 0).unwrap();
    check_postselection(&both, &expected["both"]);
    close(both.expectation(0).unwrap().real, 1.0);
    assert_eq!(both.measurements, result.measurements);
    assert_eq!(both.times_ns, result.times_ns);
    assert_eq!(both.dims, result.dims);
    assert_eq!(both.qudits, result.qudits);
    let records: Vec<_> = result
        .records
        .as_ref()
        .unwrap()
        .iter()
        .filter(|row| row.as_slice() == [1, 0])
        .cloned()
        .collect();
    assert!(!records.is_empty());
    let sampled = both.expectation_statistics(0).unwrap();
    close(sampled.value.real, expected["both"].expectation[0]);
    assert_eq!(sampled.error, expected["both"].expectation[1]);
    assert_eq!(
        sampled.weight,
        cudaq_pulse::simulation::ExpectationWeight::Shots(records.len())
    );
    assert_eq!(both.records, Some(records));
    assert_eq!(both.true_records(), both.records.as_deref());
    assert_eq!(result.acceptance, 1.0);
    let empty = both.postselect(|_| false).unwrap_err();
    assert_eq!(empty.kind(), ErrorKind::InvalidValue);
    assert_eq!(empty.to_string(), fixture.empty_message);

    let exact = simulate(
        &program,
        &SimOptions {
            shots_count: None,
            ..options
        },
    )
    .unwrap();
    let first = exact.postselect(|branch| branch.levels[0] == 1).unwrap();
    let both = first.postselect(|branch| branch.levels[1] == 0).unwrap();
    for (result, case) in [(&first, "first"), (&both, "both")] {
        let stats = result.expectation_statistics(0).unwrap();
        let [value, error, probability] = expected[case].expectation;
        close(stats.value.real, value);
        assert_eq!(stats.error, error);
        let cudaq_pulse::simulation::ExpectationWeight::Probability(weight) = stats.weight else {
            panic!("expected the probability of reaching the statement");
        };
        close(weight, probability);
        assert_eq!(result.expectation_statistics(1), None);
    }
}

#[test]
fn sampled_postselection_acceptance_counts_kept_shots() {
    let result = simulate(
        &postselection_program(false),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..CpuProgramOptions::default()
            },
            branches: BranchCoverage::Sampled,
            shots_count: Some(128),
            seed: Some(7),
            dt_ns: Some(0.05),
            ..SimOptions::default()
        },
    )
    .unwrap();
    let first = result.postselect(|branch| branch.levels[0] == 1).unwrap();
    let both = first.postselect(|branch| branch.levels[1] == 0).unwrap();
    let records = both.records.as_ref().unwrap();
    assert!(!records.is_empty());
    assert!(records.iter().all(|row| row.as_slice() == [1, 0]));
    close(both.acceptance, records.len() as f64 / 128.0);
    close(both.branches[0].probability, 1.0);

    let mut ambiguous = result;
    let mut duplicate = ambiguous.branches[0].clone();
    duplicate.probability *= 0.25;
    ambiguous.branches[0].probability -= duplicate.probability;
    ambiguous.branches.push(duplicate.clone());
    // The record gives only the observed levels, which both branches share.
    let selected = ambiguous.postselect(|branch| *branch == duplicate).unwrap();
    assert!(selected.records.is_none());
}
