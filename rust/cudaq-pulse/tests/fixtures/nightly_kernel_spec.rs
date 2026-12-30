// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, LoadValue, Scheduled, Target, compile,
    export::ExportOptions,
    simulation::{CpuProgramOptions, SimOptions, SimulationResult, simulate, simulate_sweep},
    system::QuantumSystem,
};
use serde::Deserialize;

type RecordKernel = for<'a> fn(&'a Target) -> BuildResult<Kernel<'a>>;

include!(env!("CUDAQ_PULSE_NIGHTLY_KERNEL_SOURCE"));

#[derive(Deserialize)]
struct Case {
    name: String,
    packed_words: Vec<i64>,
    initial: Run,
    alternate: Option<Run>,
}

#[derive(Deserialize)]
struct Run {
    arguments: Vec<f64>,
    flat: String,
    simulation: Option<Simulation>,
}

impl Run {
    fn arguments(&self) -> Vec<Argument> {
        self.arguments
            .iter()
            .copied()
            .map(Argument::Float)
            .collect()
    }
}

#[derive(Deserialize)]
struct Simulation {
    dims: Vec<usize>,
    times_ns: [f64; 2],
    measurements: Vec<(i64, Vec<i64>, i64, f64, f64)>,
    branches: Vec<(Vec<i64>, f64)>,
    density: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct Corpus {
    seed: u64,
    quantum_system: String,
    target: serde_json::Value,
    simulation_step_ns: f64,
    cases: Vec<Case>,
}

fn check_simulation(context: &str, actual: &SimulationResult, expected: &Simulation) {
    let close = |actual: f64, expected: f64, tolerance: f64| {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{context}: got {actual}, expected {expected} within {tolerance}"
        );
    };
    // The CPU integrators may accumulate different floating-point rounding.
    let state_tolerance = 1e-7;
    assert_eq!(actual.dims, expected.dims, "{context}: dimensions");
    for (actual, expected) in actual.times_ns.into_iter().zip(expected.times_ns) {
        close(actual, expected, 1e-8);
    }
    assert_eq!(
        actual.measurements.len(),
        expected.measurements.len(),
        "{context}: readouts"
    );
    for (actual, (readout, iteration, qudit, start, end)) in
        actual.measurements.iter().zip(&expected.measurements)
    {
        assert_eq!(actual.readout, *readout, "{context}: readout index");
        assert_eq!(&actual.iteration, iteration, "{context}: readout iteration");
        assert_eq!(actual.qudit, *qudit, "{context}: readout carrier");
        close(actual.start_ns, *start, 1e-8);
        close(actual.end_ns, *end, 1e-8);
    }
    assert_eq!(
        actual.branches.len(),
        expected.branches.len(),
        "{context}: branches"
    );
    for (actual, (levels, probability)) in actual.branches.iter().zip(&expected.branches) {
        assert_eq!(&actual.levels, levels, "{context}: branch outcomes");
        close(actual.probability, *probability, state_tolerance);
    }
    let density = actual.density.density();
    assert_eq!(
        density.len(),
        expected.density.len(),
        "{context}: density size"
    );
    for (actual, [real, imaginary]) in density.iter().zip(&expected.density) {
        close(actual.real, *real, state_tolerance);
        close(actual.imaginary, *imaginary, state_tolerance);
    }
}

fn check_program(
    context: &str,
    program: &Scheduled,
    expected: &Run,
    export_options: &ExportOptions<'_>,
    simulation_options: &SimOptions<'_>,
) {
    let flat = program
        .export_v1(export_options, None)
        .unwrap_or_else(|error| panic!("{context}: {error}"));
    assert_eq!(flat, expected.flat.as_bytes(), "{context}: format /1");
    if let Some(expected) = &expected.simulation {
        let result = simulate(program, simulation_options)
            .unwrap_or_else(|error| panic!("{context}: {error}"));
        check_simulation(context, &result, expected);
    }
}

#[test]
fn seeded_kernel_language_export_and_runtime_match_python() -> Result<(), Box<dyn std::error::Error>>
{
    let corpus: Corpus =
        serde_json::from_str(include_str!(env!("CUDAQ_PULSE_NIGHTLY_KERNEL_CASES")))?;
    let target = Target::from_json(corpus.target.to_string())?;
    let physical_system = QuantumSystem::from_spec(corpus.quantum_system.as_str())?;
    let export_options = ExportOptions::new(&corpus.quantum_system, &target);
    let levels = vec![2; target.qudit_frequencies_hz().len()];
    let simulation_options = SimOptions {
        program: CpuProgramOptions {
            level_counts: &levels,
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(corpus.simulation_step_ns),
        quantum_system: Some(&physical_system),
        ..SimOptions::default()
    };
    assert!(!corpus.cases.is_empty());
    assert_eq!(corpus.cases.len(), RECORDERS.len());
    for (case, record) in corpus.cases.iter().zip(RECORDERS) {
        let context = format!("seed {}, kernel {}", corpus.seed, case.name);
        let kernel = record(&target).unwrap_or_else(|error| panic!("{context}: {error}"));
        assert_eq!(
            kernel.packed_words(),
            case.packed_words,
            "{context}: packed words"
        );
        let compiled = compile(&kernel, &CompileOptions::default())
            .unwrap_or_else(|error| panic!("{context}: {error}"));
        let arguments = case.initial.arguments();
        let scheduled = compiled
            .lower(&arguments)
            .unwrap_or_else(|error| panic!("{context}: {error}"));
        check_program(
            &context,
            &scheduled,
            &case.initial,
            &export_options,
            &simulation_options,
        );

        if let Some(alternate) = &case.alternate {
            let rebound_context = format!("{context}: rebind");
            let [amplitude] = alternate.arguments.as_slice() else {
                panic!("{rebound_context}: expected one amplitude");
            };
            let rebound = scheduled
                .rebind(&[("amplitude", LoadValue::Float(*amplitude))])
                .unwrap_or_else(|error| panic!("{rebound_context}: {error}"));
            check_program(
                &rebound_context,
                &rebound,
                alternate,
                &export_options,
                &simulation_options,
            );
            assert_eq!(
                scheduled.export_v1(&export_options, None)?,
                case.initial.flat.as_bytes(),
                "{context}: original format /1 after rebind"
            );
            if let (Some(initial), Some(alternate_simulation)) =
                (&case.initial.simulation, &alternate.simulation)
            {
                let sweep_context = format!("{context}: sweep");
                let sweep = simulate_sweep(
                    &compiled,
                    &[2],
                    [arguments, alternate.arguments()],
                    &simulation_options,
                )
                .unwrap_or_else(|error| panic!("{sweep_context}: {error}"));
                assert_eq!(sweep.shape(), &[2], "{sweep_context}: shape");
                assert_eq!(sweep.members().len(), 2, "{sweep_context}: members");
                for (index, (actual, expected)) in sweep
                    .members()
                    .iter()
                    .zip([initial, alternate_simulation])
                    .enumerate()
                {
                    check_simulation(&format!("{sweep_context} row {index}"), actual, expected);
                }
            }
        }
    }
    Ok(())
}
