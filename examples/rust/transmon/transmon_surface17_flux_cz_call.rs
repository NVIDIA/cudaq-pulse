// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile, rebind, and simulate the transmon_surface17 flux CZ calibration.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Definition, DefinitionLines, EventKind, Kernel,
    NumericType, Param, Schedule, Scheduled, Target, compile,
    simulation::{Complex64, CpuProgramOptions, FluxTuningPoint, SampledFluxTuning},
    system::Coupling,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::Value;

const DATA: usize = 3;
const AUX: usize = 10;
const MODES: [i64; 2] = [DATA as i64, AUX as i64];
const COMP: [usize; 4] = [0, 1, 3, 4];
const DIM: usize = 9;
const LEVEL_COUNTS: [i64; AUX + 1] = [3; AUX + 1];
const CZ: [f64; 4] = [1.0, 1.0, 1.0, -1.0];

type State = [Complex64; DIM];
type Density = [Complex64; DIM * DIM];

fn build(
    target: &Target,
    coupling_lines: &[&[usize]],
    plateau: i64,
    ramp: i64,
) -> ExampleResult<CompiledKernel> {
    let definition = Definition {
        name: "cz",
        value_types: &[
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
        ],
        qudit_lines: &[
            DefinitionLines {
                drive: true,
                readout: false,
            },
            DefinitionLines {
                drive: true,
                readout: false,
            },
        ],
        coupling_lines,
        measurements: 0,
        readouts: 0,
    };
    let kernel = Kernel::new("flux_cz", target, |builder| {
        let auxiliary = builder.qudit(AUX as i64)?;
        let data = builder.qudit(DATA as i64)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let transition = Param::<f64>::new(1, "transition");
        let park = Param::<f64>::new(2, "park");
        let phase_aux = Param::<f64>::new(3, "X2__D4.cz.phase_aux");
        let phase_data = Param::<f64>::new(4, "X2__D4.cz.phase_data");
        builder.call(
            &definition,
            &[auxiliary, data],
            &[
                amplitude.expr(),
                transition.expr(),
                park.expr(),
                phase_aux.expr(),
                phase_data.expr(),
                plateau.into(),
                2.into(),
                ramp.into(),
                8.into(),
            ],
        )?;
        Ok(())
    })?;
    Ok(compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..CompileOptions::default()
        },
    )?)
}

type EventRow = (String, i64, i64, i64);

fn rows(program: &Scheduled) -> ExampleResult<Vec<EventRow>> {
    let events = program.events(10_000)?;
    Ok(events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) => Some((kind.clone(), *qudit, start, *duration)),
            _ => None,
        })
        .collect())
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .expect("Python flux CZ fixture contains a number")
}

fn carrier_values(value: &Value) -> [f64; AUX + 1] {
    let mut values = [0.0; AUX + 1];
    values[DATA] = number(&value[0]);
    values[AUX] = number(&value[1]);
    values
}

fn basis(index: usize) -> State {
    let mut state = [Complex64::default(); DIM];
    state[index].real = 1.0;
    state
}

fn multiply(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.real * b.real - a.imaginary * b.imaginary,
        a.real * b.imaginary + a.imaginary * b.real,
    )
}

fn conjugate(z: Complex64) -> Complex64 {
    Complex64::new(z.real, -z.imaginary)
}

fn evolve(
    program: &Scheduled,
    options: CpuProgramOptions<'_>,
    state: &State,
) -> ExampleResult<Density> {
    let initial_density: Density =
        std::array::from_fn(|i| multiply(state[i / DIM], conjugate(state[i % DIM])));
    // The flux samples are held for one cycle. Each RK4 step ends at or
    // within a sample interval, with 256 substeps per cycle for the fast shift.
    let steps = usize::try_from(program.duration_cycles()?)? * 256;
    let result = program.propagate_cpu(&CpuProgramOptions {
        initial_density: &initial_density,
        steps,
        ..options
    })?;
    Ok(result.density().try_into()?)
}

fn population(rho: &Density, i: usize) -> f64 {
    rho[i * (DIM + 1)].real
}

fn cz_numbers(program: &Scheduled, options: CpuProgramOptions<'_>) -> ExampleResult<[f64; 4]> {
    let mut plus = [Complex64::default(); DIM];
    for i in COMP {
        plus[i].real = 0.5;
    }
    let rho = evolve(program, options, &plus)?;
    let phase = |i| {
        let z: Complex64 = rho[i * DIM];
        z.imaginary.atan2(z.real).to_degrees()
    };
    let data_phase = phase(COMP[1]);
    let aux_phase = phase(COMP[2]);
    let conditional = (phase(COMP[3]) - data_phase - aux_phase).rem_euclid(360.0);
    let excited = evolve(program, options, &basis(COMP[3]))?;
    let leakage = 1.0 - COMP.iter().map(|&i| population(&excited, i)).sum::<f64>();
    Ok([conditional, leakage, data_phase, aux_phase])
}

fn swapped(program: &Scheduled, options: CpuProgramOptions<'_>) -> ExampleResult<f64> {
    Ok(population(
        &evolve(program, options, &basis(COMP[1]))?,
        COMP[2],
    ))
}

struct GateMetrics {
    error: f64,
    leakage: f64,
    pauli: [f64; 16],
}

/// Apply one two-qubit Pauli to a basis vector. The first letter is the
/// least-significant (data) qudit, in the Python gate-map convention.
fn pauli_image(label: usize, mut basis: usize) -> (usize, Complex64) {
    let mut factor = Complex64::new(1.0, 0.0);
    for (qubit, letter) in [label / 4, label % 4].into_iter().enumerate() {
        let bit = 1 << qubit;
        let sign = if basis & bit == 0 { 1.0 } else { -1.0 };
        match letter {
            1 => basis ^= bit,
            2 => {
                basis ^= bit;
                factor = multiply(factor, Complex64::new(0.0, sign));
            }
            3 => factor = multiply(factor, Complex64::new(sign, 0.0)),
            _ => {}
        }
    }
    (basis, factor)
}

fn gate_metrics(
    program: &Scheduled,
    options: CpuProgramOptions<'_>,
    drive_hz: &[f64],
    drive_phase: [f64; 2],
) -> ExampleResult<GateMetrics> {
    let duration = program.duration()?.as_nanoseconds();
    let turns =
        [DATA, AUX].map(|q| TAU * (options.qudit_frequency_hz[q] - drive_hz[q]) * duration * 1e-9);
    let turns = [turns[0] - drive_phase[0], turns[1] - drive_phase[1]];
    let frame = (0..4)
        .map(|i| {
            let angle = -((i & 1) as f64 * turns[0] + (i >> 1) as f64 * turns[1]);
            Complex64::new(angle.cos(), angle.sin())
        })
        .collect::<Vec<_>>();

    // The computational map has 16 columns. Four basis inputs give the
    // diagonal columns, and two superpositions per pair give the coherences.
    let computational = |state: &State| -> ExampleResult<[Complex64; 16]> {
        let rho = evolve(program, options, state)?;
        Ok(std::array::from_fn(|i| {
            let row = i / 4;
            let col = i % 4;
            multiply(
                multiply(frame[row], rho[COMP[row] * DIM + COMP[col]]),
                conjugate(frame[col]),
            )
        }))
    };
    let mut columns = [[Complex64::default(); 16]; 16];
    for (i, &index) in COMP.iter().enumerate() {
        columns[i * 5] = computational(&basis(index))?;
    }
    for (i, &first) in COMP.iter().enumerate() {
        for (j, &second) in COMP.iter().enumerate().skip(i + 1) {
            let mut plus = [Complex64::default(); DIM];
            plus[first].real = FRAC_1_SQRT_2;
            plus[second].real = FRAC_1_SQRT_2;
            let real = computational(&plus)?;
            plus[second] = Complex64::new(0.0, FRAC_1_SQRT_2);
            let imag = computational(&plus)?;
            // E(|i><j|) = E(ρ+) + i E(ρi) - (1+i)(E(ρi,i)+E(ρj,j))/2.
            for k in 0..16 {
                let a = columns[i * 5][k];
                let b = columns[j * 5][k];
                let avg =
                    Complex64::new(0.5 * (a.real + b.real), 0.5 * (a.imaginary + b.imaginary));
                let off = Complex64::new(
                    real[k].real - avg.real - (imag[k].imaginary - avg.imaginary),
                    real[k].imaginary - avg.imaginary + (imag[k].real - avg.real),
                );
                columns[i * 4 + j][k] = off;
                columns[j * 4 + i][(k % 4) * 4 + k / 4] = conjugate(off);
            }
        }
    }
    let survival = (0..4)
        .flat_map(|i| (0..4).map(move |j| columns[i * 5][j * 5].real))
        .sum::<f64>()
        / 4.0;
    let process = columns
        .iter()
        .enumerate()
        .map(|(i, column)| CZ[i / 4] * CZ[i % 4] * column[i].real)
        .sum::<f64>()
        / 16.0;
    let error = 1.0 - (4.0 * process + survival) / 5.0;

    let pauli_fidelity: [f64; 16] = std::array::from_fn(|label| {
        let images = [0, 1, 2, 3].map(|i| pauli_image(label, i));
        let mut trace = 0.0;
        for (out_col, &(out_row, output)) in images.iter().enumerate() {
            for (in_col, &(in_row, input)) in images.iter().enumerate() {
                let element = columns[4 * in_row + in_col][4 * out_row + out_col];
                trace += CZ[in_row]
                    * CZ[in_col]
                    * multiply(multiply(conjugate(output), element), input).real;
            }
        }
        trace / 4.0
    });
    let anticommutes = |x, y| x != 0 && y != 0 && x != y;
    let pauli = std::array::from_fn(|a| {
        pauli_fidelity
            .iter()
            .enumerate()
            .map(|(b, fidelity)| {
                let odd = anticommutes(a / 4, b / 4) ^ anticommutes(a % 4, b % 4);
                if odd { -fidelity } else { *fidelity }
            })
            .sum::<f64>()
            / 16.0
    });
    Ok(GateMetrics {
        error,
        leakage: 1.0 - survival,
        pauli,
    })
}

fn check(label: &str, actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{label}: Rust {actual:.12e}, Python {expected:.12e} (tolerance {tolerance:.1e})"
    );
}

fn check_cz(actual: [f64; 4], expected: Vec<f64>) {
    for (i, label) in [
        "conditional phase",
        "leakage",
        "data phase",
        "auxiliary phase",
    ]
    .iter()
    .enumerate()
    {
        let tolerance = if i == 1 { 2e-6 } else { 0.02 };
        check(label, actual[i], expected[i], tolerance);
    }
}

fn main() -> ExampleResult {
    let authored = Target::from_json(include_str!("../targets/flux_cz_authored.json"))?;
    let shipped = Target::from_json(include_str!("../targets/flux_cz_shipped.json"))?;
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/transmon_surface17_flux_cz.json"
    ))?;
    let authored_lines: &[&[usize]] = &[&[1], &[0]];
    let shipped_lines: &[&[usize]] = &[&[0], &[1]];
    let values = ["amplitude", "transition", "park", "phase_aux", "phase_data"]
        .map(|key| number(&fixture["values"][key]));
    let [data_points, aux_points]: [Vec<FluxTuningPoint>; 2] = [0, 1].map(|i| {
        fixture["tuning"][i]
            .as_array()
            .expect("fixture tuning samples")
            .iter()
            .map(|row| FluxTuningPoint {
                amplitude: number(&row[0]),
                frequency_hz: number(&row[1]),
                anharmonicity_hz: number(&row[2]),
            })
            .collect()
    });
    let tunings = [
        SampledFluxTuning {
            carrier: DATA as i64,
            points: &data_points,
        },
        SampledFluxTuning {
            carrier: AUX as i64,
            points: &aux_points,
        },
    ];
    let couplings = [Coupling {
        qudits: MODES,
        strength_hz: Some(number(&fixture["strength_hz"])),
        calibrations: Vec::new(),
    }];
    let frequencies = carrier_values(&fixture["frequency_hz"]);
    let alphas = carrier_values(&fixture["anharmonicity_hz"]);
    let t1 = carrier_values(&fixture["t1_ns"]);
    let t2 = carrier_values(&fixture["t2_ns"]);
    let thermal = carrier_values(&fixture["thermal_populations"]);
    let options = CpuProgramOptions {
        modes: &MODES,
        level_counts: &LEVEL_COUNTS,
        qudit_frequency_hz: &frequencies,
        anharmonicity_hz: &alphas,
        t1_ns: &t1,
        t2_ns: &t2,
        thermal_populations: &thermal,
        couplings: &couplings,
        flux_tunings: &tunings,
        ..Default::default()
    };
    let compiled = build(&authored, authored_lines, 51, 32)?;
    let program = compiled.lower(&values.map(Argument::Float))?;
    let short = program.duration()?.as_nanoseconds();
    let schedule = rows(&program)?;

    for plateau in [51, 53] {
        let lhs =
            build(&authored, authored_lines, plateau, 32)?.lower(&values.map(Argument::Float))?;
        let rhs =
            build(&shipped, shipped_lines, plateau, 32)?.lower(&values.map(Argument::Float))?;
        assert_eq!(rows(&lhs)?, rows(&rhs)?);
        let original = evolve(&lhs, options, &basis(COMP[3]))?;
        let reference = evolve(&rhs, options, &basis(COMP[3]))?;
        for (a, b) in original.iter().zip(reference.iter()) {
            check("authored and shipped real density", a.real, b.real, 1e-12);
            check(
                "authored and shipped imaginary density",
                a.imaginary,
                b.imaginary,
                1e-12,
            );
        }
        println!("plateau {plateau}: same schedule and density");
    }

    let [phase, leakage, data_phase, aux_phase] = cz_numbers(&program, options)?;
    let swap = swapped(&program, options)?;
    let oracle = |value: &Value| {
        value
            .as_array()
            .expect("fixture metric row")
            .iter()
            .map(number)
            .collect()
    };
    check_cz(
        [phase, leakage, data_phase, aux_phase],
        oracle(&fixture["cz"]),
    );
    check("swap", swap, number(&fixture["swap"]), 2e-7);
    assert!((phase - 180.0).abs() < 1.0 && leakage < 1e-3 && swap < 1e-4);
    println!(
        "conditional phase {phase:.1} degrees, leakage {leakage:.1e}, |01> to |10> {swap:.1e}"
    );
    println!(
        "phase gathered alone: data {data_phase:.1} degrees, auxiliary {aux_phase:.1} degrees"
    );

    let corrections = [-data_phase.to_radians(), -aux_phase.to_radians()];
    let mut adjusted = values;
    adjusted[3] = corrections[1];
    adjusted[4] = corrections[0];
    let corrected = compiled.lower(&adjusted.map(Argument::Float))?;
    let drive_hz = authored.qudit_frequencies_hz();
    let metrics = gate_metrics(&corrected, options, drive_hz, corrections)?;
    check("CZ error", metrics.error, number(&fixture["error"]), 2e-5);
    check(
        "mean leakage",
        metrics.leakage,
        number(&fixture["leakage"]),
        2e-6,
    );
    assert!(metrics.error < 7e-3);
    println!(
        "CZ error {:.1e}, fidelity {:.4}, leakage {:.1e}",
        metrics.error,
        1.0 - metrics.error,
        metrics.leakage
    );
    let labels = ["I", "X", "Y", "Z"];
    let mut errors = (1..16)
        .map(|p| {
            let label = format!("{}{}", labels[p / 4], labels[p % 4]);
            let share = metrics.pauli[p];
            check(&label, share, number(&fixture["pauli"][&label]), 1e-5);
            (label, share)
        })
        .collect::<Vec<_>>();
    errors.sort_by(|(a, x), (b, y)| {
        (y * 1e9)
            .round()
            .total_cmp(&(x * 1e9).round())
            .then(a.cmp(b))
    });
    let largest = errors
        .iter()
        .take(4)
        .map(|(label, p)| format!("{label} {p:.1e}"))
        .collect::<Vec<_>>();
    println!("largest Pauli errors: {}", largest.join(", "));

    let coherent = gate_metrics(
        &corrected,
        CpuProgramOptions {
            t1_ns: &[],
            t2_ns: &[],
            ..options
        },
        drive_hz,
        corrections,
    )?;
    check(
        "coherent CZ error",
        coherent.error,
        number(&fixture["coherent_error"]),
        2e-5,
    );
    assert!(coherent.error < 1e-3);
    println!(
        "without decay: CZ error {:.1e}, fidelity {:.5}",
        coherent.error,
        1.0 - coherent.error
    );

    for (axis, param) in [("transition_sweep", 1), ("park_sweep", 2)] {
        for row in fixture[axis].as_array().expect("fixture sweep") {
            let mut swept = values;
            swept[param] = number(&row[0]);
            let rebound = compiled.lower(&swept.map(Argument::Float))?;
            assert_eq!(rows(&rebound)?, schedule);
            let metrics = cz_numbers(&rebound, options)?;
            check_cz(metrics, oracle(row).into_iter().skip(1).collect());
            println!(
                "{axis}: amplitude {:+.6}, phase {:6.1} degrees, leakage {:.1e}",
                swept[param], metrics[0], metrics[1]
            );
        }
    }

    let longer = build(&authored, authored_lines, 53, 32)?.lower(&values.map(Argument::Float))?;
    let long = longer.duration()?.as_nanoseconds();
    assert_eq!((short, long), (92.5, 94.5));
    println!("gate length: {short} ns, then {long} ns");

    let sudden = build(&authored, authored_lines, 82, 1)?.lower(&values.map(Argument::Float))?;
    let sudden_swap = swapped(&sudden, options)?;
    check(
        "sudden ramp swap",
        sudden_swap,
        number(&fixture["sudden_swap"]),
        2e-6,
    );
    assert!(sudden_swap > 1e-3);
    println!("ramps of one cycle: |01> to |10> {sudden_swap:.1e}");
    Ok(())
}
