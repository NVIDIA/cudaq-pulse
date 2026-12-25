// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Characterize transmon survival with inverted sequences of Clifford gates.

use std::f64::consts::FRAC_PI_2;

use cudaq_pulse::{
    CompileOptions, Kernel, NS, SimOptions, Target, compile, simulate,
    simulation::CpuProgramOptions,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

// A Clifford maps each Pauli axis to one signed Pauli axis.
type Axes = [i8; 3];
const IDENTITY: Axes = [1, 2, 3];

#[derive(Clone, Copy)]
enum QuarterTurn {
    X,
    Y,
}

impl QuarterTurn {
    fn rotate(self, axes: Axes) -> Axes {
        let image = match self {
            Self::X => [1, 3, -2],
            Self::Y => [-3, 2, 1],
        };
        axes.map(|axis| axis.signum() * image[usize::from(axis.unsigned_abs() - 1)])
    }
}

fn inverse(axes: Axes) -> Axes {
    let mut result = [0; 3];
    for (index, axis) in axes.into_iter().enumerate() {
        result[usize::from(axis.unsigned_abs() - 1)] = axis.signum() * (index as i8 + 1);
    }
    result
}

fn cliffords() -> Vec<(Axes, Vec<QuarterTurn>)> {
    let mut words = vec![(IDENTITY, Vec::new())];
    let mut next = 0;
    while next < words.len() {
        let (axes, word) = words[next].clone();
        for gate in [QuarterTurn::X, QuarterTurn::Y] {
            let image = gate.rotate(axes);
            if !words.iter().any(|(rotation, _)| *rotation == image) {
                let mut extension = word.clone();
                extension.push(gate);
                words.push((image, extension));
            }
        }
        next += 1;
    }
    assert_eq!(words.len(), 24);
    words
}

fn sequence(words: &[(Axes, Vec<QuarterTurn>)], choices: &[usize]) -> Vec<QuarterTurn> {
    let mut gates: Vec<_> = choices
        .iter()
        .flat_map(|&i| words[i].1.iter().copied())
        .collect();
    let axes = gates.iter().fold(IDENTITY, |axes, gate| gate.rotate(axes));
    let undo = inverse(axes);
    gates.extend_from_slice(
        &words
            .iter()
            .find(|(axes, _)| *axes == undo)
            .expect("Clifford inverse")
            .1,
    );
    assert_eq!(
        gates.iter().fold(IDENTITY, |axes, gate| gate.rotate(axes)),
        IDENTITY
    );
    gates
}

fn survival(target: &Target, gates: &[QuarterTurn]) -> ExampleResult<f64> {
    let kernel = Kernel::new("clifford_sequence", target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let x90 = builder.drag(
            NS.checked_scale(20.0)?,
            0.13,
            NS.checked_scale(5.0)?,
            NS.checked_scale(0.25)?,
        )?;
        for gate in gates {
            match gate {
                QuarterTurn::X => builder.drive(&mut drive, x90)?,
                QuarterTurn::Y => {
                    builder.shift_phase(drive.tone(), FRAC_PI_2)?;
                    builder.drive(&mut drive, x90)?;
                    builder.shift_phase(drive.tone(), -FRAC_PI_2)?;
                }
            }
        }
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let envelope = builder.square(NS.checked_scale(500.0)?, 0.05)?;
        builder.readout(&mut readout, envelope)?;
        Ok(())
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(
        scheduled.duration_cycles()?,
        gates.len() as i64 * 40 + 1_000
    );
    let result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                anharmonicity_hz: &[-184.0e6],
                t1_ns: &[29_100.0],
                t2_ns: &[35_000.0],
                thermal_populations: &[0.021],
                ..Default::default()
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )?;
    Ok(result.level_population(0, 0).expect("simulated qudit 0"))
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let words = cliffords();
    // The Python example supplies the sampled Clifford indices, pulse counts
    // and survival values so both frontends exercise identical sequences.
    for line in include_str!("targets/randomized_benchmarking.tsv")
        .lines()
        .skip(1)
    {
        let fields: Vec<_> = line.split('\t').collect();
        let [depth, seed, choices, pulses, reference] = fields[..] else {
            panic!("invalid benchmarking fixture row");
        };
        let choices: Vec<usize> = choices
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        assert_eq!(choices.len(), depth.parse::<usize>()?);
        let gates = sequence(&words, &choices);
        assert_eq!(gates.len(), pulses.parse::<usize>()?);
        let actual = survival(&target, &gates)?;
        let expected = reference.parse::<f64>()?;
        assert!((actual - expected).abs() < 0.002, "{actual} != {expected}");
        println!("  depth={depth:>2}, seed={seed:>2}, pulses={pulses:>2}: P(0) = {actual:.3}");
    }
    Ok(())
}
