// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Scheduled, SimOptions, SimulationResult, Target, compile, simulate,
    simulation::CpuProgramOptions,
};
use std::hint::black_box;

/// Measure simulation setup and evolution of the Python gate's eight-cycle drive.
pub struct PreparedSimulation {
    program: Scheduled,
    options: SimOptions<'static>,
}

impl PreparedSimulation {
    pub const REPETITIONS: usize = 3;

    pub fn prepare() -> Self {
        let target = Target::from_json(super::TARGET).expect("load the Python gate's target");
        let kernel = Kernel::new("pi_pulse", &target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut drive = builder.drive_line(&qudit)?;
            let square = builder.square(8, 0.1)?;
            builder.drive(&mut drive, square)
        })
        .expect("build the simulation benchmark");
        let program = compile(&kernel, &CompileOptions::default())
            .expect("compile the simulation benchmark")
            .lower_placed(&[], &[0])
            .expect("place the simulation benchmark");
        let options = SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                t1_ns: &[50_000.0],
                t2_ns: &[30_000.0],
                ..CpuProgramOptions::default()
            },
            dt_ns: Some(0.5),
            seed: Some(0),
            ..SimOptions::default()
        };
        let prepared = Self { program, options };
        for _ in 0..super::WARMUP {
            black_box(prepared.evolve());
        }
        prepared
    }

    fn evolve(&self) -> SimulationResult {
        simulate(&self.program, &self.options).expect("simulate the benchmark program")
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.evolve());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn simulation_matches_the_python_times_and_density() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/simulation.json")).unwrap();
        let result = PreparedSimulation::prepare().evolve();
        assert_eq!(reference["repetitions"], PreparedSimulation::REPETITIONS);
        let times: [f64; 2] = serde_json::from_value(reference["times_ns"].clone()).unwrap();
        assert_eq!(result.times_ns, times);
        let expected: [[f64; 2]; 4] =
            serde_json::from_value(reference["density_matrix"].clone()).unwrap();
        assert_eq!(result.density.density().len(), expected.len());
        for (actual, [real, imaginary]) in result.density.density().iter().zip(expected) {
            let delta = (actual.real - real).hypot(actual.imaginary - imaginary);
            assert!(
                delta <= 1e-10,
                "{actual:?} differs from ({real}, {imaginary})"
            );
        }
    }
}
