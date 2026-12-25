// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{LoadOptions, Scheduled, Target, load};
use std::hint::black_box;

const BYTECODE: &[u8] = include_bytes!("../fixtures/load_bytecode.mlirbc");

/// Measure loading and placement of the Python gate's bytecode program.
pub struct PreparedBytecodeLoad {
    target: Target,
    options: LoadOptions<'static>,
}

impl PreparedBytecodeLoad {
    pub const REPETITIONS: usize = 3;

    pub fn prepare() -> Self {
        let target = Target::from_json(super::TARGET).expect("load the Python gate's target");
        let options = LoadOptions::new("main", target.clock_ghz(), 2);
        let prepared = Self { target, options };
        for _ in 0..super::WARMUP {
            black_box(prepared.load());
        }
        prepared
    }

    fn load(&self) -> Scheduled {
        load(BYTECODE, &self.target, &[0, 1], &self.options).expect("load the benchmark bytecode")
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.load());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::export::ExportOptions;
    use serde_json::Value;

    #[test]
    fn bytecode_load_matches_the_python_input_and_controller_bytes() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/loading.json")).unwrap();
        let prepared = PreparedBytecodeLoad::prepare();
        let program = prepared.load();
        assert_eq!(reference["repetitions"], PreparedBytecodeLoad::REPETITIONS);
        assert_eq!(reference["input_bytes"], BYTECODE.len());
        assert_eq!(reference["op_count"], program.metrics().op_count);
        let export = ExportOptions::new("perf-gate", &prepared.target);
        let actual = program.export_v2(&export).unwrap();
        let expected = reference["export"].as_str().unwrap().as_bytes();
        let differing_byte = actual.iter().zip(expected).position(|(a, b)| a != b);
        assert!(
            actual.len() == expected.len() && differing_byte.is_none(),
            "controller export differs at {differing_byte:?}, Rust {} bytes, Python {} bytes",
            actual.len(),
            expected.len()
        );
    }
}
