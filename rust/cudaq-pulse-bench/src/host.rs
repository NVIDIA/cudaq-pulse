// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{ClassicalFunction, ClassicalType, classical::HostFunction};
use std::hint::black_box;

type Inputs = ([bool; 1], f64, f64, f64, f64, f64);

/// Submit a six-argument host function and take its completed result.
pub struct PreparedHostSubmit {
    function: HostFunction<fn(Inputs) -> f64>,
}

impl PreparedHostSubmit {
    pub const REPETITIONS: usize = 500;

    pub fn prepare() -> Self {
        let mut declaration = ClassicalFunction::new("perf_gate_submit", 50.0);
        declaration.args = std::iter::once(ClassicalType::Bits(1))
            .chain([ClassicalType::F64; 5])
            .collect();
        declaration.results = vec![ClassicalType::F64];
        let prepared = Self {
            function: HostFunction::new(declaration, sum as fn(Inputs) -> f64),
        };
        for _ in 0..super::WARMUP {
            black_box(prepared.submit());
        }
        prepared
    }

    fn submit(&self) -> f64 {
        let arguments = black_box(([true], 0.1, 0.2, 0.3, 0.4, 0.5));
        *self.function.submit(arguments).result()
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.submit());
        }
    }
}

fn sum(([bit], a, b, c, d, e): Inputs) -> f64 {
    a + b + c + d + e + f64::from(u8::from(bit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn host_submit_matches_the_python_gate_arguments_and_result() {
        let expected: Value =
            serde_json::from_str(include_str!("../fixtures/submit.json")).unwrap();
        let prepared = PreparedHostSubmit::prepare();
        assert_eq!(expected["repetitions"], PreparedHostSubmit::REPETITIONS);
        assert_eq!(
            expected["sizes"],
            json!({
                "call_args": prepared.function.declaration().args.len(),
                "call_results": prepared.function.declaration().results.len(),
                "result_milli": (1000.0 * prepared.submit()).round() as i64,
            }),
        );
    }
}
