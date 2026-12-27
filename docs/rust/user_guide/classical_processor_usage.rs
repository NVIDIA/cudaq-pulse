// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_examples::ExampleResult;

// Run the calibration example's report on its checked trace without running
// the search, sampled simulation or Python comparison tables in the example.
#[allow(dead_code)]
#[path = "../../../examples/rust/21_calibration_protocol.rs"]
mod calibration_protocol;

fn main() -> ExampleResult {
    docs_snippets::region("measured_t1_usage");
    calibration_protocol::measured_usage_example()
}
