// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_examples::{ExampleResult, custom_pass};

fn main() -> ExampleResult {
    docs_snippets::region("total_drive_time");
    custom_pass::run()
}
