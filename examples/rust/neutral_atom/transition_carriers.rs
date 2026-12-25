// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a three-level atom on independent 0–1 and 1–2 carriers.

use cudaq_pulse_examples::{ExampleResult, atom_examples};

fn main() -> ExampleResult {
    let (target, fixture) = atom_examples::transitions::load()?;
    atom_examples::transitions::print_populations(&target, &fixture)
}
