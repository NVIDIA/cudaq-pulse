// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evolve independent decay and correlated dephasing of a three-level atom.

use cudaq_pulse_examples::{ExampleResult, atom_examples};

fn main() -> ExampleResult {
    let idle = atom_examples::decay::idle()?;
    atom_examples::decay::print_decay(&idle)?;
    atom_examples::decay::print_dephasing(&idle)
}
