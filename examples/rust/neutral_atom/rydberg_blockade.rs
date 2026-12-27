// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive two atoms from level 1 and shift only the doubly excited pair state.

use cudaq_pulse_examples::{ExampleResult, atom_examples};

fn main() -> ExampleResult {
    atom_examples::rydberg::print_populations()
}
