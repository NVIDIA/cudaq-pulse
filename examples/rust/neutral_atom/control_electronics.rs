// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule tweezers, two steered spots, a global laser, and a shared camera.

use cudaq_pulse_examples::{ExampleResult, atom_examples::control_electronics};

fn main() -> ExampleResult {
    let (target, fixture) = control_electronics::load()?;
    let output = [
        control_electronics::wiring(&fixture)?,
        control_electronics::scheduled_program(&target, &fixture)?,
        control_electronics::reject_steep_pulse(&target)?,
        control_electronics::exported_program(&target)?,
    ]
    .concat();
    let (_, expected) = include_str!("../../../tests/parity/neutral_atom_control_electronics.txt")
        .split_once("\n\n")
        .ok_or("missing Python oracle header")?;
    assert_eq!(output, expected);
    print!("{output}");
    Ok(())
}
