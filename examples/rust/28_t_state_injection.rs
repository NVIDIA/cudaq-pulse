// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Simulate heralded T-state preparation and injection into a repetition code.

use cudaq_pulse_sys as _;

mod docs_snippets {
    pub fn region(_: &str) {}
}

include!("../../docs/rust/tutorials/t_state_injection.rs");
