// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact wall-clock times and program-clock rounding.
//!
//! ```compile_fail,E0369
//! # // parity: time_product
//! use cudaq_pulse::{NS, US};
//! let time_squared = NS * US;
//! ```
//!
//! ```compile_fail,E0369
//! # // parity: time_plus_cycles
//! use cudaq_pulse::NS;
//! let time_plus_cycles = NS + 2_i64;
//! ```

pub(crate) use cudaq_pulse_electronics::timing::limit_denominator;
pub(crate) use cudaq_pulse_electronics::units::{
    gaussian_area_ns, round_on_grid, time_from_exact_nanoseconds, time_from_program_cycles,
};

#[doc(inline)]
pub use cudaq_pulse_electronics::units::{MS, NS, RoundDirection, S, Time, US, UnitError};
