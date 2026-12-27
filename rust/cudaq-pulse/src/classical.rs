// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host libraries for classical pulse workflows.

pub mod calibration;
pub mod calibration_loop;
pub mod emulation;
pub mod qec;

mod host;

pub use host::{HostAnswer, HostFunction};

use crate::{BuildError, BuildResult, ClassicalFunction, ClassicalType};

/// Declare a controller source that returns a uniform index from `0..count`.
///
/// The source takes no arguments and defaults to link zero and zero latency.
/// Change its name or timing through the returned declaration before using it
/// with the bare kernel operations `submit_classical` and `wait_classical`.
/// The upper bound keeps every possible reply exact at the native call boundary.
pub fn random_index(count: i64) -> BuildResult<ClassicalFunction> {
    if !(2..=(1_i64 << 53)).contains(&count) {
        return Err(BuildError::InvalidInput(
            "random_index needs at least 2 values and at most 2^53",
        ));
    }
    let mut function = ClassicalFunction::new("random_index", 0.0);
    function.results.push(ClassicalType::I64);
    function.random_count = Some(count);
    Ok(function)
}
