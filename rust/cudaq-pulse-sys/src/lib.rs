// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw bindings to the CUDA-Q Pulse C library.

#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
mod bindings;

pub mod error_codes;
pub mod packed_schema;

#[cfg(not(feature = "count-ffi"))]
pub use bindings::*;

/// Call counts for Rust benchmarks of the native boundary.
#[cfg(feature = "count-ffi")]
pub mod ffi_metrics {
    use std::cell::Cell;

    thread_local! {
        static CALLS: Cell<u64> = const { Cell::new(0) };
        static PACKED_INPUT: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
        static C_STRING_BYTES: Cell<usize> = const { Cell::new(0) };
    }

    /// Count C API calls made on the current thread.
    pub fn calls() -> u64 {
        CALLS.with(Cell::get)
    }

    pub(crate) fn record_call() {
        CALLS.with(|calls| calls.set(calls.get() + 1));
    }

    /// Calls to the packed C API and the last input's address and word count.
    pub fn packed_input() -> (usize, usize, usize) {
        PACKED_INPUT.with(Cell::get)
    }

    pub(crate) fn record_packed_input(words: *const i64, word_count: usize) {
        PACKED_INPUT.with(|input| input.set((input.get().0 + 1, words.addr(), word_count)));
    }

    /// Source bytes copied into newly owned C strings on this thread.
    pub fn c_string_bytes() -> usize {
        C_STRING_BYTES.with(Cell::get)
    }

    /// Count the source bytes in one successful C string conversion.
    pub fn record_c_string_bytes(bytes: usize) {
        C_STRING_BYTES.with(|total| total.set(total.get() + bytes));
    }
}

#[cfg(feature = "count-ffi")]
macro_rules! count_packed_input {
    (cqp_module_build_packed, $context:ident, $words:ident, $word_count:ident, $inputs:ident, $out:ident) => {
        super::ffi_metrics::record_packed_input($words, $word_count);
    };
    ($name:ident $(, $arg:ident)*) => {};
}

#[cfg(feature = "count-ffi")]
macro_rules! counted_functions {
    ($(pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;)*) => {
        $(
            pub unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? {
                super::ffi_metrics::record_call();
                count_packed_input!($name $(, $arg)*);
                // SAFETY: Forward the caller's C API arguments without changes.
                unsafe { super::bindings::$name($($arg),*) }
            }
        )*
    };
}

#[cfg(feature = "count-ffi")]
#[allow(clippy::missing_safety_doc)]
mod counted;

#[cfg(feature = "count-ffi")]
pub use counted::*;
