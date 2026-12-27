// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Downstream compile failures for the former builder entry points.
//!
//! ```compile_fail,E0432
//! use cudaq_pulse::KernelBuilder;
//! ```
//!
//! ```compile_fail,E0603
//! use cudaq_pulse::builder::KernelBuilder;
//! ```
//!
//! ```compile_fail,E0624
//! use cudaq_pulse::{Kernel, Target};
//! fn record(target: &Target) {
//!     let _ = Kernel::new("legacy", target, |_| Ok(()));
//! }
//! ```
//!
//! ```compile_fail,E0624
//! use cudaq_pulse::{Target, __rt::Recorder};
//! fn record(target: &Target) {
//!     let _ = Recorder::for_target(target);
//! }
//! ```
//!
//! ```compile_fail,E0432
//! use cudaq_pulse::classical::qec::get_corrections;
//! ```
//!
//! ```compile_fail,E0061
//! use cudaq_pulse::{BuildResult, kernel};
//!
//! struct KernelBuilder;
//!
//! #[kernel]
//! fn former_builder_form(_builder: &mut KernelBuilder) -> BuildResult<()> {
//!     Ok(())
//! }
//!
//! fn call_without_target(builder: &mut KernelBuilder) {
//!     let _ = former_builder_form(builder);
//! }
//! ```
