// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use cudaq_pulse_bench::{Case, Prepared};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use iai_callgrind::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = Prepared::new)]
#[bench::bind_cached(args = (Case::BindCached,))]
#[bench::bind_new_value(args = (Case::BindNewValue,))]
#[bench::specialize_wait(args = (Case::SpecializeWait,))]
fn lower(prepared: Prepared) -> Prepared {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = lowering; benchmarks = lower);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
main!(
    config = LibraryBenchmarkConfig::default().pass_through_env("LD_LIBRARY_PATH");
    library_benchmark_groups = lowering
);

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Instruction counting uses the Linux x86-64 performance runner.");
}
