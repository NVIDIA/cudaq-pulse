// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_bench::{Case, Prepared};
use divan::{Bencher, counter::ItemsCount};

fn main() {
    divan::main();
}

#[divan::bench(args = [Case::BindCached, Case::BindNewValue, Case::SpecializeWait], sample_size = 1)]
fn lower(bencher: Bencher, case: Case) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| Prepared::new(case))
        .bench_local_refs(|prepared| prepared.run());
}
