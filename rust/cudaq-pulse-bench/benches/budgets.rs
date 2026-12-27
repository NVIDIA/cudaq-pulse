// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use cudaq_pulse::{Gate, Target};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use cudaq_pulse_bench::{CompilationCase, PreparedCompilation};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use iai_callgrind::{
    Callgrind, EntryPoint, LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::hint::black_box;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn native_budget_config(entry_point: &str) -> LibraryBenchmarkConfig {
    let mut config = LibraryBenchmarkConfig::default();
    config.tool(Callgrind::default().entry_point(EntryPoint::Custom(entry_point.to_owned())));
    config
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(
    setup = PreparedCompilation::prepare_recording,
    config = native_budget_config(stringify!(cudaq_pulse_bench_record_budget))
)]
#[bench::build_bell(args = (CompilationCase::Bell,))]
#[bench::build_syndrome(args = (CompilationCase::Syndrome,))]
#[bench::build_surface_d5(args = (CompilationCase::SurfaceD5,))]
fn record(prepared: PreparedCompilation) -> PreparedCompilation {
    cudaq_pulse_bench_record_budget(prepared)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
// Callgrind starts counting at this fixed symbol in the optimized benchmark.
#[unsafe(no_mangle)]
#[inline(never)]
fn cudaq_pulse_bench_record_budget(prepared: PreparedCompilation) -> PreparedCompilation {
    prepared.record_batch();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct PreparedCalibration {
    target: Target,
    carriers: Vec<i64>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl PreparedCalibration {
    fn new() -> Self {
        let target = Target::from_json(include_str!(
            "../../../tests/parity/targets/transmon_surface17.json"
        ))
        .expect("load the calibrated transmon target");
        assert!(
            target
                .carrier_ids()
                .iter()
                .all(|&carrier| { target.gate_calibration(carrier, Gate::X, [0, 1]).is_some() })
        );
        let carriers = target
            .carrier_ids()
            .iter()
            .copied()
            .cycle()
            .take(1024)
            .collect();
        let prepared = Self { target, carriers };
        prepared.query();
        prepared
    }

    fn query(&self) {
        for &carrier in &self.carriers {
            black_box(
                self.target
                    .gate_calibration(black_box(carrier), Gate::X, [0, 1]),
            );
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(
    setup = PreparedCalibration::new,
    config = native_budget_config(stringify!(cudaq_pulse_bench_calibrate_budget))
)]
#[bench::calibration_query(args = ())]
fn calibrate(prepared: PreparedCalibration) -> PreparedCalibration {
    cudaq_pulse_bench_calibrate_budget(prepared)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[unsafe(no_mangle)]
#[inline(never)]
fn cudaq_pulse_bench_calibrate_budget(prepared: PreparedCalibration) -> PreparedCalibration {
    prepared.query();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = budgets; benchmarks = record, calibrate);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
main!(
    config = LibraryBenchmarkConfig::default().pass_through_env("LD_LIBRARY_PATH");
    library_benchmark_groups = budgets
);

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {}
