// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use cudaq_pulse::Kernel;
use cudaq_pulse_bench::{CompilationCase, PreparedCompilation};
use cudaq_pulse_sys::ffi_metrics;
use serde_json::json;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
const REPETITIONS: usize = 5;

struct CountingAllocator;

// SAFETY: Each operation forwards the unchanged allocation request to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The allocator caller supplies a valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The allocator caller supplies a valid layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: The pointer and layout came from System, with a valid new size.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The pointer and layout came from System.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy)]
struct Sample {
    calls: u64,
    allocations: usize,
    packed_bytes: usize,
    borrowed_packed_input: bool,
    c_string_bytes: usize,
}

fn sample(prepared: &PreparedCompilation, recorded: Option<&Kernel<'_>>) -> Sample {
    let start_calls = ffi_metrics::calls();
    let start_allocations = ALLOCATIONS.load(Relaxed);
    let start_c_strings = ffi_metrics::c_string_bytes();
    let (packed_calls, _, _) = ffi_metrics::packed_input();
    let kernel = recorded.is_none().then(|| prepared.record_counted_input());
    let input = recorded.or(kernel.as_ref()).expect("have a recorded input");
    prepared.run_counted_compile(input);
    let words = input.packed_words();
    Sample {
        calls: ffi_metrics::calls() - start_calls,
        allocations: ALLOCATIONS.load(Relaxed) - start_allocations,
        packed_bytes: std::mem::size_of_val(words),
        borrowed_packed_input: ffi_metrics::packed_input()
            == (packed_calls + 1, words.as_ptr().addr(), words.len()),
        c_string_bytes: ffi_metrics::c_string_bytes() - start_c_strings,
    }
}

type Samples = [Sample; REPETITIONS];

fn measure(case: CompilationCase) -> (Samples, Samples) {
    let prepared = PreparedCompilation::new(case);
    let recorded = prepared.record_counted_input();
    let whole = std::array::from_fn(|_| sample(&prepared, None));
    let compile = std::array::from_fn(|_| sample(&prepared, Some(&recorded)));
    (whole, compile)
}

fn report(samples: Samples) -> serde_json::Value {
    json!({
        "crossings": samples.map(|sample| sample.calls),
        "allocations": samples.map(|sample| sample.allocations),
        "packed_bytes": samples.map(|sample| sample.packed_bytes),
        "borrowed_packed_input": samples.map(|sample| sample.borrowed_packed_input),
        "c_string_bytes": samples.map(|sample| sample.c_string_bytes),
    })
}

fn print_samples(case: &str, mode: &str, samples: Samples) {
    let calls = samples.map(|sample| sample.calls);
    let allocations = samples.map(|sample| sample.allocations);
    let c_strings = samples.map(|sample| sample.c_string_bytes);
    let packed_bytes = samples[0].packed_bytes;
    let borrowed = samples.iter().all(|sample| sample.borrowed_packed_input);
    println!(
        "| `{case}` | {mode} | {calls:?} | {allocations:?} | {packed_bytes} | {borrowed} | {c_strings:?} |"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = env::args_os().nth(1).ok_or("specify a JSON output path")?;
    let (syndrome, syndrome_compiled) = measure(CompilationCase::Syndrome);
    let (surface, surface_compiled) = measure(CompilationCase::SurfaceD5);
    let crossings_within_budget = syndrome
        .iter()
        .chain(&surface)
        .all(|sample| (1..=10).contains(&sample.calls) && sample.calls == syndrome[0].calls);
    let constant_allocations = syndrome
        .iter()
        .chain(&surface)
        .all(|sample| sample.allocations == syndrome[0].allocations);
    let constant_compile_allocations = syndrome_compiled
        .iter()
        .chain(&surface_compiled)
        .all(|sample| sample.allocations == syndrome_compiled[0].allocations);
    let result = json!({
        "compile_syndrome": report(syndrome),
        "compile_surface_d5": report(surface),
        "crossings_within_budget": crossings_within_budget,
        "constant_allocations": constant_allocations,
        "recorded_inputs": {
            "compile_syndrome": report(syndrome_compiled),
            "compile_surface_d5": report(surface_compiled),
            "constant_allocations": constant_compile_allocations,
        },
    });
    fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    println!("### Rust C API crossings, allocation requests and input bytes\n");
    println!(
        "| Warm compile | Sample scope | Crossings | Allocation requests | Packed bytes | Packed span borrowed | Copied C string bytes |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    print_samples("compile_syndrome", "record and compile", syndrome);
    print_samples("compile_surface_d5", "record and compile", surface);
    print_samples(
        "compile_syndrome",
        "compile recorded input",
        syndrome_compiled,
    );
    print_samples(
        "compile_surface_d5",
        "compile recorded input",
        surface_compiled,
    );
    println!("\n| Check | Pass |\n| --- | --- |");
    println!("| Equal crossing counts at or below 10 per compile | {crossings_within_budget} |");
    println!("| Equal Rust allocation counts across both workloads | {constant_allocations} |");
    println!(
        "| Equal allocations when compiling recorded inputs | {constant_compile_allocations} |"
    );
    Ok(())
}
