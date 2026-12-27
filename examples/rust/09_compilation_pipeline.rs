// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fold phase changes, merge waits and fuse square pulses before scheduling.

use std::{f64::consts::FRAC_PI_4, time::Instant};

use cudaq_pulse::{BuildInputs, EventKind, IrLevel, Module, NS, ScheduleOptions, kernel};
use cudaq_pulse_examples::{ExampleResult, drives, transmon_target};

#[kernel]
fn pipeline_demo() {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;

    shift_phase(line_0.tone(), FRAC_PI_4)?;
    let probe = gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
    drive(&mut line_0, probe)?;

    let idle = NS.checked_scale(50.0)?;
    wait(&mut line_0, idle.clone())?;
    wait(&mut line_0, idle)?;

    let pulse = square(NS.checked_scale(25.0)?, 0.2)?;
    drive(&mut line_0, pulse)?;
    drive(&mut line_0, pulse)?;
    drive(&mut line_1, probe)?;
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let start = Instant::now();
    let kernel = pipeline_demo(&target)?;
    let recording_ms = start.elapsed().as_secs_f64() * 1_000.0;

    let build_start = Instant::now();
    let mut inputs = BuildInputs::for_target(&target, 2);
    inputs.name = Some("pipeline_demo");
    let module = Module::from_packed(kernel.packed_words(), &inputs)?;
    let build_ms = build_start.elapsed().as_secs_f64() * 1_000.0;

    let passes_start = Instant::now();
    module.run_passes(&[
        "pulse-verify",
        "pulse-fold-constants",
        "pulse-remove-unused",
        "pulse-fold-phases",
        "pulse-fuse-pulses",
        "pulse-merge-waits",
    ])?;
    let passes_ms = passes_start.elapsed().as_secs_f64() * 1_000.0;

    let schedule_start = Instant::now();
    module.schedule(&ScheduleOptions {
        policy: "alap",
        ..ScheduleOptions::for_target(&target)
    })?;
    let schedule_ms = schedule_start.elapsed().as_secs_f64() * 1_000.0;
    let total_ms = start.elapsed().as_secs_f64() * 1_000.0;

    assert_eq!(drives(&module)?, [(0, 0, 40), (0, 240, 100), (1, 300, 40)]);
    let events = module.events(10_000)?;
    assert!(events.root_events().iter().any(|event| {
        matches!(
            &event.kind,
            EventKind::Timed { kind, duration_cycles: Some(200), .. } if kind == "wait"
        ) && event.start_cycles == Some(40)
    }));

    let mlir = module.print(IrLevel::Pulse)?;
    assert!(mlir.contains("frame_phase_offset = 0.78539816339744828"));
    assert_eq!(mlir.matches("pulse.wait ").count(), 1);
    println!("=== Compiled MLIR (first 30 lines) ===");
    for line in mlir.lines().take(30) {
        println!("  {line}");
    }

    println!("\n=== Compile metrics ===");
    println!("  Record    : {recording_ms:.3} ms");
    println!("  Passes    : {passes_ms:.3} ms");
    println!("  Schedule  : {schedule_ms:.3} ms");
    println!("  MLIR build: {build_ms:.3} ms");
    println!("  Total     : {total_ms:.3} ms");

    let llvm = module.print(IrLevel::Llvm)?;
    assert!(llvm.contains("llvm.func"));
    println!("\n=== LLVM IR ({} chars, first 10 lines) ===", llvm.len());
    for line in llvm.lines().take(10) {
        println!("  {line}");
    }
    Ok(())
}
