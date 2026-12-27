// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower a calibrated transmon sequence through the operator stack without a GPU runtime.

use cudaq_pulse::{
    BuildResult, CompileOptions, EventKind, Gate, IrLevel, NS, compile, kernel, lines,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

#[kernel]
fn cz_pair(auxiliary_id: i64, data_id: i64, cz_ns: f64) -> BuildResult<()> {
    let x1 = qudit(auxiliary_id)?;
    let d2 = qudit(data_id)?;
    let mut auxiliary = drive_line(&x1)?;
    let mut data = drive_line(&d2)?;
    let x90 = drive_calibration(&auxiliary, Gate::X90, [0, 1])?;
    let x = drive_calibration(&data, Gate::X, [0, 1])?;

    drive_calibrated(&mut auxiliary, x90)?;
    drive_calibrated(&mut data, x)?;
    sync(&mut lines![&mut auxiliary, &mut data])?;

    // Reserve the published CZ slot before applying the closing X90.
    let cz_slot = NS.checked_scale(cz_ns)?;
    wait(&mut auxiliary, cz_slot.clone())?;
    wait(&mut data, cz_slot)?;
    sync(&mut lines![&mut auxiliary, &mut data])?;

    drive_calibrated(&mut auxiliary, x90)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let kernel = cz_pair(&target, 9, 1, 98.0)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let events = program.events(10_000)?;
    let timed: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) => Some((kind.as_str(), *qudit, start, *duration)),
            _ => None,
        })
        .collect();
    // Compare the concrete schedule and lowering counts with the Python example.
    assert_eq!(
        timed,
        [
            ("drive", 9, 0, 80),
            ("drive", 1, 0, 80),
            ("wait", 9, 80, 196),
            ("wait", 1, 80, 196),
            ("drive", 9, 276, 80),
        ]
    );
    let duration = program.duration()?;
    let operations = program.metrics().op_count;
    assert_eq!(operations, 12);
    assert_eq!(duration, NS.checked_scale(178.0)?);
    println!(
        "=== Scheduled Pulse MLIR, {operations} operations and {:.0} ns total ===",
        duration.as_nanoseconds()
    );
    print!("{}", program.mlir(IrLevel::Pulse)?);

    let qop = program.mlir(IrLevel::Qop)?;
    let drive_terms = qop.matches("qop.callback_scalar").count();
    assert_eq!(drive_terms, 6);
    println!("QOp: {drive_terms} time-dependent drive terms");

    let cudm = program.mlir(IrLevel::Cudm)?;
    let elementary_operators = cudm.matches("cudm.create_elementary_op").count();
    assert_eq!(elementary_operators, 4);
    println!("cuDensityMat: {elementary_operators} elementary operator creations");

    let llvm = program.mlir(IrLevel::Llvm)?;
    let runtime_calls = llvm.matches("llvm.call").count();
    assert_eq!(runtime_calls, 36);
    println!("LLVM: {runtime_calls} runtime calls");
    Ok(())
}
