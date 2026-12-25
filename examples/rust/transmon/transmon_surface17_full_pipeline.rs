// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower a calibrated transmon sequence through the operator stack without a GPU runtime.

use cudaq_pulse::{CompileOptions, EventKind, Gate, IrLevel, Kernel, NS, compile};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let kernel = Kernel::new("cz_pair", &target, |builder| {
        let x1 = builder.qudit(9)?;
        let d2 = builder.qudit(1)?;
        let mut auxiliary = builder.drive_line(&x1)?;
        let mut data = builder.drive_line(&d2)?;
        let x90 = auxiliary.calibration(builder, Gate::X90, [0, 1])?;
        let x = data.calibration(builder, Gate::X, [0, 1])?;

        builder.drive_calibrated(&mut auxiliary, x90)?;
        builder.drive_calibrated(&mut data, x)?;
        builder.sync(&mut [(&mut auxiliary).into(), (&mut data).into()])?;

        // The Python program waits for the published X1–D2 CZ duration.
        let cz_slot = NS.checked_scale(98.0)?;
        builder.wait(&mut auxiliary, cz_slot.clone())?;
        builder.wait(&mut data, cz_slot)?;
        builder.sync(&mut [(&mut auxiliary).into(), (&mut data).into()])?;

        builder.drive_calibrated(&mut auxiliary, x90)
    })?;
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
