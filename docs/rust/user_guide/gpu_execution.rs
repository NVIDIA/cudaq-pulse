// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, IrLevel, NS, Target, compile,
    gpu::{GpuRuntime, GpuRuntimeError},
    kernel,
    simulation::CpuProgramOptions,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:runtime]
    docs_snippets::region("runtime"); // docs:hide
    fn load_runtime() -> Result<GpuRuntime, GpuRuntimeError> {
        GpuRuntime::load()
    }
    // [/docs:runtime]

    // [docs:lower]
    docs_snippets::region("lower"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    #[kernel]
    fn my_kernel() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let wave = gaussian(NS.checked_scale(20.0)?, 0.3, NS.checked_scale(5.0)?)?;
        drive(&mut control, wave)?;
    }
    let kernel = my_kernel(&target)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let llvm_ir = scheduled.mlir(IrLevel::Llvm)?;
    println!("{llvm_ir}");
    // [/docs:lower]
    assert!(llvm_ir.contains("llvm.func @main"));

    if cfg!(feature = "gpu") {
        docs_snippets::region("simulate");
    }
    // [docs:simulate]
    #[kernel]
    fn x_gate() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let wave = square(NS.checked_scale(20.0)?, std::f64::consts::PI / 20.0)?;
        drive(&mut control, wave)?;
    }
    let kernel = x_gate(&target)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let options = CpuProgramOptions {
        modes: &[0],
        level_counts: &[3],
        anharmonicity_hz: &[-200.0e6],
        drive_scale_rad_per_ns: &[1.0],
        t1_ns: &[50_000.0],
        t2_ns: &[30_000.0],
        window_ns: Some([0.0, 20.0]),
        steps: 200,
        ..Default::default()
    };
    if cfg!(feature = "gpu") {
        // docs:hide
        let runtime = load_runtime()?;
        let result = scheduled.propagate_gpu(&runtime, &options)?;
        println!("{:?}", result.density());
    } // docs:hide
    // [/docs:simulate]

    let cpu = scheduled.propagate_cpu(&options)?;
    assert!(cpu.probability(1).unwrap() > 0.98);
    Ok(())
}
