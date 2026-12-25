// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = if cfg!(feature = "gpu") {
        // [docs:runtime]
        docs_snippets::region("runtime"); // docs:hide
        use cudaq_pulse::gpu::GpuRuntime;

        let runtime = GpuRuntime::load()?;
        // [/docs:runtime]
        Some(runtime)
    } else {
        None
    };

    // [docs:system]
    docs_snippets::region("system"); // docs:hide
    use cudaq_pulse::{NS, Target, system::Coupling};

    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    const D2: usize = 1;
    const X1: usize = 9;
    let coupling = Coupling {
        qudits: [X1 as i64, D2 as i64],
        strength_hz: Some(5_918_429.535_635_205),
        calibrations: vec![],
    };
    let cz_slot = NS.checked_scale(98.0)?;
    // [/docs:system]

    // [docs:kernel]
    docs_snippets::region("kernel"); // docs:hide
    use cudaq_pulse::{CompileOptions, Gate, Kernel, compile};

    let evolve_pair = Kernel::new("evolve_pair", &target, |builder| {
        let a = builder.qudit(X1 as i64)?;
        let b = builder.qudit(D2 as i64)?;
        let mut drive_a = builder.drive_line(&a)?;
        let mut drive_b = builder.drive_line(&b)?;
        let half_flip = drive_a.calibration(builder, Gate::X90, [0, 1])?;
        let flip = drive_b.calibration(builder, Gate::X, [0, 1])?;
        builder.drive_calibrated(&mut drive_a, half_flip)?;
        builder.drive_calibrated(&mut drive_b, flip)?;
        builder.sync(&mut [(&mut drive_a).into(), (&mut drive_b).into()])?;
        builder.wait(&mut drive_a, cz_slot.clone())?;
        builder.wait(&mut drive_b, cz_slot.clone())
    })?;
    let scheduled = compile(&evolve_pair, &CompileOptions::default())?.lower(&[])?;
    // [/docs:kernel]
    assert_eq!(scheduled.duration()?, NS.checked_scale(138.0)?);

    // [docs:cpu]
    docs_snippets::region("cpu"); // docs:hide
    use cudaq_pulse::simulation::{CpuProgramOptions, SimOptions, SimulationResult, simulate};

    // Simulation parameters from the X1–D2 model, indexed by physical ID.
    let mut qudit_frequency_hz = [0.0; X1 + 1];
    [qudit_frequency_hz[D2], qudit_frequency_hz[X1]] =
        [3_993_965_140.534_284, 6_097_016_264.128_36];
    let mut anharmonicity_hz = [0.0; X1 + 1];
    [anharmonicity_hz[D2], anharmonicity_hz[X1]] =
        [-183_994_047.384_973_88, -169_997_290.159_458_37];
    let mut t1_ns = [0.0; X1 + 1];
    [t1_ns[D2], t1_ns[X1]] = [33_000.0, 12_400.0];
    let mut t2_ns = [0.0; X1 + 1];
    [t2_ns[D2], t2_ns[X1]] = [13_500.0, 5_600.0];
    let mut thermal_populations = [0.0; X1 + 1];
    [thermal_populations[D2], thermal_populations[X1]] = [0.007, 0.002];
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[D2 as i64, X1 as i64],
            level_counts: &[3; X1 + 1],
            qudit_frequency_hz: &qudit_frequency_hz,
            anharmonicity_hz: &anharmonicity_hz,
            t1_ns: &t1_ns,
            t2_ns: &t2_ns,
            thermal_populations: &thermal_populations,
            drive_scale_rad_per_ns: &[1.0; X1 + 1],
            couplings: &[coupling],
            ..Default::default()
        },
        dt_ns: Some(0.02),
        ..Default::default()
    };
    let cpu = simulate(&scheduled, &options)?;
    let print_excited = |state: &SimulationResult| {
        for (name, qudit) in [("X1", X1), ("D2", D2)] {
            let excited = state.level_populations(qudit as i64).unwrap()[1];
            println!("{name} excited: {excited:.4}");
        }
    };
    println!("dimensions: ({}, {})", cpu.dims[0], cpu.dims[1]);
    print_excited(&cpu);
    // [/docs:cpu]
    assert_eq!(cpu.density.dimension(), 9);

    if let Some(runtime) = runtime {
        // [docs:gpu]
        docs_snippets::region("gpu"); // docs:hide
        use cudaq_pulse::simulation::SimulationBackend;

        let gpu = simulate(
            &scheduled,
            &SimOptions {
                backend: SimulationBackend::Gpu(&runtime),
                ..options
            },
        )?;
        assert_eq!(gpu.dims, cpu.dims);
        print_excited(&gpu);

        let difference = gpu
            .density
            .density()
            .iter()
            .zip(cpu.density.density())
            .map(|(gpu, cpu)| (gpu.real - cpu.real).hypot(gpu.imaginary - cpu.imaginary))
            .fold(0.0, f64::max);
        println!("largest difference: {difference}");
        // [/docs:gpu]
    }

    // [docs:llvm]
    docs_snippets::region("llvm"); // docs:hide
    use cudaq_pulse::IrLevel;

    let llvm = scheduled.mlir(IrLevel::Llvm)?;
    println!(
        "LLVM calls from the scheduled module: {}",
        llvm.matches("llvm.call").count()
    );
    // [/docs:llvm]
    assert!(llvm.contains("llvm.func @main"));
    Ok(())
}
