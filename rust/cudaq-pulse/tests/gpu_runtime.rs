// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use cudaq_pulse::gpu::{GpuRuntime, GpuRuntimeError, GpuRuntimeOptions};

#[test]
fn missing_explicit_gpu_runtime_is_a_load_error() {
    let path = Path::new("/cudaq-pulse/missing/test/runtime.so");
    let error = GpuRuntime::load_with(&GpuRuntimeOptions {
        library: Some(path),
        ..GpuRuntimeOptions::default()
    })
    .unwrap_err();
    assert!(matches!(&error, GpuRuntimeError::Load(_)), "{error}");
}

#[test]
#[ignore = "requires a working NVIDIA GPU and cuDensityMat runtime"]
fn native_gpu_agrees_with_cpu_on_a_scheduled_program() {
    use cudaq_pulse::{CompileOptions, Kernel, NS, Target, compile, simulation::CpuProgramOptions};

    let gpu = GpuRuntime::load().unwrap();
    assert!(gpu.device_count() > 0 && gpu.cudensitymat_version() > 0);
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let pi_over_two = std::f64::consts::FRAC_PI_2;
    let kernel = Kernel::new("gpu_rabi", &target, |builder| {
        let q = builder.qudit(0)?;
        let mut line = builder.drive_line(&q)?;
        let wave = builder.square(NS.checked_scale(20.0)?, pi_over_two / 20.0)?;
        builder.drive(&mut line, wave)?;
        builder.wait(&mut line, NS.checked_scale(5.0)?)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let options = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2; 17],
        drive_scale_rad_per_ns: &[1.0; 17],
        t1_ns: &[120.0; 17],
        t2_ns: &[110.0; 17],
        steps: 600,
        ..CpuProgramOptions::default()
    };
    let reference = scheduled.propagate_cpu(&options).unwrap();
    let actual = scheduled.propagate_gpu(&gpu, &options).unwrap();
    assert_eq!(actual.dimension(), reference.dimension());
    for (a, b) in actual.density().iter().zip(reference.density()) {
        let distance = (a.real - b.real).hypot(a.imaginary - b.imaginary);
        assert!(distance <= 1e-6, "GPU {a:?}, CPU {b:?}, delta {distance}");
    }
    let expectation = |state: &cudaq_pulse::simulation::DensityResult| {
        state.probability(0).unwrap() - state.probability(1).unwrap()
    };
    assert!((expectation(&actual) - expectation(&reference)).abs() <= 1e-6);

    // Feed a non-diagonal, complex density back to both paths, exercising
    // cuDensityMat's column-major initial-state exchange in both directions.
    let options = CpuProgramOptions {
        initial_density: reference.density(),
        ..options
    };
    let expected = scheduled.propagate_cpu(&options).unwrap();
    let actual = scheduled.propagate_gpu(&gpu, &options).unwrap();
    for (a, b) in actual.density().iter().zip(expected.density()) {
        let distance = (a.real - b.real).hypot(a.imaginary - b.imaginary);
        assert!(distance <= 1e-6, "GPU {a:?}, CPU {b:?}, delta {distance}");
    }
}
