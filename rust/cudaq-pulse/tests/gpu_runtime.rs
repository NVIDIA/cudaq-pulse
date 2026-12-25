// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{self, Command},
    time::{SystemTime, UNIX_EPOCH},
};

use cudaq_pulse::gpu::{GpuRuntime, GpuRuntimeError, GpuRuntimeOptions};

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = env::temp_dir().join(format!(
            "cudaq-pulse-mock-gpu-{}-{}",
            process::id(),
            stamp.as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn build_runtime(&self, devices: i32) -> PathBuf {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = self
            .0
            .join(format!("runtime-{devices}.{}", env::consts::DLL_EXTENSION));
        let shared = if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        };
        let output = Command::new(env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(["-std=c++20", shared, "-fPIC", "-I"])
            .arg(manifest.join("../../core/runtime/cudm"))
            .arg(format!("-DMOCK_GPU_COUNT={devices}"))
            .arg(manifest.join("tests/fixtures/gpu_runtime.cpp"))
            .arg("-o")
            .arg(&path)
            .output()
            .expect("run the C++ compiler for the mock runtime");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        path
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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
fn neutral_atom_model_refuses_gpu_without_opening_a_runtime() {
    use cudaq_pulse::{
        Argument, CompileOptions, Error, ErrorKind, Kernel, Param, Target, compile,
        simulation::CpuProgramOptions,
    };

    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/atom_array.json"
    ))
    .unwrap();
    let schedule = |target: &Target| {
        let kernel = Kernel::new("target_model", target, |builder| {
            let atom = builder.qudit(0)?;
            let mut line = builder.drive_line(&atom)?;
            let amplitude = Param::<f64>::new(0, "amplitude");
            let pulse = builder.square(2, &amplitude)?;
            builder.drive(&mut line, pulse)
        })
        .unwrap();
        compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[Argument::Float(0.0)])
            .unwrap()
    };
    let neutral = Target::from_json(document.to_string()).unwrap();
    let program = schedule(&neutral);
    let error = program.check_gpu_support().unwrap_err();
    assert_eq!(error, Error::CpuOnlySimulationModel("NeutralAtomModel"));
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let cpu = program
        .propagate_cpu(&CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..CpuProgramOptions::default()
        })
        .unwrap();
    assert_eq!(cpu.probability(0), Some(1.0));

    document.as_object_mut().unwrap().remove("simulation_model");
    let generic = Target::from_json(document.to_string()).unwrap();
    assert!(generic.has_own_carrier());
    assert!(schedule(&generic).check_gpu_support().is_ok());
}

#[test]
fn runtime_abi_and_device_checks_do_not_require_cuda() {
    let fixtures = FixtureDirectory::new();
    let unavailable = fixtures.build_runtime(0);
    let available = fixtures.build_runtime(1);
    let no_device = GpuRuntime::load_with(&GpuRuntimeOptions {
        library: Some(&unavailable),
        ..GpuRuntimeOptions::default()
    })
    .unwrap_err();
    assert!(
        matches!(no_device, GpuRuntimeError::DeviceUnavailable(_)),
        "{no_device}"
    );

    let mut options = GpuRuntimeOptions {
        library: Some(&available),
        expected_cudensitymat_abi: Some(400),
        ..GpuRuntimeOptions::default()
    };
    let mismatch = GpuRuntime::load_with(&options).unwrap_err();
    assert!(matches!(mismatch, GpuRuntimeError::Load(_)), "{mismatch}");
    assert!(
        mismatch
            .to_string()
            .contains("does not match the requested ABI")
    );

    options.expected_cudensitymat_abi = Some(300);
    let absent_library = fixtures.0.join("absent-dependency");
    let missing = GpuRuntime::load_with(&GpuRuntimeOptions {
        dependencies: &[&absent_library],
        ..options
    })
    .unwrap_err();
    assert!(matches!(missing, GpuRuntimeError::Load(_)), "{missing}");

    let runtime = GpuRuntime::load_with(&options).unwrap();
    assert_eq!(runtime.device_count(), 1);
    assert_eq!(runtime.cudensitymat_version(), 307);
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
