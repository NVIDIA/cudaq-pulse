// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check the Rust installation, native compiler, and simulation runtime.
//!
//! Run `cudaq-pulse-doctor --help` for system, GPU, and editor checks and
//! the option to emit JSON.

use std::{env, ffi::OsString, process::ExitCode};

use cudaq_pulse::{
    CompileOptions, Scheduled, abi_version, compile,
    gpu::{GpuRuntime, GpuRuntimeError},
    simulation::{CpuProgramOptions, DensityResult},
    system::{QuantumSystem, SystemError},
};
use serde_json::{Value, json};

const USAGE: &str = "Usage: cudaq-pulse-doctor [--json] [--system NAME|FILE | --allow-no-gpu | --expect-no-device | --setup-editor]";

#[derive(Default)]
enum Mode {
    #[default]
    Installation,
    AllowNoGpu,
    ExpectNoDevice,
    System(OsString),
    Editor,
}

impl Mode {
    fn installation(&self) -> bool {
        matches!(self, Self::Installation)
    }
}

fn compile_probe() -> Result<Scheduled, Box<dyn std::error::Error>> {
    let target = QuantumSystem::from_spec("transmon_surface17")?.target()?;
    #[cfg(feature = "macros")]
    #[cudaq_pulse::kernel]
    fn doctor_probe() {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let pulse = square(4, 0.1)?;
        drive(&mut control, pulse)?;
    }
    #[cfg(not(feature = "macros"))]
    use cudaq_pulse::__doctor_probe as doctor_probe;

    let probe = doctor_probe(&target)?;
    let program = compile(&probe, &CompileOptions::default())?.lower(&[])?;
    if program.duration_cycles()? != 4 {
        return Err("the probe must have a four-cycle schedule".into());
    }
    Ok(program)
}

fn check_density(density: DensityResult) -> Result<(), String> {
    let trace = (0..density.dimension())
        .filter_map(|level| density.probability(level))
        .sum::<f64>();
    if (trace - 1.0).abs() < 1e-9 {
        Ok(())
    } else {
        Err(format!(
            "the simulated density matrix has trace {trace}, expected 1"
        ))
    }
}

fn check(result: Result<(), String>) -> Value {
    json!({"checked": true, "ok": result.is_ok(), "error": result.err()})
}

fn system_details(system: &QuantumSystem) -> Value {
    json!({
        "ok": true,
        "name": system.name(),
        "clock_ghz": system.clock_ghz(),
        "layout": system.layout(),
        "control_system": system.control_system(),
    })
}

fn system_error(error: SystemError) -> Value {
    let problems: Vec<_> = error
        .problems()
        .iter()
        .map(
            |problem| json!({"path": problem.path, "message": problem.message, "fix": problem.fix}),
        )
        .collect();
    json!({"ok": false, "error": error.to_string(), "problems": problems})
}

fn gpu_probe(mode: &Mode, program: &Scheduled, options: &CpuProgramOptions<'_>) -> Value {
    match GpuRuntime::load() {
        Ok(runtime) => {
            let outcome = if matches!(mode, Mode::ExpectNoDevice) {
                Err("a usable GPU was found with --expect-no-device".into())
            } else {
                program
                    .propagate_gpu(&runtime, options)
                    .map_err(|error| error.to_string())
                    .and_then(check_density)
            };
            let mut report = check(outcome);
            report["device_count"] = json!(runtime.device_count());
            report["cudensitymat_version"] = json!(runtime.cudensitymat_version());
            report
        }
        Err(error) => {
            let configured = ["CUDM_RUNTIME_LIB", "CUDAQ_PULSE_CUDA"]
                .iter()
                .any(|name| env::var_os(name).is_some_and(|value| !value.is_empty()));
            let allowed = match mode {
                Mode::ExpectNoDevice => matches!(error, GpuRuntimeError::DeviceUnavailable(_)),
                Mode::AllowNoGpu => matches!(
                    error,
                    GpuRuntimeError::SupportNotBuilt(_) | GpuRuntimeError::DeviceUnavailable(_)
                ),
                _ => !configured && matches!(error, GpuRuntimeError::SupportNotBuilt(_)),
            };
            json!({"checked": true, "ok": allowed, "available": false, "message": error.to_string()})
        }
    }
}

fn installation_report(mode: &Mode) -> Value {
    let program = compile_probe();
    let compiler = check(program.as_ref().map(|_| ()).map_err(ToString::to_string));
    let skipped = json!({"checked": false, "ok": null});
    let options = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2],
        ..CpuProgramOptions::default()
    };
    let (cpu, gpu) = program.as_ref().map_or_else(
        |_| (skipped.clone(), skipped.clone()),
        |program| {
            let cpu = program
                .propagate_cpu(&options)
                .map_err(|error| error.to_string())
                .and_then(check_density);
            (check(cpu), gpu_probe(mode, program, &options))
        },
    );
    let system = match QuantumSystem::from_env() {
        Ok(system) => system_details(&system),
        Err(SystemError::NoProcessSystem) => json!({"ok": true, "name": null}),
        Err(error) => system_error(error),
    };
    let ok = [&compiler, &cpu, &gpu, &system]
        .iter()
        .all(|section| section["ok"] == true);
    json!({
        "cudaq_pulse": env!("CARGO_PKG_VERSION"),
        "platform": {"os": env::consts::OS, "arch": env::consts::ARCH},
        "c_api": abi_version().to_string(),
        "compiler": compiler,
        "cpu_simulation": cpu,
        "gpu_simulation": gpu,
        "process_quantum_system": system,
        "exit_code": u8::from(!ok),
    })
}

fn print_report(report: &Value, as_json: bool) {
    if as_json {
        println!("{report:#}");
        return;
    }
    for (label, value) in report.as_object().expect("a doctor report is an object") {
        if let Some(error) = value.get("error").and_then(Value::as_str) {
            println!("{label}: {error}");
        } else {
            println!("{label}: {value}");
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut mode = Mode::default();
    let mut as_json = false;
    let mut args = env::args_os().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--json" {
            as_json = true;
            continue;
        }
        if argument == "--help" || argument == "-h" {
            println!("{USAGE}");
            return Ok(ExitCode::SUCCESS);
        }
        if argument == "--version" {
            println!("cudaq-pulse-doctor {}", env!("CARGO_PKG_VERSION"));
            return Ok(ExitCode::SUCCESS);
        }
        if !mode.installation() {
            return Err("choose at most one diagnostic mode".into());
        }
        mode = match argument.to_str() {
            Some("--allow-no-gpu") => Mode::AllowNoGpu,
            Some("--expect-no-device") => Mode::ExpectNoDevice,
            Some("--setup-editor") => Mode::Editor,
            Some("--system") => Mode::System(args.next().ok_or("--system needs a name or file")?),
            _ => return Err(format!("unknown argument {argument:?}")),
        };
    }

    let report = match mode {
        Mode::Editor => {
            if as_json {
                return Err("--json does not apply to --setup-editor".into());
            }
            println!("Open the Cargo workspace in rust-analyzer. Run cargo clippy to check it.");
            return Ok(ExitCode::SUCCESS);
        }
        Mode::System(spec) => {
            let mut report = QuantumSystem::from_spec(&spec)
                .map_or_else(system_error, |system| system_details(&system));
            report["exit_code"] = json!(u8::from(report["ok"] != true));
            report
        }
        mode => installation_report(&mode),
    };
    print_report(&report, as_json);
    Ok(ExitCode::from(u8::from(report["exit_code"] != 0)))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
