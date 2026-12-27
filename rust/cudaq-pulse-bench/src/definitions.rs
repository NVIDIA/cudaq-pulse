// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, Param, Target, compile, kernel, system::QuantumSystem,
};
use serde_json::json;
use std::{collections::BTreeMap, hint::black_box};

#[kernel]
fn square_x(amplitude: &Param<f64>) -> BuildResult<()> {
    let qudit = runtime_qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let waveform = square(40, amplitude.expr())?;
    drive(&mut line, waveform)?;
    Ok(())
}

#[kernel]
fn square_mz(amplitude: &Param<f64>) -> BuildResult<()> {
    let qudit = runtime_qudit(0)?;
    let mut line = readout_line(&qudit)?;
    let waveform = square(64, amplitude.expr())?;
    readout(&mut line, waveform)?;
    Ok(())
}

#[kernel]
fn square_wide(width: &Param<i64>, amplitude: &Param<f64>) -> BuildResult<()> {
    let qudit = runtime_qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let waveform = square(width.expr(), amplitude.expr())?;
    drive(&mut line, waveform)?;
    Ok(())
}

/// Replace three calibrations on a registered system with Rust-authored kernels.
pub struct PreparedDefinitionKernels {
    system: QuantumSystem,
    target: Target,
}

impl PreparedDefinitionKernels {
    pub const REPETITIONS: usize = 10;

    pub fn prepare() -> Self {
        let system = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"}))
            .expect("load the registered benchmark system");
        let target = system.target().expect("read the benchmark target");
        let prepared = Self { system, target };
        for _ in 0..super::WARMUP {
            black_box(prepared.replace());
        }
        prepared
    }

    fn replace(&self) -> QuantumSystem {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let width = Param::<i64>::new(1, "width");
        let x = square_x(&self.target, &amplitude).expect("record the square x calibration");
        let mz =
            square_mz(&self.target, &amplitude).expect("record the square measurement calibration");
        let x_wide = square_wide(&self.target, &width, &amplitude)
            .expect("record the variable-width x calibration");

        let definitions = [
            ("x", x, &[][..], &[][..]),
            ("mz", mz, &[0][..], &[][..]),
            ("x_wide", x_wide, &[][..], &[("width", 40)][..]),
        ]
        .into_iter()
        .map(|(name, kernel, readouts, defaults)| {
            let compiled = compile(&kernel, &CompileOptions::default())
                .expect("compile the generic calibration kernel");
            let definition = compiled
                .calibration_definition(name, readouts, defaults)
                .expect("write the calibration definition from the kernel");
            (name.to_owned(), definition)
        })
        .collect::<BTreeMap<_, _>>();
        let mut system = self.system.clone();
        system
            .replace_mlir_definitions(definitions)
            .expect("replace the benchmark calibrations");
        system
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.replace());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::{LoadOptions, ScheduleOptions, export::ExportOptions, load};
    use cudaq_pulse_sys as sys;
    use serde_json::Value;
    use std::{
        ffi::{CStr, CString},
        mem::size_of,
        ptr, slice, str,
    };

    const CALLS: &[u8] = br#"module {
      func.func @shot(%q: !pulse.qudit) {
        %amp = arith.constant 0.125 : f64
        %n = arith.constant 52 : i64
        %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
        %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
        %d1, %t1 = pulse.call @x(%amp, %d, %t)
           : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %d2, %t2 = pulse.call @x_wide(%amp, %n, %d1, %t1)
           : (f64, i64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %d3, %t3, %r1, %rt1, %m = pulse.call @mz(%amp, %d2, %t2, %r, %rt)
           : (f64, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone)
             -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement)
        return
      }
    }"#;

    fn assert_native_ok(status: sys::cqp_status, operation: &str) {
        if status != sys::CQP_OK {
            // SAFETY: A failed C API call sets a thread-local error with a
            // NUL-terminated message that lives until the next C API call.
            let message = unsafe { CStr::from_ptr((*sys::cqp_last_error()).message) };
            panic!("{operation}: {}", message.to_string_lossy());
        }
    }

    fn definition_from_printed_kernel(
        mlir: &str,
        name: &str,
        readouts: &[i64],
        defaults: &[(&str, i64)],
        schedule: &ScheduleOptions<'_>,
    ) -> String {
        struct NativeModule(sys::cqp_module);

        impl Drop for NativeModule {
            fn drop(&mut self) {
                // SAFETY: This test owns the module handle.
                unsafe { sys::cqp_module_free(self.0) };
            }
        }

        let mut module = ptr::null_mut();
        // SAFETY: The byte slice and writable output slot live through the call.
        let status = unsafe {
            sys::cqp_module_read(mlir.as_ptr().cast(), mlir.len(), ptr::null(), &mut module)
        };
        assert_native_ok(status, "read the printed calibration kernel");
        let module = NativeModule(module);

        let name = CString::new(name).unwrap();
        let policy = CString::new(schedule.policy).unwrap();
        let default_names: Vec<_> = defaults
            .iter()
            .map(|&(name, _)| CString::new(name).unwrap())
            .collect();
        let length_defaults: Vec<_> = defaults
            .iter()
            .zip(&default_names)
            .map(|(&(_, cycles), name)| sys::cqp_calibration_length {
                name: name.as_ptr(),
                cycles,
            })
            .collect();
        let schedule = sys::cqp_schedule_options {
            size: size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: schedule.max_drives,
            max_readouts: schedule.max_readouts,
            readout_latency: schedule.readout_latency,
            switch_penalty: schedule.switch_penalty,
        };
        let options = sys::cqp_kernel_definition_options {
            size: size_of::<sys::cqp_kernel_definition_options>(),
            name: name.as_ptr(),
            returned_readouts: sys::cqp_span_i64 {
                data: readouts.as_ptr(),
                size: readouts.len(),
            },
            length_defaults: length_defaults.as_ptr(),
            length_default_count: length_defaults.len(),
            schedule: &schedule,
        };
        let mut output = sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        };
        // SAFETY: The module, options and their data are live and output is writable.
        let status = unsafe { sys::cqp_definition_from_kernel(module.0, &options, &mut output) };
        assert_native_ok(status, "write the definition from the printed kernel");
        // SAFETY: The successful call owns a buffer of output.size bytes.
        let text = unsafe {
            str::from_utf8(slice::from_raw_parts(output.data.cast(), output.size))
                .map(str::to_owned)
        };
        // SAFETY: The returned buffer is no longer borrowed.
        unsafe { sys::cqp_buffer_free(output) };
        text.unwrap()
    }

    #[test]
    fn rebuilt_definition_text_matches_the_textual_path() {
        let system = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"})).unwrap();
        let target = system.target().unwrap();
        let amplitude = Param::<f64>::new(0, "amplitude");
        let width = Param::<i64>::new(1, "width");
        let options = CompileOptions::default();
        let schedule = ScheduleOptions {
            policy: options.schedule.as_str(),
            ..ScheduleOptions::for_target(&target)
        };
        for (name, kernel, readouts, defaults) in [
            (
                "x",
                square_x(&target, &amplitude).unwrap(),
                &[][..],
                &[][..],
            ),
            (
                "mz",
                square_mz(&target, &amplitude).unwrap(),
                &[0][..],
                &[][..],
            ),
            (
                "x_wide",
                square_wide(&target, &width, &amplitude).unwrap(),
                &[][..],
                &[("width", 40)][..],
            ),
        ] {
            let compiled = compile(&kernel, &options).unwrap();
            let mlir = compiled.mlir().unwrap();
            if readouts.is_empty() && defaults.is_empty() {
                let error = compiled
                    .calibration_definition(name, &[0], defaults)
                    .unwrap_err();
                assert!(error.to_string().contains("the kernel returns readout 0"));
            }
            let native = compiled
                .calibration_definition(name, readouts, defaults)
                .unwrap();
            assert_eq!(compiled.mlir().unwrap(), mlir, "source kernel for {name}");
            // Reopening the generic source MLIR selects the textual C API path.
            let textual =
                definition_from_printed_kernel(&mlir, name, readouts, defaults, &schedule);
            assert_eq!(native, textual, "calibration definition for {name}");
        }
    }

    #[test]
    fn rebuilt_definitions_schedule_the_same_program_as_the_python_kernels() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/replace_definition_kernels.json"))
                .unwrap();
        let prepared = PreparedDefinitionKernels::prepare();
        let rebuilt = prepared.replace();
        let previous =
            serde_json::from_value::<BTreeMap<String, String>>(reference["definitions"].clone())
                .unwrap();
        assert_eq!(
            reference["repetitions"],
            PreparedDefinitionKernels::REPETITIONS
        );
        assert!(rebuilt.mlir_definitions().keys().eq(previous.keys()));
        let mut oracle = prepared.system.clone();
        oracle.replace_mlir_definitions(previous).unwrap();
        let controller = |target: &Target| {
            let options = LoadOptions {
                schedule: Some("asap"),
                ..LoadOptions::new("shot", target.clock_ghz(), 1)
            };
            let program = load(CALLS, target, &[0], &options).unwrap();
            program
                .export_v2(&ExportOptions::new("transmon_surface17", target))
                .unwrap()
        };
        assert_eq!(
            controller(&rebuilt.target().unwrap()),
            controller(&oracle.target().unwrap())
        );
    }
}
