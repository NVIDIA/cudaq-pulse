// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    error::Error,
    num::NonZeroUsize,
};

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileOptions, Kernel, Param, Scheduled, Target, compile,
    compiler::{CacheInfo, Static, StaticCompileError, StaticKernelCache},
    export::ExportOptions,
    kernel,
    system::{QuantumSystem, QuditHandle},
};
use serde::Deserialize;

#[kernel]
fn captured_sequence(duration: i64, amplitudes: [f64; 2]) {
    let mut control = drive_line(&qudit(0)?)?;
    for amplitude in amplitudes {
        drive(&mut control, square(duration, amplitude)?)?;
    }
    let runtime_gain = Param::<f64>::new(0, "runtime_gain");
    drive(&mut control, square(duration, runtime_gain.expr())?)?;
}

#[test]
fn static_cache_distinguishes_python_capture_changes_and_keeps_totals()
-> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))?;
    let oracle: serde_json::Value = serde_json::from_str(include_str!("builder_oracle.json"))?;
    let packed = RefCell::new(Vec::new());
    let mut cache = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        NonZeroUsize::new(2).unwrap(),
        |target, &(duration, amplitudes): &(i64, [u64; 2])| {
            let program = captured_sequence(target, duration, amplitudes.map(f64::from_bits))?;
            packed.borrow_mut().push(program.packed_words().to_vec());
            Ok(program)
        },
    );
    let initial = (40, [0.125_f64.to_bits(), 0.0_f64.to_bits()]);
    let signed_zero = (40, [0.125_f64.to_bits(), (-0.0_f64).to_bits()]);
    let changed = (48, [0.25_f64.to_bits(), (-0.0_f64).to_bits()]);
    for (duration, amplitudes) in [initial, signed_zero, initial, changed] {
        let compiled = cache.compile(Static::new((duration, amplitudes)))?;
        assert_eq!(compiled.parameters()[0].name.as_ref(), "runtime_gain");
        let schedule = compiled.lower(&[Argument::Float(0.0625)])?;
        assert_eq!(schedule.duration_cycles()?, duration * 3);
    }
    assert_eq!(
        cache.cache_info(),
        CacheInfo {
            size: 2,
            hits: 1,
            misses: 3,
            evictions: 1,
            capacity: 2,
        }
    );
    assert!(cache.compile(Static::new((0, initial.1))).is_err());
    let before_clear = cache.cache_info();
    assert_eq!((before_clear.misses, before_clear.evictions), (3, 1));

    cache.cache_clear();
    assert_eq!(
        cache.cache_info(),
        CacheInfo {
            size: 0,
            ..before_clear
        }
    );
    cache.compile(Static::new(signed_zero))?;
    assert_eq!(cache.cache_info().misses, 4);

    let keys = [
        "captured_sequence_initial",
        "captured_sequence_signed_zero",
        "captured_sequence_changed",
        "captured_sequence_signed_zero",
    ];
    let readings = packed.into_inner();
    assert_eq!(readings.len(), keys.len());
    for (key, actual) in keys.into_iter().zip(readings) {
        let expected = &oracle[key]["packed_words"];
        assert_eq!(&serde_json::to_value(actual)?, expected, "{key}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct CaptureFixture {
    projected: Vec<CaptureRun>,
    missing_item: String,
    whole: Vec<CaptureRun>,
    method: Vec<CaptureRun>,
    signed_zero: Vec<CaptureRun>,
    rebound: Vec<CaptureRun>,
    captured_qudit: Vec<CaptureRun>,
}

#[derive(Deserialize)]
struct CaptureRun {
    compiled: usize,
    drives: Vec<Drive>,
}

#[derive(Deserialize)]
struct Drive {
    carrier: i64,
    duration: i64,
    frequency_hz: f64,
    amplitude: f64,
}

fn captures() -> serde_json::Result<CaptureFixture> {
    serde_json::from_str(include_str!("../../../tests/parity/capture_guards.json"))
}

fn check_drives(
    schedule: &Scheduled,
    export: &ExportOptions<'_>,
    expected: &CaptureRun,
) -> Result<(), Box<dyn Error>> {
    let program: serde_json::Value = serde_json::from_slice(&schedule.export_v1(export, None)?)?;
    let drives: Vec<_> = program["events"]
        .as_array()
        .expect("controller events")
        .iter()
        .filter(|event| event["kind"] == "drive")
        .collect();
    assert_eq!(drives.len(), expected.drives.len());
    for (event, pulse) in drives.into_iter().zip(&expected.drives) {
        assert_eq!(event["qudit"].as_i64(), Some(pulse.carrier));
        assert_eq!(event["duration_cycles"].as_i64(), Some(pulse.duration));
        assert!((event["frequency_hz"].as_f64().unwrap() - pulse.frequency_hz).abs() < 1e-5);
        assert_eq!(
            event["waveform"]["params"]["amplitude"].as_f64(),
            Some(pulse.amplitude)
        );
    }
    Ok(())
}

#[kernel]
fn capture_pulse(duration: i64, amplitude: f64) {
    let mut line = drive_line(&qudit(0)?)?;
    drive(&mut line, square(duration, amplitude)?)?;
}

#[kernel]
fn use_whole_table(scales: &[(&str, u64)]) {
    let mut line = drive_line(&qudit(0)?)?;
    for &(_, scale) in scales {
        drive(&mut line, square(8, f64::from_bits(scale))?)?;
    }
    let contains_c = scales.iter().any(|(key, _)| *key == "c");
    drive(&mut line, square(8, if contains_c { 0.5 } else { 0.1 })?)?;
    drive(&mut line, square(8 * scales.len() as i64, 0.1)?)?;
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct OrderedScales(Vec<(&'static str, u64)>);

#[test]
fn explicit_static_keys_match_projected_and_whole_capture_changes() -> Result<(), Box<dyn Error>> {
    let fixture = captures()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let capacity = NonZeroUsize::new(8).unwrap();
    let mut projected = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        capacity,
        |target, entry: &Option<(i64, u64)>| {
            let (duration, bits) = entry.ok_or(BuildError::InvalidInput("missing calibration"))?;
            capture_pulse(target, duration, f64::from_bits(bits))
        },
    );
    let capture_key = |table: &HashMap<&str, (i64, f64)>| {
        Static::new(
            table
                .get("q3")
                .map(|&(cycles, amplitude)| (cycles, amplitude.to_bits())),
        )
    };
    let mut table = HashMap::new();
    for ((carrier, duration, amplitude), expected) in [
        ("q3", 40, 0.1_f64),
        ("q4", 8, 0.9),
        ("q3", 40, 0.2),
        ("q3", 16, 0.2),
        ("q3", 40, 0.3),
    ]
    .into_iter()
    .zip(&fixture.projected)
    {
        table.insert(carrier, (duration, amplitude));
        let schedule = projected.compile(capture_key(&table))?.lower(&[])?;
        assert_eq!(projected.cache_info().misses, expected.compiled);
        check_drives(&schedule, &export, expected)?;
    }
    let removed = table.remove("q3").expect("the capture existed");
    assert_eq!(fixture.missing_item, "python_error");
    assert!(matches!(
        projected.compile(capture_key(&table)),
        Err(StaticCompileError::Record(BuildError::InvalidInput(
            "missing calibration"
        )))
    ));
    table.insert("q3", removed);
    let schedule = projected.compile(capture_key(&table))?.lower(&[])?;
    let expected = fixture.projected.last().expect("restored capture");
    assert_eq!(projected.cache_info().misses, expected.compiled);
    check_drives(&schedule, &export, expected)?;

    let mut whole = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        capacity,
        |target, scales: &OrderedScales| use_whole_table(target, &scales.0),
    );
    let mut scales = OrderedScales(vec![("a", 0.5_f64.to_bits()), ("b", 0.25_f64.to_bits())]);
    for (step, expected) in fixture.whole.iter().enumerate() {
        if step == 1 {
            scales.0[1].1 = 0.75_f64.to_bits();
        } else if step == 2 {
            scales.0.push(("c", 1.0_f64.to_bits()));
        }
        let schedule = whole.compile(Static::new(scales.clone()))?.lower(&[])?;
        assert_eq!(whole.cache_info().misses, expected.compiled);
        check_drives(&schedule, &export, expected)?;
    }
    Ok(())
}

#[kernel]
fn use_signed_zero(signs: [u64; 2]) {
    let mut line = drive_line(&qudit(0)?)?;
    drive(
        &mut line,
        square(8, 0.1_f64.copysign(f64::from_bits(signs[0])))?,
    )?;
    drive(
        &mut line,
        square(8, 0.2_f64.copysign(f64::from_bits(signs[1])))?,
    )?;
}

struct Gate {
    amplitude: f64,
    runs: usize,
}

impl Gate {
    fn capture(&self) -> u64 {
        self.amplitude.to_bits()
    }
}

#[test]
fn explicit_static_keys_match_changed_methods_and_signed_zeros() -> Result<(), Box<dyn Error>> {
    let fixture = captures()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let capacity = NonZeroUsize::new(4).unwrap();
    let mut methods = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        capacity,
        |target, &bits: &u64| capture_pulse(target, 40, f64::from_bits(bits)),
    );
    let mut gate = Gate {
        amplitude: 0.1,
        runs: 0,
    };
    for (step, expected) in fixture.method.iter().enumerate() {
        match step {
            1 => gate.runs += 1,
            2 => gate.amplitude = 0.2,
            3 => {
                gate = Gate {
                    amplitude: 0.3,
                    runs: 0,
                }
            }
            _ => (),
        }
        let schedule = methods.compile(Static::new(gate.capture()))?.lower(&[])?;
        assert_eq!(methods.cache_info().misses, expected.compiled);
        check_drives(&schedule, &export, expected)?;
    }

    let mut signs = StaticKernelCache::new(
        &target,
        CompileOptions::default(),
        capacity,
        |target, &signs: &[u64; 2]| use_signed_zero(target, signs),
    );
    for (values, expected) in [[0.0_f64, 0.0], [-0.0, 0.0], [-0.0, -0.0]]
        .into_iter()
        .zip(&fixture.signed_zero)
    {
        let schedule = signs
            .compile(Static::new(values.map(f64::to_bits)))?
            .lower(&[])?;
        assert_eq!(signs.cache_info().misses, expected.compiled);
        check_drives(&schedule, &export, expected)?;
    }
    Ok(())
}

#[test]
fn rebuilt_kernel_observes_rebound_closure_without_changing_previous_recordings()
-> Result<(), Box<dyn Error>> {
    let fixture = captures()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let amplitude = Cell::new(0.1);
    let record = |target| capture_pulse(target, 10, amplitude.get());
    let initial = record(&target)?;
    amplitude.set(0.4);
    let rebuilt = initial.rebuild(record)?;
    for (kernel, expected) in [&initial, &rebuilt].into_iter().zip(&fixture.rebound) {
        let schedule = compile(kernel, &CompileOptions::default())?.lower(&[])?;
        check_drives(&schedule, &export, expected)?;
    }
    Ok(())
}

#[kernel]
fn use_captured_handle<'host>(carrier: QuditHandle<'host>) {
    let mut line = drive_line(&bound_qudit(carrier)?)?;
    drive(&mut line, square(40, 0.1)?)?;
}

fn record_handle<'a>(target: &'a Target, handle: &QuditHandle<'_>) -> BuildResult<Kernel<'a>> {
    use_captured_handle(target, *handle)
}

#[test]
fn rebound_captured_qudits_use_explicit_target_caches() -> Result<(), Box<dyn Error>> {
    let fixture = captures()?;
    let first = QuantumSystem::from_spec("transmon_lattice:4")?;
    let second = QuantumSystem::from_spec("transmon_surface17")?;
    let first_target = first.target()?;
    let second_target = second.target()?;
    let first_export = ExportOptions::new(first.name(), &first_target);
    let second_export = ExportOptions::new(second.name(), &second_target);
    let capacity = NonZeroUsize::new(4).unwrap();
    let mut first_cache = StaticKernelCache::new(
        &first_target,
        CompileOptions::default(),
        capacity,
        record_handle,
    );
    let mut second_cache = StaticKernelCache::new(
        &second_target,
        CompileOptions::default(),
        capacity,
        record_handle,
    );
    let initial = first.qudit_handle(0)?;
    let equivalent = first.clone();
    let foreign = second.qudit_handle(1)?;
    for (handle, expected) in [
        initial,
        first.qudit_handle(3)?,
        foreign,
        equivalent.qudit_handle(0)?,
    ]
    .into_iter()
    .zip(&fixture.captured_qudit)
    {
        let (cache, export) = if handle.system().name() == first.name() {
            (&mut first_cache, &first_export)
        } else {
            (&mut second_cache, &second_export)
        };
        let schedule = cache.compile(Static::new(handle))?.lower(&[])?;
        check_drives(&schedule, export, expected)?;
    }
    assert_eq!(
        (
            first_cache.cache_info().hits,
            first_cache.cache_info().misses
        ),
        (1, 2)
    );
    assert_eq!(second_cache.cache_info().misses, 1);
    assert!(matches!(
        first_cache.compile(Static::new(foreign)),
        Err(StaticCompileError::Record(
            BuildError::QuantumSystemMismatch { carrier: 1, .. }
        ))
    ));
    assert_eq!(first_cache.cache_info().misses, 2);
    Ok(())
}
