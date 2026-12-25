// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildInputs, CacheInfo, ClassicalAnswer, ClassicalFunction, ClassicalType,
    CompileError, CompileOptions, Definition, DefinitionLines, EventKind, IrLevel, Kernel,
    KernelBuilder, LineRole, Module, NS, Param, ScheduleOptions, SiteMove, Target, Time, compile,
    export::{ControllerProgram, EventKind as ExportEvent, ExportOptions},
};

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");

#[test]
fn compile_and_lower_reuses_a_concrete_schedule() {
    let target = Target::from_json(TARGET).unwrap();
    let amplitude = Param::<f64>::new(0, "amplitude");
    let kernel = Kernel::new("rabi", &target, |builder| {
        let carrier = builder.qudit(0)?;
        let mut line = builder.drive_line(&carrier)?;
        let waveform = builder.square(NS.checked_scale(40.0)?, amplitude.expr())?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    assert_eq!(compiled.metrics().parameter_count, 1);
    assert_eq!(compiled.parameters()[0].name.as_ref(), "amplitude");
    assert!(!compiled.mlir().unwrap().is_empty());
    assert!(matches!(
        compiled.lower(&[]),
        Err(CompileError::ArgumentCount { .. })
    ));
    assert!(matches!(
        compiled.lower(&[Argument::Integer(1)]),
        Err(CompileError::ArgumentType { .. })
    ));

    let first = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let repeated = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let other = compiled.lower(&[Argument::Float(0.25)]).unwrap();
    assert_eq!(
        first.mlir(IrLevel::Pulse).unwrap(),
        repeated.mlir(IrLevel::Pulse).unwrap()
    );
    assert_ne!(
        first.mlir(IrLevel::Pulse).unwrap(),
        other.mlir(IrLevel::Pulse).unwrap()
    );
    assert_eq!(first.events(10).unwrap(), other.events(10).unwrap());
    assert_eq!(first.duration().unwrap(), Time::from(40));
    let events = first.events(10).unwrap();
    assert_eq!(events.root_events().len(), 1);
    assert!(matches!(&events.root_events()[0].kind, EventKind::Timed {
        kind, qudit: Some(0), duration_cycles: Some(80), ..
    } if kind == "drive"));
}

#[test]
fn specializing_a_waveform_length_updates_the_drive_schedule() {
    let target = Target::from_json(TARGET).unwrap();
    let duration = Param::<i64>::new(0, "duration");
    let kernel = Kernel::new("duration_sweep", &target, |builder| {
        let carrier = builder.qudit(0)?;
        let mut line = builder.drive_line(&carrier)?;
        let waveform = builder.square(duration.expr(), 0.125)?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    for cycles in [20, 32] {
        let scheduled = compiled.lower(&[Argument::Integer(cycles)]).unwrap();
        assert_eq!(scheduled.duration_cycles().unwrap(), cycles);
        let events = scheduled.events(10).unwrap();
        assert!(matches!(&events.root_events()[0].kind, EventKind::Timed {
            kind, qudit: Some(0), duration_cycles: Some(duration), ..
        } if kind == "drive" && *duration == cycles));
    }
}

#[test]
fn specialization_cache_tracks_numeric_values_placements_and_evictions() {
    let target = Target::from_json(TARGET).unwrap();
    let amplitude = Param::<f64>::new(0, "amplitude");
    let kernel = Kernel::new("cached_rabi", &target, |builder| {
        let carrier = builder.runtime_qudit(0)?;
        let mut line = builder.drive_line(&carrier)?;
        let waveform = builder.square(40, amplitude.expr())?;
        builder.drive(&mut line, waveform)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let lower = |carrier, value| {
        compiled
            .lower_placed(&[Argument::Float(value)], &[carrier])
            .unwrap()
    };
    let initial = CacheInfo {
        size: 0,
        hits: 0,
        misses: 0,
        evictions: 0,
        capacity: 8,
    };
    assert_eq!(compiled.cache_info(), initial);
    assert!(
        compiled
            .lower_placed(&[Argument::Float(0.125)], &[-1])
            .is_err()
    );
    assert!(
        compiled
            .lower_placed(&[Argument::Integer(1)], &[0])
            .is_err()
    );
    assert_eq!(compiled.cache_info(), initial);

    let first = lower(0, 0.125);
    lower(1, 0.125);
    lower(0, 0.25);
    lower(0, 0.125);
    assert_eq!(
        compiled.cache_info(),
        CacheInfo {
            size: 3,
            misses: 3,
            hits: 1,
            ..initial
        }
    );

    for index in 0..5 {
        lower(2, 0.01 * f64::from(index + 1));
    }
    let full = CacheInfo {
        size: 8,
        misses: 8,
        hits: 1,
        ..initial
    };
    assert_eq!(compiled.cache_info(), full);

    lower(2, 0.375);
    lower(0, 0.125);
    let first_eviction = CacheInfo {
        misses: 9,
        hits: 2,
        evictions: 1,
        ..full
    };
    assert_eq!(compiled.cache_info(), first_eviction);
    // The earlier hit refreshed the first key, so the carrier 1 entry was evicted.
    lower(1, 0.125);
    let cleared = CacheInfo {
        size: 0,
        misses: 10,
        evictions: 2,
        ..first_eviction
    };
    compiled.cache_clear();
    assert_eq!(compiled.cache_info(), cleared);
    let recompiled = lower(0, 0.125);
    assert_eq!(
        compiled.cache_info(),
        CacheInfo {
            size: 1,
            misses: 11,
            ..cleared
        }
    );
    assert_eq!(
        first.mlir(IrLevel::Pulse).unwrap(),
        recompiled.mlir(IrLevel::Pulse).unwrap()
    );
}

#[test]
fn one_compiled_kernel_places_and_exports_runtime_qudits() {
    let target = Target::from_json(TARGET).unwrap();
    let frequency = Param::<f64>::new(0, "f12_hz");
    let kernel = Kernel::new("excite_to_two", &target, |builder| {
        let runtime = builder.runtime_qudit(0)?;
        let mut drive = builder.drive_line(&runtime)?;
        let first = builder.gaussian(NS.checked_scale(40.0)?, 0.25, NS.checked_scale(10.0)?)?;
        builder.drive(&mut drive, first)?;
        builder.set_frequency(drive.tone(), frequency.expr())?;
        let second = builder.gaussian(NS.checked_scale(40.0)?, 0.18, NS.checked_scale(10.0)?)?;
        builder.drive(&mut drive, second)?;
        let mut readout = builder.readout_line(&runtime)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let wave = builder.square(NS.checked_scale(400.0)?, 0.05)?;
        builder.readout(&mut readout, wave)?;
        Ok(())
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    assert!(compiled.mlir().unwrap().contains("pulse.slot"));
    let argument = [Argument::Float(4.0e9)];
    assert!(matches!(
        compiled.lower(&argument),
        Err(CompileError::CarrierCount {
            expected: 1,
            found: 0
        })
    ));
    assert!(matches!(
        compiled.lower_placed(&argument, &[-1]),
        Err(CompileError::InvalidCarrier {
            slot: 0,
            carrier: -1
        })
    ));

    let options = ExportOptions::new("transmon_surface17", &target);
    for carrier in 0..4 {
        let f12 = target
            .line_tones(carrier, LineRole::Drive)
            .unwrap()
            .frequencies_hz[&[1, 2]];
        let arguments = [Argument::Float(f12)];
        let scheduled = compiled.lower_placed(&arguments, &[carrier]).unwrap();
        let repeat = compiled.lower_placed(&arguments, &[carrier]).unwrap();
        let exported = scheduled.export_v2(&options).unwrap();
        assert_eq!(exported, repeat.export_v2(&options).unwrap());
        let program = ControllerProgram::from_bytes(&exported).unwrap();
        assert_eq!(program.qudits, [carrier]);
        let drives: Vec<_> = program
            .events
            .iter()
            .filter(|event| event.kind == ExportEvent::Drive)
            .map(|event| event.tones[0].frequency_hz.unwrap())
            .collect();
        assert_eq!(drives.len(), 2);
        let carrier = carrier as usize;
        assert!((drives[0] - target.qudit_frequencies_hz()[carrier]).abs() < 1.0);
        assert!((drives[1] - f12).abs() < 1.0);
        let readout = program
            .events
            .iter()
            .find(|event| event.kind == ExportEvent::Readout)
            .unwrap();
        let tone = readout.tones[0].frequency_hz.unwrap();
        assert!((tone - target.readout_frequencies_hz()[carrier]).abs() < 1.0);
    }

    // Identical numerical arguments and different placements are different
    // cache entries even when both qudits use the same schedule.
    let one = compiled.lower_placed(&argument, &[0]).unwrap();
    let two = compiled.lower_placed(&argument, &[1]).unwrap();
    assert_ne!(
        one.mlir(IrLevel::Pulse).unwrap(),
        two.mlir(IrLevel::Pulse).unwrap()
    );
}

#[test]
fn places_runtime_qudits_without_numeric_arguments() {
    let target = Target::from_json(TARGET).unwrap();
    let kernel = Kernel::new("read_runtime_qudit", &target, |builder| {
        let qudit = builder.runtime_qudit(0)?;
        let mut readout = builder.readout_line(&qudit)?;
        let wave = builder.square(NS.checked_scale(400.0)?, 0.05)?;
        builder.readout(&mut readout, wave)?;
        Ok(())
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let lowered = compiled.lower_placed(&[], &[3]).unwrap();
    assert!(matches!(&lowered.events(10).unwrap().root_events()[0].kind,
        EventKind::Timed { kind, qudit: Some(3), .. } if kind == "readout"));
}

#[test]
fn compile_resolves_named_target_calibrations() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/systems/calibration.target.json"
    ))
    .unwrap();
    let definition = Definition {
        name: "gate",
        value_types: &[],
        qudit_lines: &[DefinitionLines {
            drive: true,
            readout: false,
        }],
        coupling_lines: &[],
        measurements: 0,
        readouts: 0,
    };
    let kernel = Kernel::new("calibrated", &target, |builder| {
        let carrier = builder.qudit(0)?;
        builder.call(&definition, &[carrier], &[])?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let mut line = builder.drive_line(&carrier)?;
        let pulse = builder.square(20, amplitude.expr())?;
        builder.drive(&mut line, pulse)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let events = scheduled.events(10).unwrap();
    assert_eq!(events.root_events().len(), 2);
    assert!(matches!(&events.root_events()[0].kind, EventKind::Timed {
        kind, qudit: Some(0), duration_cycles: Some(40), ..
    } if kind == "drive"));
}

#[test]
fn timing_preserves_loop_periods_and_the_initial_segment() {
    let target = Target::from_json(TARGET).unwrap();
    let kernel = Kernel::new("rounds", &target, |kernel| {
        let carrier = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&carrier)?;
        let waveform = kernel.square(40, 0.1)?;
        kernel.repeat(0, 1000, 1, |kernel| {
            kernel.round_period(100)?;
            kernel.drive(&mut line, waveform)
        })
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    let timing = scheduled.timing().unwrap();
    assert!(timing.exact());
    assert_eq!(timing.scheduled_line_end_cycles(), 99_940);
    assert_eq!(scheduled.duration_cycles().unwrap(), 99_940);
    assert_eq!(timing.lines.len(), 1);
    assert_eq!(timing.lines[0].qudit, Some(0));
    let [rounds] = timing.loops.as_slice() else {
        panic!("expected one retained loop");
    };
    assert_eq!(rounds.trips, Some(1000));
    assert_eq!(rounds.first_start_cycles, Some(0));
    assert_eq!(rounds.period_cycles, Some(100));
    assert_eq!(rounds.repeated_period_cycles, Some(100));
    assert_eq!(rounds.held_cycles, 40);
    assert_eq!(rounds.parent, None);
    assert!(
        rounds
            .source_file
            .as_ref()
            .unwrap()
            .ends_with("compiler.rs")
    );
    assert!(rounds.source_line.is_some());

    let segments = scheduled.segments().unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].opened_by, "start");
    assert_eq!(segments[0].max_shift_cycles, Some(0));
    assert_eq!(segments[0].previous, None);
}

#[test]
fn duration_includes_rolled_motion_and_trailing_move_line_waits() {
    let mut kernel = KernelBuilder::new(1.0).unwrap();
    let qudit = kernel.qudit(0).unwrap();
    let mut line = kernel.move_line(0).unwrap();
    kernel
        .repeat(0, 1000, 1, |kernel| {
            kernel.move_qudits(
                &mut line,
                &[SiteMove {
                    qudit,
                    source: Some(0),
                    destination: 1,
                }],
                100,
            )?;
            kernel.move_qudits(
                &mut line,
                &[SiteMove {
                    qudit,
                    source: Some(1),
                    destination: 0,
                }],
                100,
            )
        })
        .unwrap();
    kernel.wait(&mut line, 40).unwrap();
    let module =
        Module::from_packed(kernel.words().unwrap(), &BuildInputs::new(1.0, 1, &[5.0e9])).unwrap();
    module.schedule(&ScheduleOptions::default()).unwrap();
    assert_eq!(module.duration_cycles().unwrap(), 200_040);
}

#[test]
fn timing_segments_accumulate_bounded_wait_shifts() {
    let target = Target::from_json(TARGET).unwrap();
    let mut delay = ClassicalFunction::new("delay", 10.0);
    delay.results = vec![ClassicalType::F64];
    let kernel = Kernel::new("variable", &target, |kernel| {
        let carrier = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&carrier)?;
        let waveform = kernel.square(40, 0.1)?;
        let mut call = kernel.submit_classical(&delay, &[])?;
        let reply = kernel.wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            unreachable!("delay has one numeric answer");
        };
        kernel.variable_wait(&mut line, cycles.clone(), 8, Some(100))?;
        kernel.drive(&mut line, waveform)?;
        kernel.variable_wait(&mut line, cycles.clone(), 10, Some(80))?;
        kernel.drive(&mut line, waveform)
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    let timing = scheduled.timing().unwrap();
    assert!(!timing.exact());
    assert_eq!(timing.reserved.len(), 1);
    assert_eq!(timing.reserved[0].function, "delay");
    assert_eq!(timing.reserved[0].calls, 1);
    assert_eq!(timing.breaks.len(), 2);
    assert_eq!(timing.breaks[0].function, "delay");
    assert_eq!(timing.breaks[0].min_duration_cycles, 8);
    assert_eq!(timing.breaks[0].max_duration_cycles, Some(100));
    assert_eq!(timing.breaks[0].held_lines, [0]);
    assert_eq!(timing.breaks[0].moved_lines, [0]);

    let segments = scheduled.segments().unwrap();
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[1].opened_by, "wait");
    assert_eq!(segments[1].previous, Some(0));
    assert_eq!(segments[1].max_shift_cycles, Some(92));
    assert_eq!(segments[2].previous, Some(1));
    assert_eq!(segments[2].max_shift_cycles, Some(162));
    assert_eq!(segments[2].start_cycles - segments[1].start_cycles, 50);
    assert_eq!(
        scheduled.latest_end_cycles().unwrap(),
        Some(scheduled.duration_cycles().unwrap() + 162),
    );
}
