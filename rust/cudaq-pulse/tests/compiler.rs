// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildInputs, BuildResult, CacheInfo, ClassicalAnswer, ClassicalFunction,
    ClassicalType, CompileError, CompileOptions, Definition, DefinitionLines, ErrorKind, EventKind,
    IrLevel, LineRole, LoopMode, Module, NS, Param, ScheduleOptions, SiteMove, Target, Time,
    compile,
    export::{ControllerProgram, EventKind as ExportEvent, ExportOptions},
    kernel,
};

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");

#[test]
fn duplicate_runtime_qudits_match_python() {
    #[kernel]
    fn pair() -> BuildResult<()> {
        let first = runtime_qudit(0)?;
        let second = runtime_qudit(1)?;
        let mut lhs = drive_line(&first)?;
        let mut rhs = drive_line(&second)?;
        drive(&mut lhs, square(40, 0.1)?)?;
        drive(&mut rhs, square(40, 0.1)?)
    }

    let target = Target::from_json(TARGET).unwrap();
    let recorded = pair(&target).unwrap();
    let compiled = compile(&recorded, &CompileOptions::default()).unwrap();
    compiled.lower_placed(&[], &[1, 0]).unwrap();
    let before = compiled.cache_info();
    let error = compiled.lower_placed(&[], &[0, 0]).unwrap_err();
    assert!(matches!(
        error,
        CompileError::DuplicateCarrier {
            first: 0,
            second: 1,
            carrier: 0,
        }
    ));
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let expected = &oracle["compile_duplicate_qudit"];
    assert_eq!(expected["kind"].as_str(), Some("InvalidTypeError"));
    assert_eq!(error.kind(), ErrorKind::InvalidType);
    assert_eq!(
        error.error_code().map(|code| code.as_str()),
        expected["code"].as_str()
    );
    assert!(
        error
            .to_string()
            .contains(expected["message"].as_str().unwrap())
    );
    assert_eq!(compiled.cache_info(), before);
}

#[test]
fn compile_and_lower_reuses_a_concrete_schedule() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn rabi() -> BuildResult<()> {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(NS.checked_scale(40.0)?, amplitude.expr())?;
        drive(&mut line, waveform)
    }
    let kernel = rabi(&target).unwrap();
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
    #[kernel]
    fn duration_sweep() -> BuildResult<()> {
        let duration = Param::<i64>::new(0, "duration");
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(duration.expr(), 0.125)?;
        drive(&mut line, waveform)
    }
    let kernel = duration_sweep(&target).unwrap();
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
fn specialization_fuses_two_drives_using_the_same_square() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn adjacent_drives() -> BuildResult<()> {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let pulse = square(40, amplitude.expr())?;
        drive(&mut line, pulse)?;
        drive(&mut line, pulse)
    }
    let kernel = adjacent_drives(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    let events = scheduled.events(10).unwrap();
    assert_eq!(events.root_events().len(), 1);
    assert!(matches!(
        &events.root_events()[0].kind,
        EventKind::Timed { kind, duration_cycles: Some(80), .. } if kind == "drive"
    ));
}

#[test]
fn amplitude_specialization_preserves_a_colliding_literal() {
    use cudaq_pulse::{DEFAULT_PASSES, Pass};

    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn colliding_amplitude() -> BuildResult<()> {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let first = gaussian(40, amplitude.expr(), 10.0)?;
        let second = gaussian(40, 0.125, 10.0)?;
        drive(&mut line, first)?;
        drive(&mut line, second)
    }
    let kernel = colliding_amplitude(&target).unwrap();
    let reused = compile(&kernel, &CompileOptions::default()).unwrap();
    let mut passes = vec![Pass::Verify];
    passes.extend_from_slice(DEFAULT_PASSES);
    let full = compile(
        &kernel,
        &CompileOptions {
            passes: &passes,
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let text = |compiled: &cudaq_pulse::CompiledKernel, amplitude| {
        compiled
            .lower(&[Argument::Float(amplitude)])
            .unwrap()
            .mlir(IrLevel::Pulse)
            .unwrap()
    };
    for amplitude in [0.125, 0.25, 0.375, 0.0, -0.0, 0.125] {
        assert_eq!(text(&reused, amplitude), text(&full, amplitude));
    }
}

#[test]
fn line_allocations_reuse_out_of_order_carriers() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn drive_lines(reacquire: bool) -> BuildResult<()> {
        let high = qudit(3)?;
        let low = qudit(0)?;
        drive_line(&high)?;
        drive_line(&low)?;
        if reacquire {
            drive_line(&high)?;
            drive_line(&low)?;
        }
        Ok(())
    }
    let first = drive_lines(&target, false).unwrap();
    let repeated = drive_lines(&target, true).unwrap();
    assert_eq!(repeated.packed_words(), first.packed_words());
}

#[test]
fn specialization_cache_tracks_numeric_values_placements_and_evictions() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn cached_rabi() -> BuildResult<()> {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let carrier = runtime_qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(40, amplitude.expr())?;
        drive(&mut line, waveform)
    }
    let kernel = cached_rabi(&target).unwrap();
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
    #[kernel]
    fn excite_to_two() -> BuildResult<()> {
        let frequency = Param::<f64>::new(0, "f12_hz");
        let runtime = runtime_qudit(0)?;
        let mut output = drive_line(&runtime)?;
        let first = gaussian(NS.checked_scale(40.0)?, 0.25, NS.checked_scale(10.0)?)?;
        drive(&mut output, first)?;
        set_frequency(output.tone(), frequency.expr())?;
        let second = gaussian(NS.checked_scale(40.0)?, 0.18, NS.checked_scale(10.0)?)?;
        drive(&mut output, second)?;
        let mut input = readout_line(&runtime)?;
        sync(&mut output, &mut input)?;
        let wave = square(NS.checked_scale(400.0)?, 0.05)?;
        readout(&mut input, wave)?;
        Ok(())
    }
    let kernel = excite_to_two(&target).unwrap();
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
    #[kernel]
    fn read_runtime_qudit() -> BuildResult<()> {
        let qudit = runtime_qudit(0)?;
        let mut input = readout_line(&qudit)?;
        let wave = square(NS.checked_scale(400.0)?, 0.05)?;
        readout(&mut input, wave)?;
        Ok(())
    }
    let kernel = read_runtime_qudit(&target).unwrap();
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
    #[kernel]
    fn calibrated(definition: &Definition<'_>) -> BuildResult<()> {
        let carrier = qudit(0)?;
        call(definition, &[carrier], &[])?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let mut line = drive_line(&carrier)?;
        let pulse = square(20, amplitude.expr())?;
        drive(&mut line, pulse)
    }
    let kernel = calibrated(&target, &definition).unwrap();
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
    #[kernel]
    fn rounds() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(40, 0.1)?;
        repeat(0..1000, LoopMode::Recorded, {
            round_period(100)?;
            drive(&mut line, waveform)?;
        })
    }
    let kernel = rounds(&target).unwrap();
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
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/atom_array.json"
    ))
    .unwrap();
    #[kernel]
    fn back_and_forth() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = move_line(0)?;
        repeat(0..1000, LoopMode::Recorded, {
            move_qudits(
                &mut line,
                &[SiteMove {
                    qudit,
                    source: Some(0),
                    destination: 1,
                }],
                100,
            )?;
            move_qudits(
                &mut line,
                &[SiteMove {
                    qudit,
                    source: Some(1),
                    destination: 0,
                }],
                100,
            )?;
        })?;
        wait(&mut line, 40)
    }
    let kernel = back_and_forth(&target).unwrap();
    let module =
        Module::from_packed(kernel.packed_words(), &BuildInputs::new(1.0, 1, &[5.0e9])).unwrap();
    module.schedule(&ScheduleOptions::default()).unwrap();
    assert_eq!(module.duration_cycles().unwrap(), 200_040);
}

#[test]
fn timing_segments_accumulate_bounded_wait_shifts() {
    let target = Target::from_json(TARGET).unwrap();
    let mut delay = ClassicalFunction::new("delay", 10.0);
    delay.results = vec![ClassicalType::F64];
    #[kernel]
    fn variable(delay: &ClassicalFunction) -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(40, 0.1)?;
        let mut pending = submit_classical(delay, &[])?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            unreachable!("delay has one numeric answer");
        };
        variable_wait(&mut line, cycles.clone(), 8, Some(100))?;
        drive(&mut line, waveform)?;
        variable_wait(&mut line, cycles.clone(), 10, Some(80))?;
        drive(&mut line, waveform)
    }
    let kernel = variable(&target, &delay).unwrap();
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
