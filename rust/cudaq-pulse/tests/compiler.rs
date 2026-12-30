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
fn stored_calibration_gates_use_named_values_and_default_lengths()
-> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::{Expr, StoredGate, system::QuantumSystem};

    #[kernel]
    fn shot(gate: &StoredGate, values: &[(&str, Expr)]) -> BuildResult<()> {
        let q = qudit(0)?;
        call_gate(gate, &[q], values)?;
        Ok(())
    }

    let mut system = QuantumSystem::from_spec("transmon_surface17")?;
    let mut definitions = system.mlir_definitions().clone();
    definitions.insert(
        "x_wide".to_owned(),
        include_str!("../../../docs/rust/targets/calibration_x_wide.mlir").to_owned(),
    );
    system.replace_mlir_definitions(definitions)?;
    let target = system.target()?;
    let gate = system.gate("x_wide")?;
    assert_eq!(gate.to_string(), "StoredGate('x_wide')");
    assert!(matches!(
        system.gate("missing"),
        Err(cudaq_pulse::Error::NotFound(_))
    ));
    assert!(shot(&target, &gate, &[("width", 24.into())]).is_err());

    let options = CompileOptions::default();
    for (values, expected_width) in [
        (&[("amplitude", 0.2.into())][..], 40),
        (&[("width", 24.into()), ("amplitude", 0.2.into())][..], 24),
    ] {
        let program = compile(&shot(&target, &gate, values)?, &options)?.lower(&[])?;
        let drives = program
            .schedule()?
            .iter()
            .filter(|event| event.operation() == Some("drive"))
            .map(|event| event.duration_cycles())
            .collect::<Vec<_>>();
        assert_eq!(drives, [Some(expected_width)]);
    }
    Ok(())
}

#[test]
fn explicit_compiler_passes_control_pulse_fusion_like_python() {
    use cudaq_pulse::{DEFAULT_PASSES, Pass};

    #[kernel]
    fn pulse_pair() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        drive(&mut line, square(50, 0.2)?)?;
        drive(&mut line, square(50, 0.2)?)
    }

    let target = Target::from_json(TARGET).unwrap();
    let kernel = pulse_pair(&target).unwrap();
    let without_fusion = [Pass::Verify, Pass::FoldConstants, Pass::FoldPhases];
    for (passes, expected) in [
        (DEFAULT_PASSES, &[(Some(0), Some(100))][..]),
        (
            &without_fusion,
            &[(Some(0), Some(50)), (Some(50), Some(50))],
        ),
        (&[], &[(Some(0), Some(50)), (Some(50), Some(50))]),
    ] {
        let options = CompileOptions {
            passes,
            ..CompileOptions::default()
        };
        let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        let operations = program
            .schedule()
            .unwrap()
            .iter()
            .map(|event| (event.start(), event.duration_cycles()))
            .collect::<Vec<_>>();
        assert_eq!(operations, expected, "{passes:?}");
    }
}

#[test]
fn named_moves_resolve_sites_and_check_duration_rules() {
    use cudaq_pulse::{Duration, SiteKind};

    #[kernel]
    fn relocate(name: Option<&str>, destination: i64, cycles: Option<i64>) -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut movers = get_move_line(name)?;
        let duration = cycles.map(Duration::from);
        move_to(&mut movers, &[atom], &[destination], duration)?;
        move_to(&mut movers, &[atom], &[0], None)
    }

    let mut data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/neutral_atom_control_electronics.json"
    ))
    .unwrap();
    data["move_lines"] = serde_json::json!([
        {"controller": 0, "index": 0, "name": "park"},
        {"controller": 0, "index": 1, "name": "tweezers"},
    ]);
    let mut target = Target::from_json(data.to_string()).unwrap();
    target
        .set_move_sites((0..4).map(|carrier| (carrier, carrier)))
        .unwrap();
    target
        .set_move_rule(Some("tweezers"), |_, at, _| {
            Ok(if at[&0] == 0 { 13.25 } else { 1.5 })
        })
        .unwrap();

    assert!(relocate(&target, None, 4, None).is_err());
    assert!(relocate(&target, Some("missing"), 4, None).is_err());
    assert!(relocate(&target, Some("tweezers"), 1, None).is_err());
    assert!(relocate(&target, Some("tweezers"), 10, None).is_err());
    assert!(matches!(
        relocate(&target, Some("tweezers"), 4, Some(13)),
        Err(cudaq_pulse::BuildError::Native(
            cudaq_pulse::Error::ControllerLimit { .. }
        ))
    ));
    let kernel = relocate(&target, Some("tweezers"), 4, None).unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let tree = program.backend_tree().unwrap().sites;
    let moves: Vec<_> = tree
        .sites
        .iter()
        .filter_map(|site| match &site.kind {
            SiteKind::Move {
                from_sites,
                to_sites,
                ..
            } => {
                assert_eq!(tree.lines[site.line.unwrap()].carrier, Some(1));
                Some((from_sites[0], to_sites[0], site.duration_cycles))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        moves,
        [(Some(0), Some(4), Some(14)), (Some(4), Some(0), Some(2))]
    );

    #[kernel]
    fn repeated_moves(returns_to_start: bool) -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut movers = get_move_line(Some("tweezers"))?;
        repeat(0..1000, LoopMode::Recorded, {
            move_to(&mut movers, &[atom], &[4], None)?;
            if returns_to_start {
                move_to(&mut movers, &[atom], &[0], None)?;
            }
        })?;
        Ok(())
    }
    let repeated = repeated_moves(&target, true).unwrap();
    let program = compile(&repeated, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    assert_eq!(program.duration_cycles().unwrap(), 16_000);
    assert!(matches!(
        repeated_moves(&target, false),
        Err(cudaq_pulse::BuildError::InvalidInput(
            "a counted loop with checked moves must restore its starting sites and have no runtime exit"
        ))
    ));
}

#[test]
fn measured_moves_join_sites_and_check_each_reachable_path() {
    use cudaq_pulse::{Duration, SiteKind};

    #[kernel]
    fn refill(split: bool, cycles: Option<i64>) -> BuildResult<()> {
        let atom = qudit(0)?;
        let readout_atom = qudit(2)?;
        let mut mover = get_move_line(None)?;
        let mut camera = readout_line(&readout_atom)?;
        let exposure = square(400, 0.1)?;
        let result = readout(&mut camera, exposure)?;
        sync(&mut camera, &mut mover)?;
        if result {
            move_to(&mut mover, &[atom], &[16], None)?;
        }
        if split {
            if result {
                move_to(&mut mover, &[atom], &[20], cycles.map(Duration::from))?;
            } else {
                let refill_site = 20;
                move_to(
                    &mut mover,
                    &[atom],
                    &[refill_site],
                    cycles.map(Duration::from),
                )?;
            }
        } else {
            move_to(&mut mover, &[atom], &[20], cycles.map(Duration::from))?;
        }
        move_to(&mut mover, &[atom], &[16], None)
    }

    // Matches the sites and timing rule in Python's tests/test_moves.py.
    let mut data: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/neutral_atom_control_electronics.json"
    ))
    .unwrap();
    let sites: Vec<_> = [0.0, 40.0]
        .into_iter()
        .flat_map(|y| (0..16).map(move |i| [6.0 * f64::from(i), y]))
        .collect();
    data["sites"] = serde_json::json!(sites);
    let mut target = Target::from_json(data.to_string()).unwrap();
    target
        .set_move_sites((0..4).map(|index| (index, index)))
        .unwrap();
    target
        .set_move_rule(None, |positions, at, moving| {
            let source = &positions[at[&0] as usize];
            let end = &positions[moving[&0] as usize];
            Ok(1_000.0 * (source[0] - end[0]).hypot(source[1] - end[1]))
        })
        .unwrap();

    assert!(matches!(
        refill(&target, false, Some(30_000)),
        Err(cudaq_pulse::BuildError::Native(
            cudaq_pulse::Error::ControllerLimit { .. }
        ))
    ));
    for (split, expected) in [
        (
            false,
            vec![
                (Some(0), 16, 40_000),
                (None, 20, 46_648),
                (Some(20), 16, 24_000),
            ],
        ),
        (
            true,
            vec![
                (Some(0), 16, 40_000),
                (Some(16), 20, 24_000),
                (Some(0), 20, 46_648),
                (Some(20), 16, 24_000),
            ],
        ),
    ] {
        let kernel = refill(&target, split, None).unwrap();
        let program = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let moves: Vec<_> = program
            .backend_tree()
            .unwrap()
            .sites
            .sites
            .into_iter()
            .filter_map(|site| {
                if let SiteKind::Move {
                    from_sites,
                    to_sites,
                    ..
                } = site.kind
                {
                    Some((
                        from_sites[0],
                        to_sites[0].unwrap(),
                        site.duration_cycles.unwrap(),
                    ))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(moves, expected);
    }
}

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
    let placed = compiled.lower_placed(&[], &[1, 0]).unwrap();
    assert_eq!(placed.carriers(), &[1, 0]);
    let other = compiled.lower_placed(&[], &[3, 2]).unwrap();
    assert_eq!(other.carriers(), &[3, 2]);
    let cached = compiled.lower_placed(&[], &[1, 0]).unwrap();
    assert_eq!(cached.carriers(), &[1, 0]);
    compiled.cache_clear();
    assert_eq!(placed.carriers(), &[1, 0]);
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
fn scheduled_qudits_follow_line_use_and_allocation_fallback() {
    #[kernel]
    fn membership(with_lines: bool) -> BuildResult<()> {
        let _unused_slot = runtime_qudit(0)?;
        let slot = runtime_qudit(1)?;
        let _unused_qudit = qudit(8)?;
        let fixed = qudit(2)?;
        if with_lines {
            let mut fixed_line = drive_line(&fixed)?;
            let mut slot_line = drive_line(&slot)?;
            let shape = square(40, 0.1)?;
            drive(&mut fixed_line, shape)?;
            drive(&mut slot_line, shape)?;
        }
        Ok(())
    }

    let target = Target::from_json(TARGET).unwrap();
    for (with_lines, expected) in [(true, &[0, 2][..]), (false, &[0, 2, 3, 8][..])] {
        let kernel = membership(&target, with_lines).unwrap();
        let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
        let scheduled = compiled.lower_placed(&[], &[3, 0]).unwrap();
        assert_eq!(scheduled.carriers(), &[3, 0]);
        assert_eq!(scheduled.qudits(), expected);
    }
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
    assert_eq!(compiled.compile_timings().schedule_ms(), 0.0);
    assert!(compiled.quantum_system_name().is_empty());
    assert_eq!(compiled.parameters()[0].name.as_ref(), "amplitude");
    assert!(!compiled.mlir().unwrap().is_empty());
    assert_eq!(
        compiled.mlir_at(IrLevel::Pulse).unwrap(),
        compiled.mlir().unwrap()
    );
    for level in [IrLevel::Qop, IrLevel::Cudm, IrLevel::Llvm] {
        let error = compiled.mlir_at(level).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidValue);
        assert!(error.to_string().contains("float parameters"), "{error}");
    }
    assert!(matches!(
        compiled.lower(&[]),
        Err(CompileError::ArgumentCount { .. })
    ));
    assert!(matches!(
        compiled.lower(&[Argument::Integer(1)]),
        Err(CompileError::ArgumentType { .. })
    ));
    let cache_before = compiled.cache_info();
    let nan = compiled.lower(&[Argument::Float(f64::NAN)]).unwrap_err();
    assert_eq!(nan.kind(), ErrorKind::InvalidValue);
    assert_eq!(
        nan.to_string(),
        "kernel argument \"amplitude\" is NaN; a float argument must be a number"
    );
    assert_eq!(compiled.cache_info(), cache_before);

    let first = compiled.lower(&[Argument::Float(0.125)]).unwrap();
    assert!(first.carriers().is_empty());
    assert!(!first.rescheduled());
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
fn default_passes_and_compiled_ir_levels_match_the_lowered_program() {
    use cudaq_pulse::DEFAULT_PASSES;

    #[kernel]
    fn one_drive() {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        drive(&mut line, square(32, 0.15)?)?;
    }

    let pass_names = DEFAULT_PASSES
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    assert_eq!(
        pass_names,
        [
            "verify",
            "fold_constants",
            "remove_unused",
            "fold_phases",
            "fuse_pulses"
        ]
    );
    assert_eq!(CompileOptions::default().passes, DEFAULT_PASSES);

    let target = Target::from_json(TARGET).unwrap();
    let compiled = compile(&one_drive(&target).unwrap(), &CompileOptions::default()).unwrap();
    let call = compiled.lower(&[]).unwrap();
    for level in [IrLevel::Pulse, IrLevel::Qop, IrLevel::Cudm, IrLevel::Llvm] {
        assert_eq!(
            compiled.mlir_at(level).unwrap(),
            call.mlir(level).unwrap(),
            "{level}"
        );
    }
}

#[test]
fn compile_timings_capture_each_concrete_stage_and_survive_lowering() {
    use cudaq_pulse::system::QuantumSystem;
    #[kernel]
    fn recorded() {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        drive(&mut line, square(32, 0.1)?)?;
    }

    let registered = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let inline = QuantumSystem::from_dict(&serde_json::json!({
        "name": "timed-inline",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [{"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2.5e8, "t1_us": 0.0, "t2_star_us": 0.0}],
    })).unwrap();
    for system in [registered, inline] {
        let target = system.target().unwrap();
        let program = compile(&recorded(&target).unwrap(), &CompileOptions::default()).unwrap();
        let timings = program.compile_timings();
        let stages = [
            timings.trace_ms(),
            timings.ffi_ms(),
            timings.passes_ms(),
            timings.schedule_ms(),
        ];
        assert!(stages.iter().all(|stage| stage.is_finite() && *stage > 0.0));
        let sum = stages.into_iter().sum::<f64>();
        assert!((timings.total_ms() - sum).abs() < 1e-9);
        let call = program.lower(&[]).unwrap();
        assert_eq!(call.compile_timings(), timings);
        assert_eq!(program.quantum_system_name(), system.name());
        assert_eq!(call.quantum_system_name(), system.name());
        assert_eq!(call.compile_report(), program.compile_report());
        assert_eq!(call.compile_report().counts.op_count, 3);
    }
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
fn rebind_compiled_values_matches_fresh_lowering() {
    use cudaq_pulse::LoadValue;

    #[kernel]
    fn echo() -> BuildResult<()> {
        let delay = Param::<i64>::new(0, "delay");
        let amplitude = Param::<f64>::new(1, "amplitude");
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(40, amplitude.expr())?;
        drive(&mut line, waveform)?;
        wait(&mut line, delay.expr())?;
        drive(&mut line, waveform)
    }

    let target = Target::from_json(TARGET).unwrap();
    let kernel = echo(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let original = compiled
        .lower(&[Argument::Integer(20), Argument::Float(0.25)])
        .unwrap();
    let stronger = original
        .rebind(&[("amplitude", LoadValue::Float(0.3))])
        .unwrap();
    let export = ExportOptions::new("transmon_surface17", &target);
    assert_eq!(stronger.events(10).unwrap(), original.events(10).unwrap());
    assert_ne!(
        stronger.export_v2(&export).unwrap(),
        original.export_v2(&export).unwrap()
    );
    let longer = compiled
        .lower(&[Argument::Integer(30), Argument::Float(0.3)])
        .unwrap();
    let before = compiled.cache_info().hits;
    let rebound = stronger
        .rebind(&[("delay", LoadValue::Integer(30))])
        .unwrap();
    assert_eq!(compiled.cache_info().hits, before + 1);
    assert_eq!(
        rebound.export_v2(&export).unwrap(),
        longer.export_v2(&export).unwrap()
    );
    assert_eq!(original.duration_cycles().unwrap(), 100);
    assert_eq!(rebound.duration_cycles().unwrap(), 110);

    drop(compiled);
    assert_eq!(
        rebound
            .rebind(&[("delay", LoadValue::Integer(20))])
            .unwrap()
            .export_v2(&export)
            .unwrap(),
        stronger.export_v2(&export).unwrap()
    );
    for (values, kind) in [
        (
            vec![("missing", LoadValue::Float(1.0))],
            ErrorKind::InvalidValue,
        ),
        (
            vec![("amplitude", LoadValue::Float(f64::INFINITY))],
            ErrorKind::InvalidValue,
        ),
        (
            vec![("delay", LoadValue::Float(20.0))],
            ErrorKind::InvalidType,
        ),
    ] {
        assert_eq!(original.rebind(&values).unwrap_err().kind(), kind);
    }
}

#[test]
fn generic_bind_retains_runtime_carriers_and_argument_order() {
    use cudaq_pulse::LoadValue;

    #[kernel]
    fn drive_with_duration() -> BuildResult<()> {
        let length = Param::<i64>::new(0, "length");
        let amplitude = Param::<f64>::new(1, "amplitude");
        let qudit = runtime_qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let waveform = square(length.expr(), amplitude.expr())?;
        drive(&mut line, waveform)
    }

    let target = Target::from_json(TARGET).unwrap();
    let kernel = drive_with_duration(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let original = compiled
        .lower_placed(&[Argument::Integer(20), Argument::Float(0.125)], &[3])
        .unwrap();
    let fresh = compiled
        .lower_placed(&[Argument::Integer(32), Argument::Float(0.25)], &[3])
        .unwrap();
    let generic = original.generic();
    assert_eq!(generic.parameters(), ["length", "amplitude"]);
    assert_eq!(generic.mlir().unwrap(), compiled.mlir().unwrap());
    drop(compiled);
    let rebound = generic
        .bind(&[LoadValue::Integer(32), LoadValue::Float(0.25)])
        .unwrap();
    assert_eq!(rebound.carriers(), [3]);
    assert_eq!(rebound.generic().parameters(), generic.parameters());
    assert_eq!(
        rebound.mlir(IrLevel::Pulse).unwrap(),
        fresh.mlir(IrLevel::Pulse).unwrap()
    );
    assert_eq!(original.duration_cycles().unwrap(), 20);
    assert_eq!(rebound.duration_cycles().unwrap(), 32);
    assert_eq!(
        original.bind(&[]).unwrap().mlir(IrLevel::Pulse).unwrap(),
        original.mlir(IrLevel::Pulse).unwrap()
    );
    assert_eq!(
        original.bind(&[LoadValue::Float(0.25)]).unwrap_err().kind(),
        ErrorKind::InvalidType
    );
    assert_eq!(
        generic.bind(&[]).unwrap_err().kind(),
        ErrorKind::InvalidType
    );
    assert_eq!(
        generic
            .bind(&[LoadValue::Integer(32), LoadValue::Float(f64::NAN)])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidValue
    );
    assert!(
        original
            .rebind(&[("amplitude", LoadValue::Float(0.25))])
            .is_err()
    );
}

#[test]
fn scheduled_state_and_wait_requirements_match_python() -> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::{LoadValue, NumericType};
    use serde_json::{Value, json};

    #[kernel]
    fn width() -> BuildResult<()> {
        let length = Param::<f64>::new(0, "length");
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let cycles = (length.expr() * 2.0).cast(NumericType::I64);
        drive(&mut line, square(cycles, 0.2)?)
    }

    #[kernel]
    fn sigma() -> BuildResult<()> {
        let shape = Param::<f64>::new(0, "shape");
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, gaussian(32, 0.2, shape.expr() * 2.0)?)
    }

    #[kernel]
    fn bounded() -> BuildResult<()> {
        let length = Param::<f64>::new(0, "length");
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        variable_wait(&mut line, length.expr() * 2.0, 4, Some(8))?;
        drive(&mut line, square(32, 0.2)?)
    }

    #[kernel]
    fn fixed() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, square(32, 0.2)?)
    }

    let target = Target::from_json(TARGET)?;
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/scheduled_metadata.json"
    ))?;
    for (name, kernel, arguments) in [
        ("width", width(&target)?, &[Argument::Float(16.0)][..]),
        ("sigma", sigma(&target)?, &[Argument::Float(4.0)][..]),
        ("bounded", bounded(&target)?, &[Argument::Float(3.0)][..]),
        ("fixed", fixed(&target)?, &[][..]),
    ] {
        let program = compile(&kernel, &CompileOptions::default())?.lower(arguments)?;
        let generic = program.generic();
        assert_eq!(program.waits(), generic.waits(), "{name}");
        let waits = generic
            .waits()
            .map(|checks| json!({"durations": checks.durations, "sigmas": checks.sigmas}));
        let rejects_negative_binding =
            !arguments.is_empty() && generic.bind(&[LoadValue::Float(-1.0)]).is_err();
        assert_eq!(
            json!({
                "call_scheduled": program.scheduled()?,
                "generic_scheduled": generic.scheduled()?,
                "waits": waits,
                "rejects_negative_binding": rejects_negative_binding,
            }),
            expected["compiled"][name],
            "{name}",
        );
        assert!(program.duration_cycles()? >= 32, "{name}");
    }
    Ok(())
}

#[test]
fn retained_call_duration_is_optional_until_placed() -> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::{Error, ReadOptions};
    use serde_json::{Value, json};

    let module = Module::read(
        include_bytes!("../../../tests/parity/fixtures/retained_call_timing.mlir"),
        &ReadOptions::default(),
    )?;
    assert!(matches!(
        module.events(-1)?.root_events()[0].kind,
        EventKind::Call { .. }
    ));
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/scheduled_metadata.json"
    ))?;
    let expected = &expected["retained_call"];
    let before = module.scheduled_duration_cycles()?;
    assert!(matches!(module.duration_cycles(), Err(Error::Native(_))));
    assert_eq!(json!(before), expected["before"]);

    let placed = Module::read(
        expected["mlir"].as_str().unwrap().as_bytes(),
        &ReadOptions::default(),
    )?;
    assert!(matches!(
        placed.events(-1)?.root_events()[0].kind,
        EventKind::Call { .. }
    ));
    let after = placed.scheduled_duration_cycles()?;
    assert_eq!(json!(after), expected["after"]);
    assert_eq!(after, Some(placed.duration_cycles()?));
    Ok(())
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
fn round_period_accepts_cycles_and_physical_time() -> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::Duration;
    use serde_json::{Value, json};

    #[kernel]
    fn rounds(period: &Duration) -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = drive_line(&carrier)?;
        repeat(0..100, LoopMode::Recorded, {
            round_period((*period).clone())?;
            drive(&mut line, square(40, 0.1)?)?;
        })
    }

    let reference: Value =
        serde_json::from_str(include_str!("../../../tests/parity/timing_fields.json"))?;
    let expected = &reference["fixed loop"]["timing"];
    let target = Target::from_json(TARGET)?;
    assert_eq!(target.clock_ghz(), 2.0);
    for period in [
        Duration::Cycles(100),
        Duration::Time(NS.checked_scale(50.0)?),
    ] {
        let scheduled =
            compile(&rounds(&target, &period)?, &CompileOptions::default())?.lower(&[])?;
        let timing = scheduled.timing()?;
        let loops = timing
            .loops
            .iter()
            .map(|row| {
                json!({
                    "trips": row.trips,
                    "period_cycles": row.period_cycles,
                    "held_cycles": row.held_cycles,
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(json!(loops), expected["loops"]);
        assert_eq!(json!([scheduled.duration_cycles()?]), expected["ends"]);
    }
    Ok(())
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

#[test]
fn timing_breaks_report_authored_wait_locations() {
    use cudaq_pulse::{LoadOptions, LoadValue, load};

    #[kernel]
    fn waits(delay: &ClassicalFunction) -> BuildResult<()> {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let carrier = runtime_qudit(0)?;
        let mut line = drive_line(&carrier)?;
        let waveform = square(40, amplitude.expr())?;
        let mut pending = submit_classical(delay, &[])?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            unreachable!("delay has one numeric answer");
        };
        for _ in [(), ()] {
            variable_wait(&mut line, cycles.clone(), 8, Some(100))?; // repeated wait site
            drive(&mut line, waveform)?;
        }
        variable_wait(&mut line, cycles.clone(), 8, Some(100))?; // separate wait site
        drive(&mut line, waveform)
    }

    let target = Target::from_json(TARGET).unwrap();
    let mut delay = ClassicalFunction::new("delay", 10.0);
    delay.results = vec![ClassicalType::F64];
    let kernel = waits(&target, &delay).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let program = compiled
        .lower_placed(&[Argument::Float(0.1)], &[0])
        .unwrap();
    let timing = program.timing().unwrap();
    let [repeated, separate] = timing.breaks.as_slice() else {
        panic!("expected two authored wait sites: {:?}", timing.breaks);
    };
    for (point, marker, trips) in [
        (repeated, "// repeated wait site", 2),
        (separate, "// separate wait site", 1),
    ] {
        let line = include_str!("compiler.rs")
            .lines()
            .position(|source| source.ends_with(marker))
            .unwrap();
        assert_eq!(point.trips, trips);
        assert_eq!(point.source_file(&program), Some(file!()));
        assert_eq!(
            point.source_line(&program),
            Some(u32::try_from(line + 1).unwrap())
        );
        let display = point.display_in(&program).to_string();
        assert!(display.contains(file!()), "{display}");
        assert!(
            display.contains(&format!("source_line={},", line + 1)),
            "{display}"
        );
    }

    let options = LoadOptions {
        schedule: Some("alap"),
        values: &[("amplitude", LoadValue::Float(0.1))],
        link_ids: &[(0, 0)],
        ..LoadOptions::new("main", target.clock_ghz(), 1)
    };
    let mlir = compiled.mlir().unwrap();
    let loaded = load(mlir.as_bytes(), &target, &[0], &options).unwrap();
    let loaded_timing = loaded.timing().unwrap();
    assert_eq!(loaded_timing.breaks.len(), 2);
    for point in &loaded_timing.breaks {
        assert_eq!(point.source_file(&loaded), None);
        assert_eq!(point.source_line(&loaded), None);
        assert_eq!(point.display_in(&loaded).to_string(), point.to_string());
    }
}

#[test]
fn classical_report_keeps_long_unrelated_loops_rolled() {
    use cudaq_pulse::export::ControllerCall;

    #[kernel]
    fn feedback(decide: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut drive_line = drive_line(&qudit)?;
        let mut readout_line = readout_line(&qudit)?;
        let waveform = square(40, 0.1)?;
        for _ in 0..20_000 {
            drive(&mut drive_line, waveform)?;
        }
        sync(&mut drive_line, &mut readout_line)?;
        let measurement = readout(&mut readout_line, waveform)?;
        let mut pending = submit_classical(
            decide,
            &[cudaq_pulse::ClassicalArgument::Measurements(&[measurement])],
        )?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Number(amplitude)] = reply.answers.as_slice() else {
            unreachable!("decide returns one numeric answer");
        };
        drive(&mut drive_line, square(40, amplitude.clone())?)
    }
    let target = Target::from_json(TARGET).unwrap();
    let mut decide = ClassicalFunction::new("decide", 10.0);
    decide.args = vec![ClassicalType::Bits(1)];
    decide.results = vec![ClassicalType::F64];
    let kernel = feedback(&target, &decide).unwrap();
    let schedule = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    assert!(schedule.events(-1).unwrap().root_events().len() < 20);
    let report = schedule.classical_report().unwrap();
    let [entry] = report.as_slice() else {
        panic!("expected one call outside the loop");
    };
    let export = ExportOptions::new("transmon_surface17", &target);
    let artifact: serde_json::Value =
        serde_json::from_slice(&schedule.export_emulator(&export, None).unwrap()).unwrap();
    let expected: ControllerCall = serde_json::from_value(artifact["calls"][0].clone()).unwrap();
    assert_eq!(entry.call, expected);
    assert_eq!(entry.dispatch_key, decide.dispatch_key().unwrap());
}
