// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BlockPolicy, BuildResult, CompileOptions, EventKind, Gate, IrLevel, LoadOptions,
    LoadValue, LoopMode, Module, NS, Param, ReadOptions, Schedule, Scheduled, Target, compile,
    export::{ControllerProgram, ExportOptions},
    kernel, load,
    simulation::{CpuProgramOptions, SimOptions, simulate, simulate_sweep},
    system::QuantumSystem,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:lower]
    docs_snippets::region("lower"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    #[kernel]
    fn rabi() {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let envelope = gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
        drive(&mut line, envelope)?;
    }
    let rabi = rabi(&target)?;
    let compiled = compile(&rabi, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[Argument::Float(0.3)])?;
    print!("{}", scheduled.mlir(IrLevel::Pulse)?);
    // [/docs:lower]
    assert_eq!(scheduled.duration_cycles()?, 40);

    // [docs:cache]
    docs_snippets::region("cache"); // docs:hide
    for amplitude in [0.1, 0.2, 0.3] {
        compiled.lower(&[Argument::Float(amplitude)])?;
    }
    let stats = compiled.cache_info();
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.hits, 1);
    let pinned = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let _pinned = compile(&rabi, &pinned)?;
    // [/docs:cache]

    // [docs:duration_budget]
    docs_snippets::region("duration_budget"); // docs:hide
    #[kernel]
    fn repeated() {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        repeat(0..10_000, LoopMode::Recorded, {
            block(BlockPolicy::Asap, "round", Some(2_000), {
                drive(&mut line, square(2_001, 0.1)?)?;
            })?;
        })?;
    }
    let repeated = repeated(&target)?;
    let over_budget = compile(&repeated, &CompileOptions::default()).unwrap_err();
    assert!(over_budget.to_string().contains("2000"));
    // [/docs:duration_budget]

    // [docs:sweep]
    docs_snippets::region("sweep"); // docs:hide
    let amplitudes = [0.1, 0.2, 0.3];
    let results = simulate_sweep(
        &compiled,
        &[amplitudes.len()],
        amplitudes.map(|amplitude| [Argument::Float(amplitude)]),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[3],
                anharmonicity_hz: &[-183_995_398.735_497_47],
                t1_ns: &[29_100.0],
                t2_ns: &[35_000.0],
                thermal_populations: &[0.021],
                window_ns: Some([0.0, 20.0]),
                ..CpuProgramOptions::default()
            },
            ..SimOptions::default()
        },
    )?;
    assert_eq!(results.shape(), [3]);
    // [/docs:sweep]

    // [docs:shot_records]
    docs_snippets::region("shot_records"); // docs:hide
    type ReadoutResult = ([cudaq_pulse::Measurement; 2], cudaq_pulse::Chosen<i64>);

    #[kernel]
    fn two_readouts() -> BuildResult<ReadoutResult> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let mut acquisition = readout_line(&qudit)?;
        let half = drive_calibration(&control, Gate::X90, [0, 1])?;
        let ro = readout_calibration(&acquisition, [0, 1])?;
        drive_calibrated(&mut control, half)?;
        sync(&mut control, &mut acquisition)?;
        let first = readout_calibrated(&mut acquisition, ro)?;
        sync(&mut control, &mut acquisition)?;
        drive_calibrated(&mut control, half)?;
        sync(&mut control, &mut acquisition)?;
        let second = readout_calibrated(&mut acquisition, ro)?;
        sync(&mut control, &mut acquisition)?;
        let ones = ((if first { 1_i64 } else { 0 }) + (if second { 1_i64 } else { 0 }))?;
        Ok(([first, second], ones))
    }
    let two_readouts = two_readouts(&target)?;
    let result = two_readouts.simulate_returned(
        &CompileOptions::default(),
        &[],
        &[],
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                qudit_frequency_hz: &target.qudit_frequencies_hz()[..1],
                t1_ns: &[29_100.0],
                t2_ns: &[35_000.0],
                thermal_populations: &[0.021],
                ..Default::default()
            },
            shots_count: Some(2000),
            seed: Some(7),
            dt_ns: Some(0.05),
            ..Default::default()
        },
    )?;
    let records: Vec<_> = result.returned.iter().map(|(levels, _)| *levels).collect();
    let mut counts = [0; 3];
    let ones: Vec<_> = result.returned.iter().map(|(_, ones)| *ones).collect();
    for &count in &ones {
        counts[usize::try_from(count)?] += 1;
    }
    println!(
        "{} shots, {} readouts per shot",
        records.len(),
        result.simulation.measurements.len()
    );
    println!("first four shots: {:?}", &records[..4]);
    println!("ones in the first eight shots: {:?}", &ones[..8]);
    println!("counts for zero, one, and two ones: {counts:?}");
    // [/docs:shot_records]
    assert_eq!(records.len(), 2000);
    assert!(
        counts
            .into_iter()
            .zip([524_i64, 1002, 474])
            .all(|(rust, python)| (rust - python).abs() < 100)
    );

    // [docs:rebind]
    docs_snippets::region("rebind"); // docs:hide
    fn event_windows(program: &Scheduled) -> Result<Vec<(i64, i64)>, cudaq_pulse::Error> {
        Ok(program
            .events(100)?
            .root_events()
            .iter()
            .filter_map(|event| {
                let EventKind::Timed {
                    duration_cycles, ..
                } = event.kind
                else {
                    return None;
                };
                Some((event.start_cycles?, duration_cycles?))
            })
            .collect())
    }

    let stronger = compiled.lower(&[Argument::Float(0.35)])?;
    assert_eq!(event_windows(&stronger)?, event_windows(&scheduled)?);
    // [/docs:rebind]

    // [docs:idle_echo]
    docs_snippets::region("idle_echo"); // docs:hide
    use cudaq_pulse::{IdleReplacement, IdleWindowStatus};

    #[kernel]
    fn syndrome_with_gap(data: i64, ancilla: i64) {
        let data = qudit(data)?;
        let ancilla = qudit(ancilla)?;
        let mut d = drive_line(&data)?;
        let mut a = drive_line(&ancilla)?;
        let mut r = readout_line(&ancilla)?;
        let half = drive_calibration(&d, Gate::X90, [0, 1])?;
        let flip = drive_calibration(&a, Gate::X, [0, 1])?;
        let probe = readout_calibration(&r, [0, 1])?;
        drive_calibrated(&mut d, half)?;
        drive_calibrated(&mut a, flip)?;
        sync(&mut d, &mut a, &mut r)?;
        readout_calibrated(&mut r, probe)?;
        sync(&mut d, &mut a, &mut r)?;
        drive_calibrated(&mut d, half)?;
    }

    #[kernel]
    fn echo(carrier: i64, _window_cycles: i64) {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let flip = drive_calibration(&line, Gate::X, [0, 1])?;
        drive_calibrated(&mut line, flip)?;
    }

    let data = 0; // D1
    let ancilla = 9; // X1
    let kernel = syndrome_with_gap(&target, data, ancilla)?;
    let original = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let filled = original.replace_idle(
        &target,
        &IdleReplacement {
            threshold_cycles: NS.checked_scale(100.0)?.to_cycles(target.clock_ghz())?,
            fill: Some(&echo),
            ..Default::default()
        },
    )?;
    for window in &filled.windows {
        assert_eq!(window.status, IdleWindowStatus::Filled);
        let gap = window.interval;
        if let Some(start) = window.fill_start_cycles {
            println!(
                "qudit {}: idle from cycle {} to {}; echo at cycle {start}",
                gap.qudit, gap.start_cycles, gap.end_cycles
            );
        }
    }
    // [/docs:idle_echo]
    assert_eq!(filled.windows.len(), 1);
    assert_eq!(
        filled.schedule.duration_cycles()?,
        original.duration_cycles()?
    );
    assert_eq!(filled.schedule.duration_cycles()?, 560);
    let data_drives: Vec<_> = filled
        .schedule
        .detail()?
        .pulses
        .iter()
        .filter(|pulse| pulse.qudit == Some(data))
        .filter_map(|pulse| Some((pulse.start_cycles?, pulse.duration_cycles?)))
        .collect();
    assert_eq!(data_drives, [(0, 80), (240, 80), (480, 80)]);

    // [docs:idle_active_reset]
    docs_snippets::region("idle_active_reset"); // docs:hide
    #[kernel]
    fn reset(carrier: i64, _window_cycles: i64) {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let mut probe = readout_line(&qudit)?;
        let acquisition = readout_calibration(&probe, [0, 1])?;
        let flip = drive_calibration(&line, Gate::X, [0, 1])?;
        sync(&mut line, &mut probe)?;
        let outcome = readout_calibrated(&mut probe, acquisition)?;
        sync(&mut line, &mut probe)?;
        if outcome {
            drive_calibrated(&mut line, flip)?;
        }
    }

    #[kernel]
    fn gap_before_readout() {
        let data = qudit(0)?;
        let mut line = drive_line(&data)?;
        let mut probe = readout_line(&data)?;
        let mut busy = drive_line(&qudit(1)?)?;
        let acquisition = readout_calibration(&probe, [0, 1])?;
        drive(&mut line, square(40, 0.1)?)?;
        sync(&mut line, &mut probe, &mut busy)?;
        drive(&mut busy, square(2_000, 0.01)?)?;
        sync(&mut line, &mut probe, &mut busy)?;
        readout_calibrated(&mut probe, acquisition)?;
    }

    let base = compile(&gap_before_readout(&target)?, &pinned)?.lower(&[])?;
    let filled = base.replace_idle(
        &target,
        &IdleReplacement {
            threshold_cycles: 100,
            qudits: Some(&[0]),
            align: cudaq_pulse::IdleAlign::Start,
            fill: Some(&reset),
            ..Default::default()
        },
    )?;
    let [window] = filled.windows.as_slice() else {
        return Err("expected one active reset window".into());
    };
    let start = window
        .fill_start_cycles
        .ok_or("the active reset did not fit")?;
    let detail = filled.schedule.detail()?;
    let readouts = detail
        .pulses
        .iter()
        .filter(|pulse| pulse.kind == cudaq_pulse::PulseKind::Readout)
        .count();
    println!("idle reset starts at cycle {start}");
    println!("{readouts} readouts after filling the window");
    // [/docs:idle_active_reset]
    assert_eq!(start, 40);
    assert_eq!(readouts, 2);
    assert_eq!(filled.schedule.duration_cycles()?, base.duration_cycles()?);

    // [docs:idle_patch_rounds]
    docs_snippets::region("idle_patch_rounds"); // docs:hide
    use cudaq_pulse::IdleFill;
    use cudaq_pulse_examples::idle_patch;

    #[kernel]
    fn rounds(window: i64, enqueue: &cudaq_pulse::ClassicalFunction) -> BuildResult<()> {
        let (mut drives, mut readouts) = inline(idle_patch::patch_lines())?;
        inline(idle_patch::patch_barrier(&mut drives, &mut readouts))?;
        for _ in 0..window / idle_patch::ROUND {
            inline(idle_patch::enqueue_round(
                &mut drives,
                &mut readouts,
                enqueue,
            ))?;
        }
        Ok(())
    }

    let patch_target = idle_patch::target()?;
    let enqueue = idle_patch::enqueue_function();
    let wait = idle_patch::held_by_neighbour(&patch_target, &enqueue, 0)?;
    let base = compile(&wait, &pinned)?.lower(&[])?;
    let fill: &IdleFill<'_> = &|target, _, window| rounds(target, window, &enqueue);
    let filled = base.replace_idle(
        &patch_target,
        &IdleReplacement {
            threshold_cycles: idle_patch::ROUND,
            qudits: Some(&[0]),
            align: cudaq_pulse::IdleAlign::Start,
            fill: Some(fill),
            ..Default::default()
        },
    )?;
    let [window] = filled.windows.as_slice() else {
        return Err("expected one Surface-17 idle window".into());
    };
    assert_eq!(window.status, IdleWindowStatus::Filled);
    let gap = window.interval;
    let mut export = ExportOptions::new("ladder:18", &patch_target);
    export.schedule = Schedule::Asap;
    let controller = ControllerProgram::from_bytes(&filled.schedule.export_v2(&export)?)?;
    let requests: Vec<_> = controller
        .calls
        .iter()
        .filter_map(|call| call.submit_cycles)
        .filter(|&cycle| gap.start_cycles < cycle && cycle <= gap.end_cycles)
        .collect();
    println!(
        "Surface-17 idle from cycle {} to {}",
        gap.start_cycles, gap.end_cycles
    );
    println!("extraction requests at cycles {requests:?}");
    // [/docs:idle_patch_rounds]
    assert_eq!(requests, [3648, 5472]);
    assert_eq!(filled.schedule.duration_cycles()?, base.duration_cycles()?);

    #[kernel]
    fn idle_pair() {
        let [a, b, marker] = [qudit(0)?, qudit(1)?, qudit(2)?];
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let mut marker = drive_line(&marker)?;
        let pulse = square(40, 0.1)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)?;
        sync(&mut a, &mut b, &mut marker)?;
        drive(&mut marker, square(640, 0.1)?)?;
        sync(&mut a, &mut b, &mut marker)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)?;
    }

    let pair = compile(&idle_pair(&target)?, &CompileOptions::default())?.lower(&[])?;

    // [docs:idle_other_carrier]
    docs_snippets::region("idle_other_carrier"); // docs:hide
    #[kernel]
    fn hold(carrier: i64, window_cycles: i64) {
        let mut anchor = drive_line(&qudit(carrier)?)?;
        let mut neighbour = drive_line(&qudit(1)?)?;
        drive(&mut anchor, square(window_cycles, 0.05)?)?;
        drive(&mut neighbour, square(window_cycles, 0.2)?)?;
    }

    let held_pair = pair.replace_idle(
        &target,
        &IdleReplacement {
            threshold_cycles: 40,
            qudits: Some(&[0]),
            fill: Some(&hold),
            ..Default::default()
        },
    )?;
    // [/docs:idle_other_carrier]
    assert_eq!(held_pair.windows.len(), 1);
    assert_eq!(held_pair.windows[0].status, IdleWindowStatus::Filled);
    assert_eq!(
        held_pair.schedule.duration_cycles()?,
        pair.duration_cycles()?
    );
    let detail = held_pair.schedule.detail()?;
    for carrier in [0, 1] {
        assert!(detail.pulses.iter().any(|pulse| {
            pulse.qudit == Some(carrier)
                && pulse.start_cycles == Some(40)
                && pulse.duration_cycles == Some(640)
        }));
    }

    // [docs:idle_rules]
    docs_snippets::region("idle_rules"); // docs:hide
    #[kernel]
    fn four_echoes(carrier: i64, _window_cycles: i64) {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let flip = drive_calibration(&line, Gate::X, [0, 1])?;
        repeat(0..4, LoopMode::Expanded, {
            wait(&mut line, 40)?;
            drive_calibrated(&mut line, flip)?;
            wait(&mut line, 40)?;
        })?;
    }

    let held = [0];
    let neighbours = [1];
    let outcome = pair.replace_idle_rules(
        &target,
        &[
            IdleReplacement {
                threshold_cycles: 256,
                qudits: Some(&held),
                fill: Some(&echo),
                ..Default::default()
            },
            IdleReplacement {
                threshold_cycles: 512,
                qudits: Some(&neighbours),
                fill: Some(&four_echoes),
                ..Default::default()
            },
        ],
    )?;
    // [/docs:idle_rules]
    let windows: Vec<_> = outcome
        .windows
        .iter()
        .map(|window| (window.interval.qudit, window.status))
        .collect();
    assert_eq!(
        windows,
        [
            (held[0], IdleWindowStatus::Filled),
            (neighbours[0], IdleWindowStatus::Filled)
        ]
    );
    assert_eq!(outcome.schedule.duration_cycles()?, pair.duration_cycles()?);
    let detail = outcome.schedule.detail()?;
    for (carrier, expected) in [(held[0], 3), (neighbours[0], 6)] {
        assert_eq!(
            detail
                .pulses
                .iter()
                .filter(|pulse| pulse.qudit == Some(carrier))
                .count(),
            expected
        );
    }

    // [docs:exposure]
    docs_snippets::region("exposure"); // docs:hide
    use cudaq_pulse::exposure::CoherenceTimes;
    use cudaq_pulse_examples::surface17::{physical_system, qudit_by_label};

    #[kernel]
    fn syndrome(data: i64, ancilla: i64, rounds: i64) {
        let data = qudit(data)?;
        let ancilla = qudit(ancilla)?;
        let mut d = drive_line(&data)?;
        let mut a = drive_line(&ancilla)?;
        let mut r = readout_line(&ancilla)?;
        repeat(0..rounds, LoopMode::Recorded, {
            drive(&mut d, square(16, 0.1)?)?;
            drive(&mut a, square(16, 0.1)?)?;
            sync(&mut d, &mut a, &mut r)?;
            readout(&mut r, square(200, 0.05)?)?;
            sync(&mut d, &mut a, &mut r)?;
        })?;
    }

    let system = physical_system()?;
    let data = qudit_by_label(&system, "D1")?;
    let ancilla = qudit_by_label(&system, "X1")?;
    let kernel = syndrome(&target, data.index, ancilla.index, 1_000)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let coherence = [data, ancilla]
        .into_iter()
        .map(|qudit| {
            (
                qudit.index,
                CoherenceTimes {
                    t1_us: qudit.t1_us.as_f64().unwrap_or_default(),
                    t2_star_us: qudit.t2_star_us.as_f64().unwrap_or_default(),
                },
            )
        })
        .collect();
    println!("{}", program.exposure(&coherence)?);
    // [/docs:exposure]

    // [docs:load]
    docs_snippets::region("load"); // docs:hide
    let text = include_bytes!("compilation/round.mlir");
    let options = LoadOptions::new("round", target.clock_ghz(), 2);
    let program = load(text, &target, &[2, 0], &options)?;
    let bytes = program.export_v2(&ExportOptions::new("transmon_surface17", &target))?;
    let controller = ControllerProgram::from_bytes(&bytes)?;
    assert_eq!(controller.events.len(), 2);
    assert_eq!(event_windows(&program)?, [(0, 16), (16, 16)]);
    // [/docs:load]

    // [docs:loaded_calls]
    docs_snippets::region("loaded_calls"); // docs:hide
    let text = include_bytes!("compilation/decoder.mlir");
    let linked_target =
        Target::from_json(include_bytes!("../targets/transmon_surface17_decoder.json"))?;
    let options = LoadOptions {
        link_ids: &[(0, 0)],
        ..LoadOptions::new("main", linked_target.clock_ghz(), 2)
    };
    let program = load(text, &linked_target, &[0, 2], &options)?;
    let bytes = program.export_v2(&ExportOptions::new("transmon_surface17", &linked_target))?;
    let controller = ControllerProgram::from_bytes(&bytes)?;
    for call in &controller.calls {
        println!(
            "{} {:?} {:?}",
            call.function, call.submit_cycles, call.taken_cycles
        );
    }
    // [/docs:loaded_calls]

    // [docs:loaded_callback]
    docs_snippets::region("loaded_callback"); // docs:hide
    use cudaq_pulse::{
        ClassicalFunction, ClassicalType, Error, load_with_classical,
        simulation::{ClassicalHandler, ReadoutAssignment},
        wire::Value,
    };

    let text = include_bytes!("compilation/decide.mlir");
    let options = LoadOptions {
        link_ids: &[(0, 0)],
        ..LoadOptions::new("main", linked_target.clock_ghz(), 2)
    };
    let mut declaration = ClassicalFunction::new("decide__1", 400.0);
    declaration.args = vec![ClassicalType::Bits(1)];
    declaration.results = vec![ClassicalType::Bits(1)];
    let program = load_with_classical(text, &linked_target, &[0, 2], &options, &[declaration])?;
    let decide = |inputs: &[Value]| match inputs {
        [Value::U8(bits)] if bits.len() == 1 => Ok(inputs.to_vec()),
        _ => Err(Error::InvalidWireInput("decide expects one bit")),
    };
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 2],
                level_counts: &[2, 0, 2], // Indexed by physical carrier.
                ..Default::default()
            },
            handlers: &[ClassicalHandler {
                function: "decide__1",
                handle: &decide,
            }],
            readout_assignments: &[ReadoutAssignment {
                qudit: 0,
                probabilities: &[&[0.0, 1.0], &[0.0, 1.0]],
            }],
            ..Default::default()
        },
    )?;
    // [/docs:loaded_callback]
    assert!(!result.branches.is_empty());
    for branch in result.branches {
        assert_eq!(branch.levels, [1, 1]);
        assert_eq!(branch.calls.len(), 2);
        for (call, start_ns) in branch.calls.iter().zip([58.0, 108.0]) {
            assert_eq!(call.function, "decide__1");
            assert_eq!(call.start_ns, start_ns);
            assert_eq!(call.timing.maximum_ns, 400.0);
            assert_eq!(call.arguments, [Value::U8(vec![1])]);
            assert_eq!(call.answer, call.arguments);
            assert!(call.in_time);
        }
    }

    // [docs:loaded_values]
    docs_snippets::region("loaded_values"); // docs:hide
    let text = include_bytes!("compilation/drag.mlir");
    let (amplitude, beta) = (0.25, 0.5);
    let values = [
        ("q0.pi_amplitude", LoadValue::Float(amplitude)),
        ("q0.drag_beta", LoadValue::Float(beta)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 1)
    };
    let entry = Module::read(text, &ReadOptions::default())?.load_function(&options)?;
    let ordered = entry.loaded_arguments()?;
    let names: Vec<_> = ordered
        .iter()
        .map(|argument| argument.name.as_str())
        .collect();
    assert_eq!(names, ["q0.pi_amplitude", "q0.drag_beta"]);
    println!("{names:?} {:?}", [amplitude, beta]);
    let program = load(text, &target, &[0], &options)?;
    let recalibrated = program.rebind(&[("q0.pi_amplitude", LoadValue::Float(0.31))])?;
    assert_eq!(event_windows(&program)?, event_windows(&recalibrated)?);
    // [/docs:loaded_values]

    // [docs:loaded_width]
    docs_snippets::region("loaded_width"); // docs:hide
    let text = include_bytes!("compilation/parametric_width.mlir");
    let values = [
        ("width", LoadValue::Integer(16)),
        ("amplitude", LoadValue::Float(0.1)),
        ("gap_cycles", LoadValue::Integer(8)),
    ];
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 1)
    };
    let program = load(text, &target, &[0], &options)?;
    let longer = program.rebind(&[("width", LoadValue::Integer(40))])?;
    assert_eq!(event_windows(&program)?, [(0, 16), (16, 8), (24, 16)]);
    let longer_windows = event_windows(&longer)?;
    assert_eq!(longer_windows, [(0, 40), (40, 8), (48, 40)]);
    println!("{longer_windows:?}");
    // [/docs:loaded_width]

    // [docs:loaded_definitions]
    docs_snippets::region("loaded_definitions"); // docs:hide
    let text = include_bytes!("compilation/gate_calls.mlir");
    let x40 = include_str!("../targets/calibration_x.mlir");
    let x64 = include_str!("../targets/calibration_x64.mlir");
    let mut system = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"}))?;
    system.replace_mlir_definitions([("x".to_owned(), x40.to_owned())].into())?;
    let target = system.target()?;
    let options = LoadOptions {
        schedule: Some("asap"),
        ..LoadOptions::new("shot", target.clock_ghz(), 1)
    };
    let program = load(text, &target, &[0], &options)?;
    let swapped = program.rebind_definitions(&[("x", x64)])?;
    let before = event_windows(&program)?;
    let after = event_windows(&swapped)?;
    println!("{before:?}\n{after:?}");
    // [/docs:loaded_definitions]
    assert_eq!(before, [(0, 40), (40, 40)]);
    assert_eq!(after, [(0, 64), (64, 64)]);
    system.replace_mlir_definitions([("x".to_owned(), x64.to_owned())].into())?;
    let recalibrated = system.target()?;
    let fresh = load(text, &recalibrated, &[0], &options)?;
    let export = ExportOptions::new("transmon_surface17", &recalibrated);
    assert_eq!(swapped.export_v2(&export)?, fresh.export_v2(&export)?);
    Ok(())
}
