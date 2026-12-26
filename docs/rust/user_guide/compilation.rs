// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BlockPolicy, CompileOptions, EventKind, Gate, IrLevel, Kernel, LoadOptions,
    LoadValue, Module, NS, Param, ReadOptions, Schedule, Scheduled, Target, compile,
    export::{ControllerProgram, ExportOptions},
    load,
    simulation::{CpuProgramOptions, SimOptions, simulate, simulate_sweep},
    system::QuantumSystem,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:lower]
    docs_snippets::region("lower"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let rabi = Kernel::new("rabi", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let envelope =
            kernel.gaussian(NS.checked_scale(20.0)?, &amplitude, NS.checked_scale(5.0)?)?;
        kernel.drive(&mut line, envelope)
    })?;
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
    let repeated = Kernel::new("repeated", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut line = kernel.drive_line(&qudit)?;
        kernel.repeat(0, 10_000, 1, |kernel| {
            kernel.block(BlockPolicy::Asap, "round", Some(2_000), |kernel| {
                let envelope = kernel.square(2_001, 0.1)?;
                kernel.drive(&mut line, envelope)
            })
        })
    })?;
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
    let two_readouts = Kernel::new("two_readouts", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let half = drive.calibration(builder, Gate::X90, [0, 1])?;
        let ro = readout.calibration(builder, [0, 1])?;
        for _ in 0..2 {
            builder.drive_calibrated(&mut drive, half)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            builder.readout_calibrated(&mut readout, ro)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        }
        Ok(())
    })?;
    let program = compile(&two_readouts, &CompileOptions::default())?.lower(&[])?;
    let shots = simulate(
        &program,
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
    let records = shots
        .records
        .as_deref()
        .ok_or("the simulation needs shot records")?;
    let mut counts = [0; 3];
    let mut ones = Vec::with_capacity(records.len());
    for row in records {
        let [first, second] = row.as_slice() else {
            return Err("a shot should hold two readouts".into());
        };
        let count = usize::from(*first == 1) + usize::from(*second == 1);
        ones.push(count);
        counts[count] += 1;
    }
    println!(
        "{} shots, {} readouts per shot",
        records.len(),
        shots.measurements.len()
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
