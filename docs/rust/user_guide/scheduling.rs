// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BlockPolicy, BuildResult, CompileError, CompileOptions, Error, EventKind, Gate,
    IrLevel, Kernel, NS, Param, Schedule, Scheduled, Target, Time, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
    system::QuantumSystem,
};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

// [docs:prepare]
#[kernel]
fn prepare_and_reset(long_duration: &Time, long_sigma: &Time) -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let c = qudit(2)?;
    let mut drive_a = drive_line(&a)?;
    let mut drive_b = drive_line(&b)?;
    let mut drive_c = drive_line(&c)?;
    let mut readout_c = readout_line(&c)?;
    let flip_a = drive_calibration(&drive_a, Gate::X, [0, 1])?;
    let flip_b = drive_calibration(&drive_b, Gate::X, [0, 1])?;
    let flip_c = drive_calibration(&drive_c, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&readout_c, [0, 1])?;
    let amplitude = Param::<f64>::new(0, "long_amplitude");

    drive_calibrated(&mut drive_a, flip_a)?;
    drive_calibrated(&mut drive_b, flip_b)?;
    drive_calibrated(&mut drive_b, flip_b)?;
    drive(
        &mut drive_c,
        gaussian(long_duration.clone(), &amplitude, long_sigma.clone())?,
    )?;

    sync(&mut drive_a, &mut drive_b, &mut drive_c, &mut readout_c)?;
    let outcome = readout_calibrated(&mut readout_c, measurement)?;
    sync(&mut drive_c, &mut readout_c)?;
    if outcome {
        drive_calibrated(&mut drive_c, flip_c)?;
    }
    Ok(())
}
// [/docs:prepare]

// [docs:excite_and_hold]
#[kernel]
fn excite_and_hold(hold: Time) -> BuildResult<()> {
    let busy = qudit(0)?;
    let held = qudit(1)?;
    let mut drive_busy = drive_line(&busy)?;
    let mut drive_held = drive_line(&held)?;
    let mut readout_held = readout_line(&held)?;
    let flip_busy = drive_calibration(&drive_busy, Gate::X, [0, 1])?;
    let flip_held = drive_calibration(&drive_held, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&readout_held, [0, 1])?;

    drive_calibrated(&mut drive_busy, flip_busy)?;
    wait(&mut drive_busy, hold)?;
    drive_calibrated(&mut drive_busy, flip_busy)?;
    drive_calibrated(&mut drive_held, flip_held)?;
    sync(&mut drive_busy, &mut drive_held, &mut readout_held)?;
    readout_calibrated(&mut readout_held, measurement)?;
    Ok(())
}
// [/docs:excite_and_hold]

fn main() -> AnyResult<()> {
    docs_snippets::region("prepare"); // docs:hide

    // [docs:unlimited]
    docs_snippets::region("unlimited"); // docs:hide
    fn lower(
        kernel: &Kernel<'_>,
        schedule: Schedule,
        arguments: &[Argument],
    ) -> Result<Scheduled, CompileError> {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        compile(kernel, &options)?.lower(arguments)
    }

    fn starts(program: &Scheduled, line: i64) -> Result<Vec<i64>, cudaq_pulse::Error> {
        Ok(program
            .events(100)?
            .root_events()
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::Timed {
                    line: event_line, ..
                } if *event_line == line => event.start_cycles,
                _ => None,
            })
            .collect())
    }

    let target = Target::from_json(include_bytes!("../targets/transmon_surface17.json"))?;
    let duration = NS.checked_scale(120.0)?;
    let sigma = NS.checked_scale(30.0)?;
    let arguments = [Argument::Float(0.1)];

    let prepare = prepare_and_reset(&target, &duration, &sigma)?;
    let unrestricted = [Schedule::Asap, Schedule::Alap];
    let constrained = [Schedule::Rcp, Schedule::AlapRcp];
    let compare = |kernel: &Kernel<'_>, policies: &[Schedule]| -> AnyResult<()> {
        println!("policy    length  D1 drive  D2 drive  D3 drive   D3 readout");
        for &policy in policies {
            let program = lower(kernel, policy, &arguments)?;
            let format_starts = |line| -> Result<String, cudaq_pulse::Error> {
                Ok(starts(&program, line)?
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", "))
            };
            println!(
                "{:9} {:>3.0} ns  {:8}  {:8}  {:9}  {}",
                policy.as_str(),
                program.duration()?.as_nanoseconds(),
                format_starts(0)?,
                format_starts(1)?,
                format_starts(2)?,
                format_starts(3)?,
            );
        }
        Ok(())
    };
    compare(&prepare, &unrestricted)?;
    // [/docs:unlimited]

    // [docs:lanes]
    docs_snippets::region("lanes"); // docs:hide
    let two_lanes = Target::from_json(include_bytes!(
        "../targets/scheduling_transmons_two_lanes.json"
    ))?;
    compare(
        &prepare_and_reset(&two_lanes, &duration, &sigma)?,
        &constrained,
    )?;
    // [/docs:lanes]

    // [docs:feedback]
    docs_snippets::region("feedback"); // docs:hide
    let feedback = Target::from_json(include_bytes!(
        "../targets/scheduling_transmons_feedback.json"
    ))?;
    compare(
        &prepare_and_reset(&feedback, &duration, &sigma)?,
        &constrained,
    )?;
    // [/docs:feedback]

    docs_snippets::region("excite_and_hold"); // docs:hide
    // [docs:excited_idle]
    docs_snippets::region("excited_idle"); // docs:hide
    let hold = excite_and_hold(&target, NS.checked_scale(1000.0)?)?;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 1],
            level_counts: &[2, 2],
            anharmonicity_hz: &[-184.0e6, -184.0e6],
            t1_ns: &[29_100.0, 33_000.0],
            t2_ns: &[35_000.0, 13_500.0],
            thermal_populations: &[0.021, 0.007],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    for policy in unrestricted {
        let program = lower(&hold, policy, &[])?;
        let flip_start = starts(&program, 1)?[0];
        let readout_start = starts(&program, 2)?[0];
        let flip_cycles = 80;
        let delay = readout_start - flip_start - flip_cycles;
        let result = simulate(&program, &options)?;
        let reads_one: f64 = result
            .branches
            .iter()
            .filter(|branch| branch.levels == [1])
            .map(|branch| branch.probability)
            .sum();
        println!(
            "{}: D2 flipped at cycle {flip_start}, read out {delay} cycles later, reads 1 with probability {reads_one:.3}",
            policy.as_str()
        );
    }
    // [/docs:excited_idle]

    // [docs:six_drives]
    docs_snippets::region("six_drives"); // docs:hide
    #[kernel]
    fn flip_all() -> BuildResult<()> {
        for id in 0..6 {
            let qudit = qudit(id)?;
            let mut line = drive_line(&qudit)?;
            let flip = drive_calibration(&line, Gate::X, [0, 1])?;
            drive_calibrated(&mut line, flip)?;
        }
        Ok(())
    }

    for (target, policy) in [(&target, Schedule::Alap), (&two_lanes, Schedule::Rcp)] {
        let kernel = flip_all(target)?;
        let program = lower(&kernel, policy, &[])?;
        let events = program.events(100)?;
        let pulse_starts: Vec<_> = events
            .root_events()
            .iter()
            .filter_map(|event| event.start_cycles)
            .collect();
        println!(
            "{}: {:.0} ns, starts {pulse_starts:?}",
            policy.as_str(),
            program.duration()?.as_nanoseconds()
        );
    }
    // [/docs:six_drives]

    // [docs:fixed_period]
    docs_snippets::region("fixed_period"); // docs:hide
    #[kernel]
    fn held() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut drive_a = drive_line(&a)?;
        let mut drive_b = drive_line(&b)?;
        for _ in 0..3 {
            round_period(72)?;
            drive(&mut drive_a, square(40, 0.25)?)?;
            drive(&mut drive_b, square(16, 0.1)?)?;
        }
        drive(&mut drive_a, square(40, 0.25)?)?;
        drive(&mut drive_b, square(16, 0.1)?)
    }

    let held = held(&target)?;
    for policy in unrestricted {
        let program = lower(&held, policy, &[])?;
        let events = program.events(100)?;
        let starts: Vec<_> = events
            .root_events()
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::Timed { line, .. } => Some((*line, event.start_cycles?)),
                _ => None,
            })
            .collect();
        println!("{} {starts:?}", policy.as_str());
    }
    // [/docs:fixed_period]
    let program = lower(&held, Schedule::Alap, &[])?;

    // [docs:period_mlir]
    docs_snippets::region("period_mlir"); // docs:hide
    let ir = program.mlir(IrLevel::Pulse)?;
    let for_line = ir.lines().find(|line| line.contains("scf.for")).unwrap();
    let period = ir
        .lines()
        .find(|line| line.contains("{pulse.period_cycles"))
        .unwrap();
    println!("{}", for_line.trim().split(" iter_args").next().unwrap());
    println!("{}", period.trim());
    // [/docs:period_mlir]

    // [docs:period_view]
    docs_snippets::region("period_view"); // docs:hide
    let timing = program.timing()?;
    let round = &timing.loops[0];
    println!(
        "{} {} {}",
        round.trips.unwrap(),
        round.period_cycles.unwrap(),
        round.held_cycles
    );
    // [/docs:period_view]

    // [docs:schedule_usage]
    docs_snippets::region("schedule_usage"); // docs:hide
    #[kernel]
    fn three() -> BuildResult<()> {
        let mut a = drive_line(&qudit(0)?)?;
        let mut b = drive_line(&qudit(1)?)?;
        let mut c = drive_line(&qudit(2)?)?;
        let x = drive_calibration(&a, Gate::X, [0, 1])?;
        drive_calibrated(&mut a, x)?;
        let x = drive_calibration(&b, Gate::X, [0, 1])?;
        drive_calibrated(&mut b, x)?;
        let x = drive_calibration(&c, Gate::X, [0, 1])?;
        drive_calibrated(&mut c, x)?;
        drive_calibrated(&mut c, x)?;
        sync(&mut a, &mut b, &mut c)
    }

    let policies = [
        (Schedule::Asap, &target),
        (Schedule::Alap, &target),
        (Schedule::Rcp, &two_lanes),
        (Schedule::AlapRcp, &two_lanes),
    ];
    let mut rows = Vec::new();
    for (policy, target) in policies {
        let program = lower(&three(target)?, policy, &[])?;
        rows.push(program.flat_usage()?);
    }
    let rcp = &rows[2];
    println!(
        "{} cycles at {} GHz, {} pulses",
        rcp.duration_cycles, rcp.clock_ghz, rcp.pulses
    );
    println!(
        "drive peak {} of {}, readout peak {}",
        rcp.drive.peak,
        rcp.drive.most.unwrap(),
        rcp.readout.peak
    );
    println!("line qudit pulses busy_cycles idle_cycles tones waveform_samples");
    for line in &rcp.lines {
        println!(
            "{} {} {} {} {} {} {}",
            line.line,
            line.qudit,
            line.pulses,
            line.busy_cycles,
            line.idle_cycles,
            line.tones,
            line.waveform_samples
        );
    }
    // [/docs:schedule_usage]

    // [docs:schedule_usage_compare]
    docs_snippets::region("schedule_usage_compare"); // docs:hide
    for ((policy, _), row) in policies.iter().zip(&rows) {
        println!(
            "{} {} {} ({} violations)",
            policy.as_str(),
            row.duration_cycles,
            row.drive.peak,
            row.violation_count()
        );
    }
    for (asap, rcp) in rows[0].lines.iter().zip(&rows[2].lines) {
        println!(
            "line {} idle cycles {} -> {}",
            asap.line, asap.idle_cycles, rcp.idle_cycles
        );
    }
    // [/docs:schedule_usage_compare]

    // [docs:schedule_usage_refused]
    docs_snippets::region("schedule_usage_refused"); // docs:hide
    let mut small: serde_json::Value = serde_json::from_str(&feedback.canonical_json())?;
    small["control_system"]["controllers"][0]["limits"]["max_pulses"] = 3.into();
    let small = Target::from_json(small.to_string())?;
    let kernel = three(&small)?;
    let inspection = CompileOptions {
        schedule: Schedule::Asap,
        check_program_limits: false,
        ..Default::default()
    };
    let report = compile(&kernel, &inspection)?.lower(&[])?.flat_usage()?;
    println!("{} {}", report.duration_cycles, report.violation_count());
    for diagnostic in &report.controller_violations {
        println!("{diagnostic}");
    }
    if let (Some(bound), Some(cycle)) = (report.drive.most, report.drive.first_violation_cycle) {
        println!(
            "control system: {} drives at once, limit {bound}, first exceeded at cycle {cycle}",
            report.drive.peak
        );
    }
    // [/docs:schedule_usage_refused]

    // [docs:short_pulse_rounds]
    docs_snippets::region("short_pulse_rounds"); // docs:hide
    let short = QuantumSystem::from_dict(&serde_json::json!({
        "format": "cudaq-pulse.system/1",
        "name": "short",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {"controllers": [{"min_pulse_cycles": 64}]},
    }))?
    .target()?;
    #[kernel]
    fn rounds(count: i64) -> BuildResult<()> {
        let qudit = runtime_qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(16, 0.1)?;
        for _ in 0..count {
            drive(&mut line, pulse)?;
        }
        Ok(())
    }

    let rounds = rounds(&short, 100_000)?;
    let compiled = compile(&rounds, &CompileOptions::default())?;
    let Err(CompileError::Native {
        error:
            Error::SummarizedControllerLimit {
                minimum_pulses: report,
                ..
            },
        ..
    }) = compiled.lower_placed(&[], &[0])
    else {
        return Err("the controller should refuse the rounds".into());
    };
    println!("{} {}", report.violation_count, report.diagnostics[1]);
    for row in &report.exceeded {
        println!(
            "line {}: {} violations, shortest {} cycles, minimum {} cycles, first at {}",
            row.line, row.count, row.shortest_cycles, row.minimum_cycles, row.first_cycle
        );
    }
    // [/docs:short_pulse_rounds]

    // [docs:schedule_block]
    docs_snippets::region("schedule_block"); // docs:hide
    #[kernel]
    fn caller(flatten: bool) -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut drive_a = drive_line(&a)?;
        let mut drive_b = drive_line(&b)?;
        let flip_a = drive_calibration(&drive_a, Gate::X, [0, 1])?;
        let flip_b = drive_calibration(&drive_b, Gate::X, [0, 1])?;
        if flatten {
            drive_calibrated(&mut drive_a, flip_a)?;
            drive_calibrated(&mut drive_b, flip_b)?;
            drive_calibrated(&mut drive_b, flip_b)?;
        } else {
            block(BlockPolicy::Asap, "start_together", None, {
                drive_calibrated(&mut drive_a, flip_a)?;
                drive_calibrated(&mut drive_b, flip_b)?;
                drive_calibrated(&mut drive_b, flip_b)?;
            })?;
        }
        sync(&mut drive_a, &mut drive_b)
    }

    for flatten in [false, true] {
        let caller = caller(&target, flatten)?;
        let program = lower(&caller, Schedule::Alap, &[])?;
        println!(
            "flatten={flatten}: D1's pulse starts at cycle {}",
            starts(&program, 0)?[0]
        );
    }
    // [/docs:schedule_block]

    // [docs:read_schedule]
    docs_snippets::region("read_schedule"); // docs:hide
    let program = lower(&prepare, Schedule::Alap, &arguments)?;
    let events = program.events(100)?;
    println!(
        "{:8} {:>4} {:>5} {:>5} {:>5}",
        "kind", "line", "qudit", "start", "end"
    );
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                line,
                qudit: Some(qudit),
                duration_cycles: Some(length),
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            let end = start + length;
            println!("{kind:8} {line:>4} {qudit:>5} {start:>5} {end:>5}");
        }
    }
    println!("duration: {:.0} ns", program.duration()?.as_nanoseconds());
    println!("segments: {}", program.segments()?.len());
    // [/docs:read_schedule]

    // [docs:timeline]
    docs_snippets::region("timeline"); // docs:hide
    use cudaq_pulse::viz::Timeline;

    let timeline = Timeline::from_schedule(&program, 10_000)?;
    let path = "prepare_and_reset.svg";
    let path = std::env::temp_dir().join(format!("cudaq-pulse-{}-{path}", std::process::id())); // docs:hide
    timeline.save_schedule(&path, "prepare_and_reset, as late as possible")?;
    // [/docs:timeline]
    let svg = std::fs::read_to_string(&path)?;
    std::fs::remove_file(path)?;
    assert!(svg.starts_with("<svg"));
    assert_eq!(timeline.rows().len(), 4);
    assert_eq!(timeline.marks().len(), 6);
    Ok(())
}
