// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::controller::{ProgramCut, Shot, ShotOptions, ShotTones};
use cudaq_pulse::system::QuantumSystem;
use serde_json::{Value, json};

fn system_with_shot(shot: Value) -> Value {
    json!({
        "format": "cudaq-pulse.system/1",
        "name": "shot_settings",
        "qudits": [{"index": 0, "frequency_hz": 5e9, "anharmonicity_hz": -2e8,
                    "t1_us": 0.0, "t2_star_us": 0.0}],
        "control_system": {"controllers": [{"shot": shot}]},
    })
}

#[test]
fn shot_settings_round_trip_the_python_controller_dictionary() {
    let settings = ShotOptions {
        overhead: 2000.0,
        result_transfer: 50.0,
        period: Some(1000.0),
        programs_per_shot: Some(3),
        program_gap: Some(0.0),
        tones_across_programs: Some(ShotTones::Restart),
        outcomes_across_programs: true,
        cut_at: ProgramCut::Idle,
    };
    let shot = Shot::new(settings.clone()).unwrap();
    let python = json!({
        "overhead": 2000.0, "result_transfer": 50.0, "period": 1000.0,
        "programs_per_shot": 3, "program_gap": 0.0, "tones_across_programs": "restart",
        "outcomes_across_programs": true, "cut_at": "idle",
    });
    assert_eq!(shot.as_dict(), python);
    assert_eq!(Shot::from_dict(&python).unwrap().options(), &settings);
    assert_eq!(Shot::default().as_dict(), json!({}));

    let system = QuantumSystem::from_dict(&system_with_shot(python.clone())).unwrap();
    assert_eq!(system.controller_shot(0).unwrap(), shot);
    assert_eq!(
        system.as_dict()["control_system"]["controllers"][0]["shot"],
        python
    );
    assert!(system.controller_shot(1).is_none());

    let ordinary = QuantumSystem::from_dict(&system_with_shot(json!({"overhead": 0}))).unwrap();
    assert!(ordinary.controller_shot(0).is_none());
    assert!(
        ordinary.as_dict()["control_system"]["controllers"][0]
            .get("shot")
            .is_none()
    );
    assert_eq!(
        system.target().unwrap().canonical_json(),
        ordinary.target().unwrap().canonical_json()
    );
}

#[test]
fn shot_settings_reject_invalid_controller_fields() {
    for shot in [
        json!([]),
        json!({"overhead": true}),
        json!({"result_transfer": -1.0}),
        json!({"period": 0.0}),
        json!({"program_gap": -1}),
        json!({"programs_per_shot": 0}),
        json!({"programs_per_shot": 1.5}),
        json!({"tones_across_programs": "preserve"}),
        json!({"cut_at": "end"}),
        json!({"outcomes_across_programs": 1}),
        json!({"extra": false}),
    ] {
        assert!(Shot::from_dict(&shot).is_err());
        let Err(error) = QuantumSystem::from_dict(&system_with_shot(shot)) else {
            panic!("system accepted invalid shot settings");
        };
        assert_eq!(
            error.problems()[0].path,
            "control_system.controllers[0].shot"
        );
    }
    assert!(
        Shot::new(ShotOptions {
            overhead: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
}

const LATE_ACQUISITION: &str = r#"
module attributes {pulse.param_names = ["thr"]} {
  func.func @main(%thr: f64, %q: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %off = arith.constant 20 : i64
    %length = arith.constant 8 : i64
    %tail = arith.constant 4 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> !pulse.readout_line, !pulse.tone, !pulse.probe
    %wt = pulse.square %length, %one, %z : i64, f64, f64 -> !pulse.waveform
    %m = pulse.acquire %p, %off, %wt, levels(%z, %z, %thr, %one, %z, %z)
        : i64 -> !pulse.measurement
    %held = pulse.duration_from_int %tail : (i64) -> !pulse.duration
    %r2 = pulse.wait %r1, %held <{duration_cycles = 4 : i64, start_cycles = 16 : i64}>
        : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    return
  }
}
"#;

fn acquisition_target(stop: u64) -> cudaq_pulse::Target {
    let mut source = system_with_shot(json!({}));
    source["control_system"]["controllers"][0] = json!({
        "drive_lines": [0],
        "readout_lines": [0],
        "acquisition_stop_dead_cycles": stop,
    });
    QuantumSystem::from_dict(&source).unwrap().target().unwrap()
}

#[test]
fn acquisition_stop_cycles_follow_the_last_window_as_in_python() {
    use cudaq_pulse::{AcquisitionWindow, LoadOptions, LoadValue, Target, load};

    let stopped = acquisition_target(6);
    let base = acquisition_target(0);
    assert_eq!(stopped.canonical_json(), base.canonical_json());
    let restored = Target::from_json(stopped.canonical_json()).unwrap();
    for (target, expected) in [(&base, 28), (&stopped, 34), (&restored, 28)] {
        let mut options = LoadOptions::new("main", target.clock_ghz(), 1);
        options.values = &[("thr", LoadValue::Float(0.002))];
        let scheduled = load(LATE_ACQUISITION.as_bytes(), target, &[0], &options).unwrap();
        assert_eq!(scheduled.duration_cycles().unwrap(), 20);
        assert_eq!(
            scheduled.acquisition_windows().unwrap(),
            [AcquisitionWindow {
                qudit: Some(0),
                end_cycles: 28,
                rounds: vec![],
            }]
        );
        assert_eq!(scheduled.acquisition_end_cycles().unwrap(), Some(expected));
        let timing = scheduled
            .shot_timing(&cudaq_pulse::ShotTimingOptions::default())
            .unwrap();
        assert_eq!(
            timing.program.as_nanoseconds(),
            expected as f64 / target.clock_ghz()
        );
        assert_eq!(timing.readouts, 1);
    }
}

#[test]
fn acquisition_timing_keeps_the_rounds_of_a_large_loop() {
    use cudaq_pulse::{AcquisitionRound, CompileOptions, LoopMode, compile};

    #[cudaq_pulse::kernel]
    fn acquire_rounds(rounds: i64) -> cudaq_pulse::BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = readout_line(&qudit)?;
        repeat(0..rounds, LoopMode::Recorded, {
            let signal = probe(&mut line, square(16, 0.1)?)?;
            acquire(
                signal,
                square(8, 1.0)?,
                4,
                &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
            )?;
        })
    }

    let target = acquisition_target(6);
    let rounds = 1_000_000;
    let kernel = acquire_rounds(&target, rounds).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let windows = scheduled.acquisition_windows().unwrap();
    let [window] = windows.as_slice() else {
        panic!("expected one window for all rounds, got {windows:?}");
    };
    assert_eq!(window.qudit, Some(0));
    assert_eq!(window.end_cycles, 12);
    assert_eq!(
        window.rounds,
        [AcquisitionRound {
            trips: rounds,
            shift_cycles: Some(16)
        }]
    );
    assert_eq!(
        scheduled.acquisition_end_cycles().unwrap(),
        Some(16 * rounds + 2)
    );

    let kernel = acquire_rounds(&target, 0).unwrap();
    let empty = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    assert_eq!(empty.acquisition_end_cycles().unwrap(), None);
}

#[test]
fn detector_return_timing_matches_python_with_fine_output_delay() {
    use cudaq_pulse::{CompileOptions, Schedule, compile};
    use std::collections::BTreeMap;

    #[cudaq_pulse::kernel]
    fn acquire_late() -> cudaq_pulse::BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = readout_line(&qudit)?;
        let signal = probe(&mut line, square(16, 0.1)?)?;
        acquire(
            signal,
            square(8, 1.0)?,
            20,
            &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
        )?;
        Ok(())
    }

    let source = include_str!("../../../tests/parity/systems/acquisition-return.json");
    let system = QuantumSystem::from_dict(&serde_json::from_str(source).unwrap()).unwrap();
    assert_eq!(
        system.readout_return_delays_ns(0, 0),
        Some(BTreeMap::from([(0, 15.0), (1, 0.0)]))
    );
    assert_eq!(system.readout_return_delays_ns(0, 1), None);
    let target = system.target().unwrap();
    let canonical = include_str!("../../../tests/parity/systems/acquisition-return.target.json");
    assert_eq!(target.canonical_json(), canonical);
    let loaded = cudaq_pulse::Target::from_json(canonical).unwrap();
    for (target, window_start, stopped) in [(&target, 60, 74), (&loaded, 28, 36)] {
        let kernel = acquire_late(target).unwrap();
        let scheduled = compile(
            &kernel,
            &CompileOptions {
                schedule: Schedule::Asap,
                ..CompileOptions::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let detail = scheduled.detail().unwrap();
        let [window] = detail.acquisitions.as_slice() else {
            panic!("expected one acquisition window");
        };
        assert_eq!(detail.pulses[window.probe].start_cycles, Some(8));
        assert_eq!(window.offset_cycles, Some(20));
        assert_eq!(window.window_start_cycles, Some(window_start));
        assert_eq!(
            scheduled.acquisition_windows().unwrap()[0].end_cycles,
            window_start + 8
        );
        assert_eq!(scheduled.acquisition_end_cycles().unwrap(), Some(stopped));
    }
}

#[test]
fn timed_load_delays_the_probe_before_applying_detector_return_and_stop() {
    use cudaq_pulse::{LoadOptions, LoadValue, ShotTimingOptions, load};

    let source = include_str!("../../../tests/parity/systems/acquisition-return.json");
    let target = QuantumSystem::from_dict(&serde_json::from_str(source).unwrap())
        .unwrap()
        .target()
        .unwrap();
    let options = LoadOptions {
        values: &[("thr", LoadValue::Float(0.002))],
        ..LoadOptions::new("main", target.clock_ghz(), 1)
    };
    let program = load(LATE_ACQUISITION.as_bytes(), &target, &[0], &options).unwrap();
    assert_eq!(program.duration_cycles().unwrap(), 28);
    let detail = program.detail().unwrap();
    let [window] = detail.acquisitions.as_slice() else {
        panic!("expected one acquisition window");
    };
    assert_eq!(detail.pulses[window.probe].start_cycles, Some(8));
    assert_eq!(window.window_start_cycles, Some(60));
    assert_eq!(program.acquisition_windows().unwrap()[0].end_cycles, 68);
    assert_eq!(program.acquisition_end_cycles().unwrap(), Some(74));
    let timing = program.shot_timing(&ShotTimingOptions::default()).unwrap();
    assert_eq!(timing.program.as_nanoseconds(), 37.0);
    assert_eq!(timing.readouts, 1);
}

#[test]
fn shared_detector_leases_follow_each_qudits_return_delay_as_in_python() {
    use cudaq_pulse::{CompileOptions, ControllerLimits, Schedule, compile};

    #[cudaq_pulse::kernel]
    fn shared_detector() -> cudaq_pulse::BuildResult<()> {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut line_first = readout_line(&first)?;
        let mut line_second = readout_line(&second)?;
        let waveform = square(100, 0.05)?;
        let weights = square(30, 1.0)?;
        let levels = [[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]];
        let first = probe(&mut line_first, waveform)?;
        acquire(first, weights, 10, &levels)?;
        let second = probe(&mut line_second, waveform)?;
        acquire(second, weights, 72, &levels)?;
        Ok(())
    }

    let source = include_str!("../../../tests/parity/systems/acquisition-return.json");
    let mut source: Value = serde_json::from_str(source).unwrap();
    let controllers = &mut source["control_system"]["controllers"];
    controllers[0]["cycles_per_timestep"] = json!(1);
    controllers[0]["detectors"] = json!({"0": 0, "1": 0});
    controllers[0]["detector_recovery_cycles"] = json!(16);
    let first_line = &mut controllers[0]["readout_lines"][0];
    first_line.as_object_mut().unwrap().remove("delay_ns");
    let compile_options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };

    let blocked_target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let kernel = shared_detector(&blocked_target).unwrap();
    let blocked = compile(&kernel, &compile_options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err()
        .to_string();
    assert!(
        blocked.contains("detector 0: the acquisition window of qudit 1 at 72 starts before the detector is free at 86 (the acquisition window of qudit 0 at 40)"),
        "{blocked}"
    );

    let unchecked = compile(
        &kernel,
        &CompileOptions {
            check_program_limits: false,
            ..compile_options
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let report = unchecked
        .check_limits(&ControllerLimits {
            detectors: &[(0, 0), (1, 0)],
            detector_recovery_cycles: 16,
            ..ControllerLimits::default()
        })
        .unwrap();
    assert_eq!(report.violations.len(), 1);
    assert!(blocked.contains(&report.violations[0]));

    source["control_system"]["controllers"][0]["readout_lines"][0]["return_delay_ns"]["1"] =
        json!(10.0);
    let free_target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let free = compile(&shared_detector(&free_target).unwrap(), &compile_options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let starts = free
        .detail()
        .unwrap()
        .acquisitions
        .into_iter()
        .map(|window| window.window_start_cycles)
        .collect::<Vec<_>>();
    assert_eq!(starts, [Some(40), Some(92)]);
}

#[test]
fn invalid_return_delays_report_the_same_paths_as_python() {
    let source = include_str!("../../../tests/parity/systems/acquisition-return.json");
    let mut source: Value = serde_json::from_str(source).unwrap();
    let line_path = "control_system.controllers[0].readout_lines[0]";
    for (value, field) in [
        (json!({"bad": 12.0}), ".return_delay_ns"),
        (json!({"2": 12.0}), ""),
        (json!({"0": -1.0}), ""),
        (json!(true), ""),
    ] {
        source["control_system"]["controllers"][0]["readout_lines"][0]["return_delay_ns"] = value;
        let Err(error) = QuantumSystem::from_dict(&source) else {
            panic!("invalid return delay was accepted");
        };
        assert_eq!(error.problems()[0].path, format!("{line_path}{field}"));
    }
}

#[test]
fn bounded_shot_timing_matches_python_reset_and_depletion() {
    use cudaq_pulse::{CompileOptions, NS, ShotReset, ShotTimingOptions, US, compile};

    #[cudaq_pulse::kernel]
    fn measure_twice() -> cudaq_pulse::BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = readout_line(&qudit)?;
        let waveform = square(1000, 0.05)?;
        readout(&mut line, waveform)?;
        readout(&mut line, waveform)?;
        Ok(())
    }

    let mut source = system_with_shot(json!({"overhead": 2000.0, "result_transfer": 50.0}));
    source["qudits"][0]["readout"] = json!({"kind": "dispersive", "depletion_ns": 400.0});
    source["qudits"][0]["label"] = json!("data");
    source["qudits"][0]["t1_us"] = json!(30.0);
    source["qudits"][0]["thermal_population"] = json!(0.01);
    let system = QuantumSystem::from_dict(&source).unwrap();
    let target = system.target().unwrap();
    let scheduled = compile(&measure_twice(&target).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    let shot = scheduled
        .shot_timing(&ShotTimingOptions::default())
        .unwrap();
    assert_eq!(shot.program, US);
    assert_eq!(shot.overhead, NS.checked_scale(2000.0).unwrap());
    assert_eq!(shot.transfer, NS.checked_scale(100.0).unwrap());
    assert_eq!(shot.depletion, NS.checked_scale(400.0).unwrap());
    assert_eq!(shot.total, NS.checked_scale(3500.0).unwrap());
    assert_eq!(shot.readouts, 2);

    for (reset, depletion, total) in [(300.0, 100.0, 3500.0), (500.0, 0.0, 3600.0)] {
        let shot = scheduled
            .shot_timing(&ShotTimingOptions {
                reset: ShotReset::Wait(NS.checked_scale(reset).unwrap()),
                ..ShotTimingOptions::default()
            })
            .unwrap();
        assert_eq!(shot.depletion, NS.checked_scale(depletion).unwrap());
        assert_eq!(shot.total, NS.checked_scale(total).unwrap());
    }
    let relaxed = scheduled
        .shot_timing(&ShotTimingOptions {
            reset: ShotReset::Relax { residual: 1e-3 },
            ..ShotTimingOptions::default()
        })
        .unwrap();
    assert!((relaxed.reset.as_nanoseconds() - 206_931.148_293_859_06).abs() < 1e-8);
    assert_eq!(relaxed.depletion.as_nanoseconds(), 0.0);

    source["qudits"][0]["t1_us"] = json!(0.0);
    let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let scheduled = compile(&measure_twice(&target).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let error = scheduled
        .shot_duration(&ShotTimingOptions {
            reset: ShotReset::Relax { residual: 1e-3 },
            ..ShotTimingOptions::default()
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("data has no T1"), "{error}");
}

#[test]
fn bounded_shot_uses_the_common_period_on_the_program_clock() {
    use cudaq_pulse::{CompileOptions, ShotTimingOptions, Target, compile};

    #[cudaq_pulse::kernel]
    fn across_controllers() -> cudaq_pulse::BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut drive_a = drive_line(&a)?;
        let mut drive_b = drive_line(&b)?;
        let waveform = square(1024, 0.05)?;
        drive(&mut drive_a, waveform)?;
        drive(&mut drive_b, waveform)
    }

    let data: Value =
        serde_json::from_str(include_str!("../../../tests/parity/line_delays.json")).unwrap();
    let target = Target::from_json(data["mixed"]["target"].to_string()).unwrap();
    let scheduled = compile(
        &across_controllers(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let program = scheduled.duration().unwrap().as_nanoseconds();
    let policies = |a: f64, b: f64| {
        [
            Some(
                Shot::new(ShotOptions {
                    overhead: 800.0,
                    period: Some(a),
                    ..ShotOptions::default()
                })
                .unwrap(),
            ),
            Some(
                Shot::new(ShotOptions {
                    overhead: 700.0,
                    period: Some(b),
                    ..ShotOptions::default()
                })
                .unwrap(),
            ),
        ]
    };
    for (a, b, common) in [
        (300.0, 200.0, 600.0),
        (1.5, 2.0, 6.0),
        (0.5, 0.75, 1.5),
        (100.1, 200.0, 200200.0),
    ] {
        let shot = scheduled
            .shot_timing(&ShotTimingOptions {
                controller_shots: Some(&policies(a, b)),
                ..ShotTimingOptions::default()
            })
            .unwrap();
        assert_eq!(shot.overhead.as_nanoseconds(), 800.0);
        assert_eq!(shot.period.unwrap().as_nanoseconds(), common);
        assert_eq!(
            shot.total.as_nanoseconds(),
            ((program + 800.0) / common).ceil() * common
        );
    }
    let same = scheduled
        .shot_timing(&ShotTimingOptions {
            controller_shots: Some(&policies(100.1, 100.1)),
            ..ShotTimingOptions::default()
        })
        .unwrap();
    assert_eq!(same.period.unwrap().as_nanoseconds(), 100.1);

    let rejected = scheduled
        .shot_duration(&ShotTimingOptions {
            controller_shots: Some(&policies(0.25, 0.75)),
            ..ShotTimingOptions::default()
        })
        .unwrap_err()
        .to_string();
    assert!(rejected.contains("3/2 cycles"), "{rejected}");
}

#[test]
fn bounded_shot_counts_acquisitions_without_expanding_retained_rounds() {
    use cudaq_pulse::{CompileOptions, LoopMode, ShotTimingOptions, compile};

    #[cudaq_pulse::kernel]
    fn shots(rounds: i64) -> cudaq_pulse::BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = readout_line(&qudit)?;
        repeat(0..rounds, LoopMode::Recorded, {
            let waveform = square(16, 0.1)?;
            readout(&mut line, waveform)?;
            let signal = probe(&mut line, waveform)?;
            acquire(
                signal,
                square(8, 1.0)?,
                4,
                &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
            )?;
        })
    }

    let target = QuantumSystem::from_dict(&system_with_shot(
        json!({"result_transfer": 1.0, "overhead": 10.0}),
    ))
    .unwrap()
    .target()
    .unwrap();
    let rounds = 1_000_000;
    let scheduled = compile(&shots(&target, rounds).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let shot = scheduled
        .shot_timing(&ShotTimingOptions::default())
        .unwrap();
    assert_eq!(shot.readouts, 2 * rounds as u64);
    assert_eq!(shot.transfer.as_nanoseconds(), 2.0 * rounds as f64);
    assert_eq!(shot.total.as_nanoseconds(), 18.0 * rounds as f64 + 10.0);
}

#[test]
fn bounded_wait_after_readout_reserves_only_the_depletion_left_over() {
    use cudaq_pulse::{
        ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions,
        LoopMode, ShotTimingOptions, compile,
    };

    #[cudaq_pulse::kernel]
    fn readout_then_wait(
        wait_length: &ClassicalFunction,
        rounds: i64,
        bound: Option<i64>,
    ) -> cudaq_pulse::BuildResult<()> {
        let qudit = qudit(0)?;
        let mut drive = drive_line(&qudit)?;
        let mut readout_line = readout_line(&qudit)?;
        let waveform = square(300, 0.05)?;
        repeat(0..rounds, LoopMode::Recorded, {
            readout(&mut readout_line, waveform)?;
            sync(&mut [(&mut drive).into(), (&mut readout_line).into()])?;
            let mut request =
                submit_classical(wait_length, &[ClassicalArgument::Numbers(&[1.0.into()])])?;
            let reply = wait_classical(&mut request, None)?;
            let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
                unreachable!("wait_length returns one number");
            };
            variable_wait(&mut drive, cycles.clone(), 8, bound)?;
            sync(&mut [(&mut drive).into(), (&mut readout_line).into()])?;
        })
    }

    let mut source = system_with_shot(json!({}));
    source["qudits"][0]["readout"] = json!({"kind": "dispersive", "depletion_ns": 400.0});
    let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let mut wait_length = ClassicalFunction::new("wait_length", 60.0);
    wait_length.args = vec![ClassicalType::F64];
    wait_length.results = vec![ClassicalType::F64];
    for rounds in [1, 3, 100_000] {
        let kernel = readout_then_wait(&target, &wait_length, rounds, Some(200)).unwrap();
        let scheduled = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let shot = scheduled
            .shot_timing(&ShotTimingOptions::default())
            .unwrap();
        assert_eq!(shot.readouts, rounds as u64);
        assert_eq!(shot.depletion.as_nanoseconds(), 300.0);
        assert_eq!(
            shot.program.as_nanoseconds(),
            scheduled.latest_end_cycles().unwrap().unwrap() as f64 / 2.0
        );
    }
    let unbounded = readout_then_wait(&target, &wait_length, 1, None).unwrap();
    let scheduled = compile(&unbounded, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let failure = scheduled
        .shot_duration(&ShotTimingOptions::default())
        .unwrap_err()
        .to_string();
    assert!(
        failure.contains("no latest end, so no longest shot"),
        "{failure}"
    );
}

#[test]
fn split_shot_timing_matches_python_program_starts_and_gap_rounding() {
    use cudaq_pulse::{CompileOptions, LoopMode, ShotTimingOptions, compile};

    #[cudaq_pulse::kernel]
    fn rounds_of(rounds: i64) -> cudaq_pulse::BuildResult<()> {
        let q = qudit(0)?;
        let a = qudit(1)?;
        let mut drive_line = drive_line(&q)?;
        let mut readout_line = readout_line(&a)?;
        repeat(0..rounds, LoopMode::Recorded, {
            drive(&mut drive_line, square(8, 0.1)?)?;
            drive(&mut drive_line, square(8, 0.1)?)?;
            sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
            readout(&mut readout_line, square(40, 0.05)?)?;
            sync(&mut [(&mut drive_line).into(), (&mut readout_line).into()])?;
        })
    }

    let mut source = system_with_shot(json!({
        "programs_per_shot": 16,
        "program_gap": 2000.0,
        "tones_across_programs": "continue",
    }));
    source["qudits"].as_array_mut().unwrap().push(json!({
        "index": 1, "frequency_hz": 5.1e9, "anharmonicity_hz": -2e8,
        "t1_us": 0.0, "t2_star_us": 0.0,
    }));
    let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let program = compile(
        &rounds_of(&target, 1000).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    assert_eq!(program.duration_cycles().unwrap(), 56_000);
    assert_eq!(
        program
            .shot_duration(&ShotTimingOptions::default())
            .unwrap()
            .as_nanoseconds(),
        28_000.0
    );

    // Python's four instruction-limited programs for the same 1,000 rounds.
    let starts = [0, 18_648, 37_296, 55_944];
    let options = ShotTimingOptions {
        program_starts: Some(&starts),
        ..ShotTimingOptions::default()
    };
    let split = program.shot_timing(&options).unwrap();
    assert_eq!(split.program.as_nanoseconds(), 34_000.0);
    assert_eq!(split.total.as_nanoseconds(), 34_000.0);
    assert_eq!(split.readouts, 1000);

    let paced = [Some(
        Shot::new(ShotOptions {
            overhead: 250.0,
            result_transfer: 0.5,
            period: Some(700.0),
            programs_per_shot: Some(16),
            program_gap: Some(2000.0),
            tones_across_programs: Some(ShotTones::Continue),
            ..ShotOptions::default()
        })
        .unwrap(),
    )];
    let split = program
        .shot_timing(&ShotTimingOptions {
            controller_shots: Some(&paced),
            ..options.clone()
        })
        .unwrap();
    assert_eq!(split.overhead.as_nanoseconds(), 250.0);
    assert_eq!(split.transfer.as_nanoseconds(), 500.0);
    assert_eq!(split.total.as_nanoseconds(), 35_000.0);

    for invalid in [&[][..], &[1], &[0, 10, 10], &[0, 56_000]] {
        assert!(
            program
                .shot_duration(&ShotTimingOptions {
                    program_starts: Some(invalid),
                    ..options.clone()
                })
                .is_err()
        );
    }
    let error = program
        .shot_duration(&ShotTimingOptions {
            controller_shots: Some(&[None]),
            ..options
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("program gap"), "{error}");
}
