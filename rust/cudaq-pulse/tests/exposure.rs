// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, f64::consts::FRAC_PI_4, sync::OnceLock};

use cudaq_pulse::{
    BuildResult, CompileOptions, IdleAlign, IdleFill, IdleReplacement, IdleReplacementError,
    IdleWindowStatus, LoopMode, Module, PulseKind, ReadOptions, Schedule, Scheduled, Target,
    compile,
    exposure::{CoherenceTimes, Exposure},
    kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
};
use serde::Deserialize;

#[kernel]
fn reset_host(idle: i64, hold_readout: bool) -> BuildResult<()> {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut busy = drive_line(&qudit(1)?)?;
    drive(&mut d, square(40, 0.1)?)?;
    drive(&mut busy, square(40, 0.1)?)?;
    if hold_readout {
        let mut probe = readout_line(&q)?;
        sync(&mut d, &mut busy, &mut probe)?;
        drive(&mut busy, square(idle, 0.01)?)?;
        sync(&mut d, &mut busy, &mut probe)?;
        drive(&mut d, square(40, 0.05)?)?;
        sync(&mut d, &mut probe)?;
        readout(&mut probe, square(200, 0.05)?)?;
    } else {
        sync(&mut d, &mut busy)?;
        drive(&mut busy, square(idle, 0.01)?)?;
        sync(&mut d, &mut busy)?;
        drive(&mut d, square(40, 0.05)?)?;
    }
    Ok(())
}

#[kernel]
fn active_reset(carrier: i64, _duration: i64) -> BuildResult<()> {
    let q = qudit(carrier)?;
    let mut line = drive_line(&q)?;
    let mut probe = readout_line(&q)?;
    sync(&mut line, &mut probe)?;
    let outcome = readout(&mut probe, square(200, 0.05)?)?;
    sync(&mut line, &mut probe)?;
    if outcome {
        drive(&mut line, square(40, 0.2)?)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct ActiveResetReference {
    pulses: Vec<(String, i64, i64, i64)>,
    branches: Vec<(Vec<i64>, f64)>,
}

#[test]
fn active_reset_idle_fill_matches_python_schedule_and_outcomes() {
    let expected: ActiveResetReference =
        serde_json::from_str(include_str!("../../../tests/parity/idle_active_reset.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let kernel = reset_host(&target, 2000, true).unwrap();
    let plain = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let outcome = plain
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 100,
                qudits: Some(&[0]),
                align: IdleAlign::Start,
                fill: Some(&active_reset),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(outcome.windows[0].status, IdleWindowStatus::Filled);
    assert_eq!(outcome.windows[0].fill_start_cycles, Some(40));
    let filled = outcome.schedule;
    assert_eq!(
        filled.duration_cycles().unwrap(),
        plain.duration_cycles().unwrap()
    );
    let mut pulses: Vec<_> = filled
        .detail()
        .unwrap()
        .pulses
        .iter()
        .map(|pulse| {
            let kind = match pulse.kind {
                PulseKind::Drive => "drive",
                PulseKind::Readout => "readout",
                PulseKind::Probe => panic!("unexpected acquisition probe"),
            };
            let start = pulse.start_cycles.unwrap();
            (
                kind.to_owned(),
                pulse.qudit.unwrap(),
                start,
                start + pulse.duration_cycles.unwrap(),
            )
        })
        .collect();
    pulses.sort();
    assert_eq!(pulses, expected.pulses);

    let result = simulate(
        &filled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 1],
                level_counts: &[2, 2],
                drive_scale_rad_per_ns: &[FRAC_PI_4; 2],
                ..Default::default()
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        result
            .measurements
            .iter()
            .map(|m| m.start_ns)
            .collect::<Vec<_>>(),
        [20.0, 1040.0]
    );
    let mut branches: Vec<_> = result
        .branches
        .iter()
        .map(|b| (&b.levels, b.probability))
        .collect();
    branches.sort_by_key(|(levels, _)| *levels);
    assert_eq!(branches.len(), expected.branches.len());
    for ((levels, probability), (expected_levels, expected_probability)) in
        branches.into_iter().zip(&expected.branches)
    {
        assert_eq!(levels, expected_levels);
        assert!((probability - expected_probability).abs() < 1e-6);
    }
}

#[test]
fn active_reset_leaves_short_windows_and_unavailable_readout_lines_alone() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    for (span, held, status) in [
        (120, true, IdleWindowStatus::ReadoutDoesNotFit),
        (2000, false, IdleWindowStatus::ReadoutUnavailable),
    ] {
        let kernel = reset_host(&target, span, held).unwrap();
        let plain = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        let outcome = plain
            .replace_idle(
                &target,
                &IdleReplacement {
                    threshold_cycles: 100,
                    qudits: Some(&[0]),
                    align: IdleAlign::Start,
                    fill: Some(&active_reset),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(outcome.windows[0].status, status);
        assert_eq!(outcome.schedule.detail().unwrap(), plain.detail().unwrap());
    }
}

#[derive(Deserialize)]
struct Case {
    module: String,
    clock_ghz: f64,
    coherence: BTreeMap<i64, [f64; 2]>,
    rows: Vec<Row>,
    table: String,
}

#[test]
fn a_centered_idle_fill_splits_an_explicit_wait_without_moving_drives() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn idle_wait() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        let pulse = square(20, 0.25)?;
        drive(&mut line, pulse)?;
        wait(&mut line, 40)?;
        drive(&mut line, pulse)
    }
    let kernel = idle_wait(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    #[kernel]
    fn centered(carrier: i64, window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(window / 4, 0.5)?;
        drive(&mut line, pulse)
    }
    let rule = IdleReplacement {
        threshold_cycles: 40,
        qudits: Some(&[0]),
        fill: Some(&centered),
        ..Default::default()
    };
    let filled = scheduled.replace_idle(&target, &rule).unwrap();
    let [window] = filled.windows.as_slice() else {
        panic!("one filled idle window")
    };
    assert_eq!(
        (window.interval.start_cycles, window.interval.end_cycles),
        (20, 60)
    );
    assert_eq!(window.fill_start_cycles, Some(35));
    let drive_starts = |program: &Scheduled| {
        program
            .detail()
            .unwrap()
            .pulses
            .iter()
            .map(|pulse| pulse.start_cycles.unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(drive_starts(&scheduled), [0, 60]);
    assert_eq!(drive_starts(&filled.schedule), [0, 35, 60]);
    assert_eq!(filled.schedule.duration_cycles().unwrap(), 80);

    #[kernel]
    fn oversized(carrier: i64, window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(window + 20, 0.5)?;
        drive(&mut line, pulse)
    }
    let wrong_carrier: &IdleFill<'_> = &|target, _, window| centered(target, 1, window);
    let wrong_target: &IdleFill<'_> = &|_, carrier, window| {
        static OTHER: OnceLock<Target> = OnceLock::new();
        let other = OTHER.get_or_init(|| {
            Target::from_json(include_str!(
                "../../../tests/parity/targets/transmon_surface17.json"
            ))
            .unwrap()
        });
        centered(other, carrier, window)
    };
    for (fill, message) in [
        (
            wrong_carrier,
            "an idle fill must use its selected carrier's drive line",
        ),
        (wrong_target, "an idle fill must use its supplied target"),
        (&oversized, "the fill is longer than its idle interval"),
    ] {
        let result = scheduled.replace_idle(
            &target,
            &IdleReplacement {
                fill: Some(fill),
                ..rule
            },
        );
        assert!(
            matches!(result, Err(IdleReplacementError::InvalidFill(reason)) if reason == message)
        );
    }
    assert_eq!(drive_starts(&scheduled), [0, 60]);
}

#[derive(Deserialize)]
struct IdleFixture {
    rule_batches: Vec<IdleRuleBatch>,
    shared_gap_cases: Vec<SharedGapCase>,
    sync_cases: Vec<IdleSyncCase>,
}

#[derive(Deserialize)]
struct IdleRuleBatch {
    second_threshold: i64,
    windows: Vec<(i64, i64, i64, bool)>,
    pulses: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct SharedGapCase {
    busy_neighbour: bool,
    competing_fill: bool,
    windows: Vec<(i64, i64, i64, bool)>,
    pulses: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct IdleSyncCase {
    edge: String,
    fill: String,
    threshold: i64,
    enabled: bool,
    windows: Vec<(i64, i64, String)>,
    pulses: Vec<(i64, i64, i64)>,
}

fn drive_times(schedule: &Scheduled) -> Vec<(i64, i64, i64)> {
    let mut pulses: Vec<_> = schedule
        .detail()
        .unwrap()
        .pulses
        .iter()
        .map(|pulse| {
            (
                pulse.qudit.unwrap(),
                pulse.start_cycles.unwrap(),
                pulse.duration_cycles.unwrap(),
            )
        })
        .collect();
    pulses.sort_unstable();
    pulses
}

#[test]
fn disjoint_idle_rules_match_python_in_one_schedule() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn between_drives() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let c = qudit(2)?;
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let mut c = drive_line(&c)?;
        let pulse = square(40, 0.1)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)?;
        drive(&mut c, pulse)?;
        sync(&mut a, &mut b, &mut c)?;
        let busy = square(160, 0.1)?;
        drive(&mut c, busy)?;
        sync(&mut a, &mut b, &mut c)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)
    }
    let kernel = between_drives(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    #[kernel]
    fn fill(carrier: i64, duration: i64, amplitude: f64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(duration, amplitude)?;
        drive(&mut line, pulse)
    }
    let early = IdleReplacement {
        threshold_cycles: 160,
        qudits: Some(&[0]),
        align: IdleAlign::Start,
        fill: Some(&|target, carrier, _| fill(target, carrier, 40, 0.2)),
        ..Default::default()
    };
    let late = IdleReplacement {
        qudits: Some(&[1]),
        align: IdleAlign::End,
        fill: Some(&|target, carrier, _| fill(target, carrier, 80, 0.3)),
        ..Default::default()
    };

    for reference in fixture.rule_batches {
        let late = IdleReplacement {
            threshold_cycles: reference.second_threshold,
            ..late
        };
        let filled = scheduled
            .replace_idle_rules(&target, &[late, early])
            .unwrap();
        let windows: Vec<_> = filled
            .windows
            .iter()
            .map(|window| {
                (
                    window.interval.qudit,
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    window.fill_start_cycles.is_some(),
                )
            })
            .collect();
        assert_eq!(windows, reference.windows);
        assert_eq!(drive_times(&filled.schedule), reference.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            reference.duration_cycles
        );
    }

    let unnamed = IdleReplacement {
        qudits: None,
        ..late
    };
    let inspect = IdleReplacement { fill: None, ..late };
    for invalid in [
        &[][..],
        &[early, early],
        &[early, unnamed],
        &[early, inspect],
    ] {
        assert!(scheduled.replace_idle_rules(&target, invalid).is_err());
    }
}

#[test]
fn idle_fill_on_a_second_drive_matches_python_and_preserves_busy_lines() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn shared_gap(busy_neighbour: bool) -> BuildResult<()> {
        let mut a = drive_line(&qudit(0)?)?;
        let mut b = drive_line(&qudit(1)?)?;
        let mut c = drive_line(&qudit(2)?)?;
        let edge = square(40, 0.1)?;
        drive(&mut a, edge)?;
        drive(&mut b, edge)?;
        drive(&mut c, edge)?;
        sync(&mut a, &mut b, &mut c)?;
        if busy_neighbour {
            drive(&mut b, square(80, 0.1)?)?;
        }
        drive(&mut c, square(160, 0.1)?)?;
        sync(&mut a, &mut b, &mut c)?;
        drive(&mut a, edge)?;
        drive(&mut b, edge)
    }
    #[kernel]
    fn hold(carrier: i64, window: i64) -> BuildResult<()> {
        let mut anchor = drive_line(&qudit(carrier)?)?;
        let mut neighbour = drive_line(&qudit(1)?)?;
        drive(&mut anchor, square(window, 0.05)?)?;
        drive(&mut neighbour, square(window, 0.2)?)
    }
    #[kernel]
    fn hold_one_line(carrier: i64, _window: i64) -> BuildResult<()> {
        let mut line = drive_line(&qudit(carrier)?)?;
        drive(&mut line, square(80, 0.3)?)
    }

    let rule = IdleReplacement {
        threshold_cycles: 160,
        qudits: Some(&[0]),
        fill: Some(&hold),
        ..Default::default()
    };
    for reference in fixture.shared_gap_cases {
        let original = shared_gap(&target, reference.busy_neighbour).unwrap();
        let original = compile(&original, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let filled = if reference.competing_fill {
            let competing = IdleReplacement {
                qudits: Some(&[1]),
                fill: Some(&hold_one_line),
                ..rule
            };
            original.replace_idle_rules(&target, &[rule, competing])
        } else {
            original.replace_idle(&target, &rule)
        }
        .unwrap();
        let status = if reference.busy_neighbour {
            IdleWindowStatus::OtherCarrierBusy(1)
        } else {
            IdleWindowStatus::Filled
        };
        assert_eq!(filled.windows[0].status, status);
        if reference.competing_fill {
            assert_eq!(
                filled.windows[1].status,
                IdleWindowStatus::ConflictingFill(1)
            );
        }
        let windows: Vec<_> = filled
            .windows
            .iter()
            .map(|window| {
                (
                    window.interval.qudit,
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    window.status == IdleWindowStatus::Filled,
                )
            })
            .collect();
        assert_eq!(windows, reference.windows);
        assert_eq!(drive_times(&filled.schedule), reference.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            reference.duration_cycles
        );
    }
}

#[test]
fn idle_sync_windows_and_statuses_match_python() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn drive_fill(carrier: i64, _window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(40, 0.2)?;
        drive(&mut line, pulse)
    }
    #[kernel]
    fn wait_fill(carrier: i64, duration: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        wait(&mut line, duration)
    }
    #[kernel]
    fn idle_at_syncs(leading: bool, trailing: bool) -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let short = square(40, 0.1)?;
        let busy = square(80, 0.1)?;
        if !leading {
            drive(&mut a, short)?;
            drive(&mut b, short)?;
            sync(&mut a, &mut b)?;
        }
        repeat(0..2, LoopMode::Expanded, {
            drive(&mut b, busy)?;
            sync(&mut a, &mut b)?;
        })?;
        if !trailing {
            drive(&mut a, short)?;
        }
        Ok(())
    }
    for case in fixture.sync_cases {
        let leading = case.edge == "leading";
        let trailing = case.edge == "trailing";
        let kernel = idle_at_syncs(&target, leading, trailing).unwrap();
        let host = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let filled = host
            .replace_idle(
                &target,
                &IdleReplacement {
                    threshold_cycles: case.threshold,
                    qudits: Some(&[0]),
                    leading: leading && case.enabled,
                    trailing: trailing && case.enabled,
                    fill: match case.fill.as_str() {
                        "drive" => Some(&drive_fill),
                        "wait" => Some(&wait_fill),
                        "none" => None,
                        fill => panic!("unexpected fill {fill}"),
                    },
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(filled.windows.len(), case.windows.len());
        for (window, (start, end, result)) in filled.windows.iter().zip(&case.windows) {
            let status = if result.starts_with("filled by") {
                IdleWindowStatus::Filled
            } else if result.contains("first operation") {
                IdleWindowStatus::Leading
            } else if result.contains("last operation") {
                IdleWindowStatus::Trailing
            } else if result.contains("plays no pulse") {
                IdleWindowStatus::EmptyFill
            } else {
                assert_eq!(result, "not filled: the rule has no fill");
                IdleWindowStatus::NoFill
            };
            assert_eq!(window.interval.qudit, 0);
            assert_eq!(window.interval.start_cycles, *start);
            assert_eq!(window.interval.end_cycles, *end);
            assert_eq!(window.status, status);
        }
        assert_eq!(drive_times(&filled.schedule), case.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            host.duration_cycles().unwrap()
        );
    }
}

#[derive(Deserialize)]
struct Row {
    qudit: i64,
    #[serde(rename = "loop")]
    loop_index: Option<usize>,
    rounds: i64,
    cycles: i64,
    drive_cycles: i64,
    readout_cycles: i64,
    idle_cycles: i64,
    coupling_cycles: i64,
    exact: bool,
    decay: f64,
    dephasing: f64,
}

#[test]
fn scheduled_exposure_matches_python_without_expanding_loops() {
    let cases: BTreeMap<String, Case> =
        serde_json::from_str(include_str!("../../../tests/parity/exposure.json")).unwrap();
    for (name, case) in cases {
        let module = Module::read(case.module.as_bytes(), &ReadOptions::default()).unwrap();
        let tree = module
            .site_tree()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let times = case
            .coherence
            .into_iter()
            .map(|(qudit, [t1_us, t2_star_us])| (qudit, CoherenceTimes { t1_us, t2_star_us }))
            .collect();
        let exposure = Exposure::from_sites(&tree, case.clock_ghz, &times)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(exposure.rows().len(), case.rows.len(), "{name}");
        for (observed, expected) in exposure.rows().iter().zip(&case.rows) {
            assert_eq!(
                (
                    observed.qudit,
                    observed.loop_index,
                    observed.rounds,
                    observed.cycles
                ),
                (
                    expected.qudit,
                    expected.loop_index,
                    expected.rounds,
                    expected.cycles
                ),
                "{name}",
            );
            assert_eq!(
                (
                    observed.drive_cycles,
                    observed.readout_cycles,
                    observed.coupling_cycles,
                    observed.idle_cycles,
                    observed.exact
                ),
                (
                    expected.drive_cycles,
                    expected.readout_cycles,
                    expected.coupling_cycles,
                    expected.idle_cycles,
                    expected.exact
                ),
                "{name}",
            );
            assert!((observed.decay - expected.decay).abs() < 1e-12, "{name}");
            assert!(
                (observed.dephasing - expected.dephasing).abs() < 1e-12,
                "{name}"
            );
        }
        assert_eq!(exposure.to_string(), case.table, "{name}");
    }
}

#[test]
fn scheduled_exposure_reads_the_current_compiled_module() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn exposure_example() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(20, 0.25)?;
        drive(&mut line, pulse)?;
        wait(&mut line, 40)
    }
    let kernel = exposure_example(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = scheduled.exposure(&BTreeMap::new()).unwrap();
    let [row] = report.rows() else {
        panic!("one drive line")
    };
    assert_eq!((row.qudit, row.drive_cycles, row.idle_cycles), (0, 20, 40));
    let intervals = scheduled.flat_idle_intervals(40, Some(&[0])).unwrap();
    let [interval] = intervals.as_slice() else {
        panic!("one trailing interval")
    };
    assert_eq!(
        (interval.qudit, interval.start_cycles, interval.end_cycles),
        (0, 20, 60)
    );
    assert!(
        scheduled
            .flat_idle_intervals(41, Some(&[0]))
            .unwrap()
            .is_empty()
    );
}
