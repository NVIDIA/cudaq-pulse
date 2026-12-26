// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    CompileOptions, IdleAlign, IdleReplacement, IdleWindowStatus, Kernel, KernelBuilder, Module,
    Qudit, ReadOptions, Scheduled, Target, compile,
    exposure::{CoherenceTimes, Exposure},
};
use serde::Deserialize;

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
    let kernel = Kernel::new("idle_wait", &target, |builder| {
        let q = builder.qudit(0)?;
        let mut line = builder.drive_line(&q)?;
        let drive = builder.square(20, 0.25)?;
        builder.drive(&mut line, drive)?;
        builder.wait(&mut line, 40)?;
        builder.drive(&mut line, drive)
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let filled = scheduled
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 40,
                qudits: Some(&[0]),
                fill: Some(&|builder, qudit, _| {
                    let mut line = builder.drive_line(&qudit)?;
                    let drive = builder.square(10, 0.5)?;
                    builder.drive(&mut line, drive)
                }),
                ..Default::default()
            },
        )
        .unwrap();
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
}

#[derive(Deserialize)]
struct IdleFixture {
    rule_batches: Vec<IdleRuleBatch>,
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
    let kernel = Kernel::new("between_drives", &target, |builder| {
        let a = builder.qudit(0)?;
        let b = builder.qudit(1)?;
        let c = builder.qudit(2)?;
        let mut a = builder.drive_line(&a)?;
        let mut b = builder.drive_line(&b)?;
        let mut c = builder.drive_line(&c)?;
        let drive = builder.square(40, 0.1)?;
        builder.drive(&mut a, drive)?;
        builder.drive(&mut b, drive)?;
        builder.drive(&mut c, drive)?;
        builder.sync(&mut [(&mut a).into(), (&mut b).into(), (&mut c).into()])?;
        let busy = builder.square(160, 0.1)?;
        builder.drive(&mut c, busy)?;
        builder.sync(&mut [(&mut a).into(), (&mut b).into(), (&mut c).into()])?;
        builder.drive(&mut a, drive)?;
        builder.drive(&mut b, drive)
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    let fill = |duration, amplitude| {
        move |builder: &mut KernelBuilder<'_>, qudit: Qudit, _| {
            let mut line = builder.drive_line(&qudit)?;
            let drive = builder.square(duration, amplitude)?;
            builder.drive(&mut line, drive)
        }
    };
    let early = IdleReplacement {
        threshold_cycles: 160,
        qudits: Some(&[0]),
        align: IdleAlign::Start,
        fill: Some(&fill(40, 0.2)),
        ..Default::default()
    };
    let late = IdleReplacement {
        qudits: Some(&[1]),
        align: IdleAlign::End,
        fill: Some(&fill(80, 0.3)),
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
fn idle_sync_windows_and_statuses_match_python() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let drive = |builder: &mut KernelBuilder<'_>, qudit: Qudit, _| {
        let mut line = builder.drive_line(&qudit)?;
        let pulse = builder.square(40, 0.2)?;
        builder.drive(&mut line, pulse)
    };
    let wait = |builder: &mut KernelBuilder<'_>, qudit: Qudit, duration| {
        let mut line = builder.drive_line(&qudit)?;
        builder.wait(&mut line, duration)
    };
    for case in fixture.sync_cases {
        let leading = case.edge == "leading";
        let trailing = case.edge == "trailing";
        let kernel = Kernel::new("idle_at_syncs", &target, |builder| {
            let a = builder.qudit(0)?;
            let b = builder.qudit(1)?;
            let mut a = builder.drive_line(&a)?;
            let mut b = builder.drive_line(&b)?;
            let short = builder.square(40, 0.1)?;
            let busy = builder.square(80, 0.1)?;
            if !leading {
                builder.drive(&mut a, short)?;
                builder.drive(&mut b, short)?;
                builder.sync(&mut [(&mut a).into(), (&mut b).into()])?;
            }
            for _ in 0..2 {
                builder.drive(&mut b, busy)?;
                builder.sync(&mut [(&mut a).into(), (&mut b).into()])?;
            }
            if !trailing {
                builder.drive(&mut a, short)?;
            }
            Ok(())
        })
        .unwrap();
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
                        "drive" => Some(&drive),
                        "wait" => Some(&wait),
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
    let kernel = Kernel::new("exposure_example", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let square = builder.square(20, 0.25)?;
        builder.drive(&mut line, square)?;
        builder.wait(&mut line, 40)
    })
    .unwrap();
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
