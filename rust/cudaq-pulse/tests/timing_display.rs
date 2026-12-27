// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{Event, EventKind, LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak};

#[test]
fn timing_records_display_matches_python() {
    let unstated = LoopTiming {
        trips: Some(100),
        period_cycles: None,
        first_start_cycles: Some(8),
        repeated_period_cycles: Some(64),
        held_cycles: 45,
        parent: Some(0),
        source_file: None,
        source_line: None,
    };
    let stated = LoopTiming {
        period_cycles: Some(78),
        repeated_period_cycles: Some(78),
        source_file: Some("remote's/écho.py".into()),
        source_line: Some(19),
        ..unstated.clone()
    };
    let unbound = LoopTiming {
        trips: None,
        held_cycles: 0,
        ..unstated.clone()
    };
    let reservation = ReservedAnswer {
        function: "phase".into(),
        calls: 3,
        cycles: 400,
    };
    let quoted = ReservedAnswer {
        function: "classical'\"\t\r\n\\\x08\u{00a0}\u{200b}\u{200d}\u{0301}\u{20dd}\u{e0001}"
            .into(),
        calls: 1,
        cycles: 3,
    };
    let initial = Segment {
        index: 0,
        opened_by: "start".into(),
        line_or_link: None,
        start_cycles: 0,
        min_shift_cycles: 0,
        max_shift_cycles: Some(0),
        previous: None,
    };
    let bounded = Segment {
        index: 1,
        opened_by: "wait".into(),
        line_or_link: Some(0),
        start_cycles: 1264,
        min_shift_cycles: 0,
        max_shift_cycles: Some(160),
        previous: Some(0),
    };
    let unbounded = Segment {
        index: 2,
        opened_by: "answer".into(),
        line_or_link: Some(1),
        start_cycles: 1292,
        min_shift_cycles: 0,
        max_shift_cycles: None,
        previous: Some(1),
    };
    let point = TimingBreak {
        cause: "wait".into(),
        site: None,
        line_or_link: Some(0),
        function: "phase".into(),
        min_duration_cycles: 0,
        max_duration_cycles: Some(80),
        trips: 1,
        first_start_cycles: Some(10),
        held_lines: vec![0],
        free_lines: vec![],
        moved_lines: vec![0],
    };
    let fixed = Timing {
        lines: vec![],
        breaks: vec![],
        loops: vec![],
        reserved: vec![],
    };
    let single_break = Timing {
        breaks: vec![point.clone()],
        ..fixed.clone()
    };
    let several_breaks = Timing {
        breaks: vec![point.clone(), point],
        ..fixed.clone()
    };
    let event = |kind: &str, line, qudit, start_cycles, duration_cycles| Event {
        kind: EventKind::Timed {
            kind: kind.into(),
            line,
            qudit,
            duration_cycles,
        },
        start_cycles,
        shifts: vec![],
        subtree_end: 1,
    };
    let actual = BTreeMap::from([
        ("stated loop", stated.to_string()),
        ("unspecified period", unstated.to_string()),
        ("unbound loop", unbound.to_string()),
        ("reserved answer", reservation.to_string()),
        (
            "reserved answer with escaped characters",
            quoted.to_string(),
        ),
        ("initial segment", initial.to_string()),
        ("bounded segment", bounded.to_string()),
        ("unbounded segment", unbounded.to_string()),
        ("fixed timing summary", fixed.to_string()),
        ("one elastic timing break", single_break.to_string()),
        ("multiple elastic timing breaks", several_breaks.to_string()),
        (
            "scheduled drive",
            event("drive", 2, Some(1), Some(16), Some(40)).to_string(),
        ),
        (
            "scheduled answer",
            event("answer", 3, None, Some(56), Some(0)).to_string(),
        ),
        (
            "unscheduled wait",
            event("wait", 5, Some(2), None, None).to_string(),
        ),
    ]);
    let expected: BTreeMap<&str, String> =
        serde_json::from_str(include_str!("../../../tests/parity/timing_display.json")).unwrap();
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (case, observed) in actual {
        assert_eq!(observed, expected[case], "{case}");
    }
}
