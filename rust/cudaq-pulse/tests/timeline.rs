// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Event,
    EventKind, Kernel, Schedule, Scheduled, Target, compile,
    viz::{Timeline, TimelineError, TimelineLane, TimelineMarkKind},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    compiled: Oracle,
    events: Oracle,
    links: Oracle,
    linked: Oracle,
    linked_control: serde_json::Value,
    link_events: Vec<(String, i64, i64, i64)>,
    empty: Oracle,
}

#[derive(Deserialize)]
struct Oracle {
    labels: Vec<String>,
    axis: [f64; 2],
    axis_label: String,
    title: String,
    legend: Vec<String>,
    bars: Vec<Bar>,
    markers: Vec<Marker>,
}

#[derive(Deserialize)]
struct Bar {
    start: i64,
    width: i64,
    row: usize,
    height: f64,
    face: String,
    alpha: f64,
    hatch: Option<String>,
}

#[derive(Deserialize)]
struct Marker {
    start: i64,
    row: usize,
    face: String,
    symbol: String,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("../../../tests/parity/timeline.json")).unwrap()
}

fn target() -> Target {
    Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap()
}

fn scheduled_program() -> Scheduled {
    let target = target();
    let kernel = Kernel::new("two_lines", &target, |builder| {
        let q3 = builder.qudit(3)?;
        let q7 = builder.qudit(7)?;
        let mut d0 = builder.drive_line(&q3)?;
        let mut d1 = builder.drive_line(&q7)?;
        let mut r0 = builder.readout_line(&q3)?;
        let pulse = builder.square(40, 0.1)?;
        builder.drive(&mut d0, pulse)?;
        builder.wait(&mut d1, 16)?;
        let pulse = builder.gaussian(40, 0.1, 10.0)?;
        builder.drive(&mut d1, pulse)?;
        builder.sync(&mut [(&mut d0).into(), (&mut r0).into()])?;
        let pulse = builder.square(100, 0.05)?;
        builder.readout(&mut r0, pulse)?;
        Ok(())
    })
    .unwrap();
    compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap()
}

fn attr<'a>(tag: &'a str, name: &str) -> &'a str {
    tag.split_once(&format!(" {name}=\""))
        .unwrap()
        .1
        .split_once('"')
        .unwrap()
        .0
}

fn near(left: f64, right: f64, tolerance: f64) {
    assert!((left - right).abs() < tolerance, "{left} versus {right}");
}

fn assert_plot(timeline: &Timeline, oracle: &Oracle) {
    let labels: Vec<_> = timeline
        .rows()
        .iter()
        .map(|row| row.label.as_str())
        .collect();
    assert_eq!(labels, oracle.labels);
    for (actual, expected) in timeline.axis_cycles().into_iter().zip(oracle.axis) {
        near(actual, expected, 1e-10);
    }

    let svg = timeline.to_svg(&oracle.title);
    assert!(svg.starts_with(r#"<svg xmlns="http://www.w3.org/2000/svg""#));
    assert!(svg.ends_with("</g>\n</svg>\n"));
    assert!(svg.contains(r#"role="img" aria-labelledby="title""#));
    assert!(svg.contains(r#"<title id="title">Timing &lt;demo&gt; &amp; feedback</title>"#));
    assert!(svg.contains(&format!(">{}</text>", oracle.axis_label)));
    for label in labels
        .into_iter()
        .chain(oracle.legend.iter().map(String::as_str))
    {
        assert!(
            svg.contains(&format!(">{label}</text>")),
            "missing label {label}"
        );
    }

    let (markers, bars): (Vec<_>, Vec<_>) = timeline
        .marks()
        .iter()
        .partition(|mark| mark.kind == TimelineMarkKind::Answer);
    let svg_bars: Vec<_> = svg
        .lines()
        .filter(|line| line.starts_with(r#"<rect class="event""#))
        .collect();
    assert_eq!(bars.len(), oracle.bars.len());
    assert_eq!(svg_bars.len(), oracle.bars.len());
    let scale = 760.0 / (oracle.axis[1] - oracle.axis[0]);
    for ((bar, tag), expected) in bars.into_iter().zip(svg_bars).zip(&oracle.bars) {
        assert_eq!(
            (bar.start_cycles, bar.width_cycles, bar.row),
            (expected.start, expected.width, expected.row)
        );
        assert_eq!(bar.kind.color(), expected.face);
        let rendered = |name| attr(tag, name).parse::<f64>().unwrap();
        near(
            rendered("x"),
            170.0 + (expected.start as f64 - oracle.axis[0]) * scale,
            0.01,
        );
        near(rendered("width"), expected.width as f64 * scale, 0.01);
        near(rendered("height"), expected.height * 36.0, 0.01);
        near(
            rendered("y") + rendered("height") / 2.0,
            104.0 + 36.0 * expected.row as f64,
            0.01,
        );
        if expected.hatch.is_some() {
            assert_eq!(attr(tag, "fill"), "url(#wait)");
            assert!(svg.contains(&format!(
                r#"fill="{}" fill-opacity="{}""#,
                expected.face, expected.alpha
            )));
            assert!(svg.contains(r#"<pattern id="wait""#));
            assert!(svg.contains(r#"d="M-1 1L1 -1M0 5L5 0M4 6L6 4""#));
        } else {
            assert_eq!(attr(tag, "fill"), expected.face);
            assert_eq!(rendered("opacity"), expected.alpha);
            assert_eq!(attr(tag, "stroke"), "white");
        }
    }

    let svg_markers: Vec<_> = svg
        .lines()
        .filter(|line| line.starts_with(r#"<path class="answer""#))
        .collect();
    assert_eq!(markers.len(), oracle.markers.len());
    assert_eq!(svg_markers.len(), oracle.markers.len());
    for ((marker, tag), expected) in markers.into_iter().zip(svg_markers).zip(&oracle.markers) {
        assert_eq!(
            (marker.start_cycles, marker.width_cycles, marker.row),
            (expected.start, 0, expected.row)
        );
        assert_eq!(attr(tag, "fill"), expected.face);
        assert_eq!(expected.symbol, "v");
        let data = attr(tag, "d");
        let coordinates = data
            .strip_prefix('M')
            .unwrap()
            .strip_suffix("h10l-5 10z")
            .unwrap();
        let (x, y) = coordinates.split_once(' ').unwrap();
        near(
            x.parse::<f64>().unwrap() + 5.0,
            170.0 + (expected.start as f64 - oracle.axis[0]) * scale,
            0.01,
        );
        near(
            y.parse::<f64>().unwrap() + 5.0,
            104.0 + 36.0 * expected.row as f64,
            0.01,
        );
    }
}

#[test]
fn compiled_and_event_only_timelines_match_python() {
    let oracle = fixture();
    let scheduled = scheduled_program();
    let timeline = Timeline::from_schedule(&scheduled, 4).unwrap();
    assert_plot(&timeline, &oracle.compiled);
    let events = scheduled.events(4).unwrap();
    let timeline = Timeline::from_events(events.root_events()).unwrap();
    assert_plot(&timeline, &oracle.events);
    assert_plot(&Timeline::from_events(&[]).unwrap(), &oracle.empty);
}

#[test]
fn classical_marks_and_line_order_match_python() {
    let oracle = fixture();
    let events: Vec<_> = oracle
        .link_events
        .into_iter()
        .enumerate()
        .map(|(index, (kind, line, start, duration))| Event {
            kind: EventKind::Timed {
                kind,
                line,
                qudit: None,
                duration_cycles: Some(duration),
            },
            start_cycles: Some(start),
            shifts: Vec::new(),
            subtree_end: index + 1,
        })
        .collect();
    let timeline = Timeline::from_events(&events).unwrap();
    assert_plot(&timeline, &oracle.links);
    let named = timeline.with_labels(&BTreeMap::from([
        (TimelineLane::Line(2), "coupling q1-q2".into()),
        (TimelineLane::Link(3), "link decoder<&>".into()),
    ]));
    let svg = named.to_svg("feedback");
    assert!(svg.contains(">coupling q1-q2</text>"));
    assert!(svg.contains(">link decoder&lt;&amp;&gt;</text>"));
}

#[test]
fn a_native_classical_call_matches_python_with_the_exported_link_name() {
    let oracle = fixture();
    let mut document: serde_json::Value = serde_json::from_str(&target().canonical_json()).unwrap();
    let [link] = oracle.linked_control["links"]
        .as_array()
        .unwrap()
        .as_slice()
    else {
        panic!("expected one link");
    };
    let link_id = link["id"].as_i64().unwrap();
    let label = format!("link {}", link["name"].as_str().unwrap());
    document["control_system"] = oracle.linked_control;

    let target = Target::from_json(document.to_string()).unwrap();
    let kernel = Kernel::new("decode_and_drive", &target, |builder| {
        let mut decode = ClassicalFunction::new("decode", 60.0);
        decode.link = link_id as u32;
        decode.args = vec![ClassicalType::Bits(1)];
        decode.results = vec![ClassicalType::Bits(1)];
        let qudit = builder.qudit(3)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let pulse = builder.square(40, 0.05)?;
        let measured = builder.readout(&mut readout, pulse)?;
        let mut request =
            builder.submit_classical(&decode, &[ClassicalArgument::Measurements(&[measured])])?;
        let reply = builder.wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Bit(correction)] = reply.answers.as_slice() else {
            unreachable!("the callback returns one bit");
        };
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let pulse = builder.square(60, 0.1)?;
        builder.if_(*correction, |builder, correct| {
            if correct {
                builder.drive(&mut drive, pulse)?;
            }
            Ok(())
        })
    })
    .unwrap();
    let compiled = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let timeline = Timeline::from_schedule(&scheduled, 20)
        .unwrap()
        .with_labels(&BTreeMap::from([(TimelineLane::Link(link_id), label)]));
    assert_plot(&timeline, &oracle.linked);
}

fn repeated(trips: i64) -> Scheduled {
    let target = target();
    let kernel = Kernel::new("repeated", &target, |builder| {
        let qudit = builder.qudit(3)?;
        let mut drive = builder.drive_line(&qudit)?;
        let pulse = builder.square(40, 0.1)?;
        builder.repeat(0, trips, 1, |builder| builder.drive(&mut drive, pulse))
    })
    .unwrap();
    compile(
        &kernel,
        &CompileOptions {
            check_program_limits: false,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap()
}

#[test]
fn expansion_limits_cover_small_and_billion_trip_loops() {
    let small = repeated(3);
    let layout = Timeline::from_schedule(&small, 3).unwrap();
    let starts = layout
        .marks()
        .iter()
        .map(|mark| mark.start_cycles)
        .collect::<Vec<_>>();
    assert_eq!(starts, [0, 40, 80]);
    assert!(matches!(
        Timeline::from_schedule(&small, 2),
        Err(TimelineError::ExpansionLimit { limit: 2 })
    ));

    let huge = repeated(1_000_000_000);
    assert!(matches!(
        Timeline::from_schedule(&huge, 5),
        Err(TimelineError::ExpansionLimit { limit: 5 })
    ));
}

#[test]
fn raw_timeline_rejects_retained_and_invalid_spans() {
    let mut event = Event {
        kind: EventKind::Call {
            callee: "inner".into(),
            lines: vec![0],
        },
        start_cycles: Some(0),
        shifts: Vec::new(),
        subtree_end: 1,
    };
    assert!(matches!(
        Timeline::from_events(std::slice::from_ref(&event)),
        Err(TimelineError::StructuredSchedule)
    ));
    event.kind = EventKind::Timed {
        kind: "wait".into(),
        line: 0,
        qudit: None,
        duration_cycles: Some(1),
    };
    event.start_cycles = Some(i64::MAX);
    assert!(matches!(
        Timeline::from_events(std::slice::from_ref(&event)),
        Err(TimelineError::InvalidSpan)
    ));
    event.start_cycles = None;
    assert!(matches!(
        Timeline::from_events(&[event]),
        Err(TimelineError::UnscheduledEvent)
    ));
}
