// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs};

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, Event, EventKind, LoopMode, Schedule, Scheduled, Target, compile, kernel,
    viz::{Timeline, TimelineError, TimelineLane, TimelineMarkKind},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    compiled: Oracle,
    figure_size_inches: [f64; 2],
    events: Oracle,
    links: Oracle,
    linked: Oracle,
    linked_control: serde_json::Value,
    named: Oracle,
    named_control: serde_json::Value,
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
    #[kernel]
    fn two_lines() -> BuildResult<()> {
        let q3 = qudit(3)?;
        let q7 = qudit(7)?;
        let mut d0 = drive_line(&q3)?;
        let mut d1 = drive_line(&q7)?;
        let mut r0 = readout_line(&q3)?;
        let pulse = square(40, 0.1)?;
        drive(&mut d0, pulse)?;
        wait(&mut d1, 16)?;
        let pulse = gaussian(40, 0.1, 10.0)?;
        drive(&mut d1, pulse)?;
        sync(&mut d0, &mut r0)?;
        let pulse = square(100, 0.05)?;
        readout(&mut r0, pulse)?;
        Ok(())
    }
    let kernel = two_lines(&target).unwrap();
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
fn timeline_replaces_invalid_xml_characters_in_titles_and_labels() {
    let event = Event {
        start_cycles: Some(0),
        shifts: Vec::new(),
        subtree_end: 1,
        kind: EventKind::Timed {
            kind: "drive".into(),
            line: 2,
            qudit: None,
            duration_cycles: Some(1),
        },
    };
    let labels = BTreeMap::from([(TimelineLane::Line(2), "q₂\u{ffff}<drive>".into())]);
    let svg = Timeline::from_events(&[event])
        .unwrap()
        .with_labels(&labels)
        .to_svg("Pulse\0 & readout\u{b}");
    assert!(svg.contains("<title id=\"title\">Pulse� &amp; readout�</title>"));
    assert!(svg.contains("q₂�&lt;drive&gt;"));
}

#[test]
fn timeline_matches_the_requested_python_figure_size() {
    let oracle = fixture();
    let timeline = Timeline::from_schedule(&scheduled_program(), 4).unwrap();
    let title = &oracle.compiled.title;
    let [width, height] = oracle.figure_size_inches;
    let svg = timeline.to_svg_with_size(title, [width, height]).unwrap();
    let header = svg.lines().next().unwrap();
    assert_eq!(attr(header, "width"), format!("{width}in"));
    assert_eq!(attr(header, "height"), format!("{height}in"));
    assert_eq!(
        attr(header, "viewBox"),
        attr(timeline.to_svg(title).lines().next().unwrap(), "viewBox")
    );
    let path =
        std::env::temp_dir().join(format!("cudaq-pulse-timeline-{}.svg", std::process::id()));
    timeline
        .save_schedule_with_size(&path, title, [width, height])
        .unwrap();
    let saved = fs::read_to_string(&path).unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(saved, svg);
    for size in [
        [0.0, 1.0],
        [1.0, -1.0],
        [f64::NAN, 1.0],
        [1.0, f64::INFINITY],
    ] {
        assert!(matches!(
            timeline.to_svg_with_size(title, size),
            Err(TimelineError::InvalidFigureSize)
        ));
    }
}

#[test]
fn timeline_save_refuses_a_missing_output_folder() {
    let timeline = Timeline::from_events(&[]).unwrap();
    let folder = std::env::temp_dir().join(format!(
        "cudaq-pulse-timeline-missing-{}",
        std::process::id()
    ));
    assert!(!folder.exists());
    let path = folder.join("schedule.svg");
    for result in [
        timeline.save_schedule(&path, "Timeline"),
        timeline.save_schedule_with_size(&path, "Timeline", [8.0, 4.0]),
    ] {
        let Err(TimelineError::Io(error)) = result else {
            panic!("expected a missing-folder I/O error, got {result:?}");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(error.to_string().contains(&format!("{folder:?}")));
    }
    assert!(!folder.exists());
}

#[test]
fn timeline_save_preserves_the_non_directory_error() {
    let timeline = Timeline::from_events(&[]).unwrap();
    let file = std::env::temp_dir().join(format!(
        "cudaq-pulse-timeline-non-directory-{}",
        std::process::id()
    ));
    fs::File::create_new(&file).unwrap();
    let results = [file.join("schedule.svg"), file.join("nested/schedule.svg")].map(|path| {
        let expected = fs::write(&path, "").unwrap_err().raw_os_error();
        let outcomes = [
            timeline.save_schedule(&path, "Timeline"),
            timeline.save_schedule_with_size(&path, "Timeline", [8.0, 4.0]),
        ];
        (expected, outcomes)
    });
    fs::remove_file(file).unwrap();

    for (expected, outcomes) in results {
        for result in outcomes {
            let Err(TimelineError::Io(error)) = result else {
                panic!("expected a non-directory I/O error, got {result:?}");
            };
            assert_eq!(error.kind(), std::io::ErrorKind::NotADirectory);
            assert_eq!(error.raw_os_error(), expected);
        }
    }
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
    document["control_system"] = oracle.linked_control;

    let target = Target::from_json(document.to_string()).unwrap();
    let mut decode = ClassicalFunction::new("decode", 60.0);
    decode.link = link_id as u32;
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    #[kernel]
    fn decode_and_drive(decode: &ClassicalFunction) -> BuildResult<()> {
        let qudit = qudit(3)?;
        let mut output = drive_line(&qudit)?;
        let mut input = readout_line(&qudit)?;
        let pulse = square(40, 0.05)?;
        let measured = readout(&mut input, pulse)?;
        let mut request =
            submit_classical(decode, &[ClassicalArgument::Measurements(&[measured])])?;
        let reply = wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Bit(correction)] = reply.answers.as_slice() else {
            unreachable!("the callback returns one bit");
        };
        sync(&mut output, &mut input)?;
        let pulse = square(60, 0.1)?;
        if *correction {
            drive(&mut output, pulse)?;
        }
        Ok(())
    }
    let kernel = decode_and_drive(&target, &decode).unwrap();
    let compiled = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let timeline = Timeline::from_schedule(&scheduled, 20).unwrap();
    assert_plot(&timeline, &oracle.linked);
}

#[test]
fn each_per_controller_link_instance_matches_its_python_timeline_row() {
    let placement: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_usage_placement.json"
    ))
    .unwrap();
    let mut document = placement["target"].clone();
    // Match the off-board decoder used by the Python timeline regression.
    for controller in document["control_system"]["controllers"]
        .as_array_mut()
        .unwrap()
    {
        controller["limits"]
            .as_object_mut()
            .unwrap()
            .remove("processors");
    }

    #[kernel]
    fn two_rounds() -> BuildResult<()> {
        let mut decode = ClassicalFunction::new("_decode", 200.0);
        decode.args = vec![ClassicalType::Bits(1)];
        decode.results = vec![ClassicalType::F64];
        let left = qudit(0)?;
        let right = qudit(2)?;
        let mut left_input = readout_line(&left)?;
        let mut left_output = drive_line(&left)?;
        let mut right_input = readout_line(&right)?;
        let mut right_output = drive_line(&right)?;
        let probe = square(40, 0.1)?;
        let left = readout(&mut left_input, probe)?;
        let right = readout(&mut right_input, probe)?;

        let mut call = submit_classical(&decode, &[ClassicalArgument::Measurements(&[left])])?;
        let answer = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(amplitude)] = answer.answers.as_slice() else {
            unreachable!("decoder returns one amplitude");
        };
        drive(&mut left_output, square(8, amplitude.clone())?)?;

        let mut call = submit_classical(&decode, &[ClassicalArgument::Measurements(&[right])])?;
        let answer = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(amplitude)] = answer.answers.as_slice() else {
            unreachable!("decoder returns one amplitude");
        };
        drive(&mut right_output, square(8, amplitude.clone())?)
    }

    for per_controller in [false, true] {
        let control = &mut document["control_system"];
        control["links"][0]["per_controller"] = per_controller.into();
        // The compiler reads the per-controller flag from the native link tuple.
        control["native"]["links"][0][7] = per_controller.into();
        let target = Target::from_json(document.to_string()).unwrap();
        let scheduled = compile(
            &two_rounds(&target).unwrap(),
            &CompileOptions {
                schedule: Schedule::Asap,
                ..Default::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();

        let timeline = Timeline::from_schedule(&scheduled, 20).unwrap();
        let rows = |timeline: &Timeline| {
            timeline
                .rows()
                .iter()
                .enumerate()
                .filter(|(_, row)| matches!(row.lane, TimelineLane::Link(0)))
                .map(|(index, row)| (index, row.label.clone()))
                .collect::<Vec<_>>()
        };
        if per_controller {
            assert_eq!(
                rows(&timeline),
                [
                    (4, "link decoder@0".to_owned()),
                    (5, "link decoder@1".to_owned()),
                ]
            );
        } else {
            assert_eq!(rows(&timeline), [(4, "link decoder".to_owned())]);
        }
        let marks = |kind| {
            timeline
                .marks()
                .iter()
                .filter(|mark| mark.kind == kind)
                .map(|mark| (mark.start_cycles, mark.width_cycles, mark.row))
                .collect::<Vec<_>>()
        };
        // Cycle positions measured by the upstream Python timeline regression.
        assert_eq!(
            marks(TimelineMarkKind::Submit),
            [
                (40, 20, 4),
                if per_controller {
                    (40, 20, 5)
                } else {
                    (460, 20, 4)
                },
            ]
        );
        assert_eq!(
            marks(TimelineMarkKind::Answer),
            [
                (460, 0, 4),
                if per_controller {
                    (460, 0, 5)
                } else {
                    (880, 0, 4)
                },
            ]
        );

        let events = scheduled.events(20).unwrap();
        let raw = Timeline::from_events(events.root_events()).unwrap();
        assert_eq!(rows(&raw), [(4, "link 0".to_owned())]);
    }
}

#[test]
fn named_controller_output_matches_its_python_timeline_label() {
    #[kernel]
    fn named_line() -> BuildResult<()> {
        let qudit = qudit(3)?;
        let mut line = drive_line_named(&qudit, "auxiliary")?;
        let pulse = square(40, 0.1)?;
        drive(&mut line, pulse)
    }

    let oracle = fixture();
    let mut settings: serde_json::Value = serde_json::from_str(&target().canonical_json()).unwrap();
    settings["control_system"] = oracle.named_control;
    let target = Target::from_json(settings.to_string()).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let scheduled = compile(&named_line(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let timeline = Timeline::from_schedule(&scheduled, 8).unwrap();
    assert_plot(&timeline, &oracle.named);
}

fn repeated(trips: i64) -> Scheduled {
    let target = target();
    #[kernel]
    fn repeated(trips: i64) -> BuildResult<()> {
        let qudit = qudit(3)?;
        let mut output = drive_line(&qudit)?;
        let pulse = square(40, 0.1)?;
        repeat(0..trips, LoopMode::Recorded, {
            drive(&mut output, pulse)?;
        })
    }
    let kernel = repeated(&target, trips).unwrap();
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
