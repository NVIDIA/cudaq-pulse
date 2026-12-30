// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Layout and SVG rendering for scheduled pulses.
//!
//! `Timeline::from_schedule` reads a concrete program in clock cycles.
//! `Timeline::from_events` can also lay out an already expanded event table.
//! Scheduled programs supply physical line roles, carriers, and controller
//! names. Use custom labels to override the displayed names.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
    fs, io,
    path::Path,
};

use crate::{Error, Event, EventKind, Scheduled};

const TIME_LABEL: &str = "Time (clock cycles)";

/// The scheduled lane associated with a timeline row.
/// Pulse lines are ordered before the links that carry classical calls.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TimelineLane {
    /// Physical pulse line index.
    Line(i64),
    /// Classical controller link ID.
    Link(i64),
}

/// A label and lane, in their display order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimelineRow {
    /// The source of the events on this row.
    /// Each controller instance of a link shares the same lane ID.
    pub lane: TimelineLane,
    /// Visible text for the row.
    pub label: String,
}

/// The shape and color used for one scheduled event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimelineMarkKind {
    /// Drive pulse, shown in green.
    Drive,
    /// Readout or probe pulse, shown in magenta.
    Readout,
    /// Wait, shown as a hatched gray rectangle.
    Wait,
    /// Classical request, shown as a teal rectangle.
    Submit,
    /// Classical response, shown as a teal triangle.
    Answer,
}

impl TimelineMarkKind {
    /// RGB color in CSS notation.
    pub fn color(self) -> &'static str {
        match self {
            Self::Drive => "#5b8c00",
            Self::Readout => "#c2185b",
            Self::Wait => "#b8bdc2",
            Self::Submit | Self::Answer => "#00796b",
        }
    }
}

/// One bar or marker on a timeline.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimelineMark {
    /// Zero-based row in the layout.
    pub row: usize,
    /// Start coordinate in program-clock cycles.
    pub start_cycles: i64,
    /// The bar's width in cycles, or zero for an answer marker.
    pub width_cycles: i64,
    /// Rendering style.
    pub kind: TimelineMarkKind,
}

/// Failure to read, lay out, or save a schedule.
#[derive(Debug)]
pub enum TimelineError {
    /// A retained node needs expansion before it can be drawn.
    StructuredSchedule,
    /// Expanding this schedule exceeds the requested limit.
    ExpansionLimit {
        /// Maximum number of expanded events allowed by the caller.
        limit: usize,
    },
    /// An event is missing its concrete time.
    UnscheduledEvent,
    /// An event has a negative duration or its end overflows.
    InvalidSpan,
    /// A requested figure dimension is zero, negative, or non-finite.
    InvalidFigureSize,
    /// The underlying schedule could not be read.
    Schedule(Error),
    /// The SVG could not be written.
    Io(io::Error),
}

impl fmt::Display for TimelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StructuredSchedule => f.write_str("the timeline needs expanded schedule events"),
            Self::ExpansionLimit { limit } => {
                write!(
                    f,
                    "timeline expansion exceeds the limit of {limit} events or loop iterations"
                )
            }
            Self::UnscheduledEvent => f.write_str("the program has an unscheduled event"),
            Self::InvalidSpan => f.write_str("the program has an invalid event span"),
            Self::InvalidFigureSize => {
                f.write_str("figure width and height must be positive finite numbers of inches")
            }
            Self::Schedule(error) => error.fmt(f),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for TimelineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Schedule(error) => Some(error),
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

/// An owned timeline layout in clock cycles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Timeline {
    rows: Vec<TimelineRow>,
    marks: Vec<TimelineMark>,
    end_cycles: i64,
}

impl Timeline {
    /// Lay out a list of concrete events using numbered line and link labels.
    pub fn from_events(events: &[Event]) -> Result<Self, TimelineError> {
        Self::layout(events, None, usize::MAX)
    }

    /// Lay out a concrete schedule with line roles and qudits.
    ///
    /// `max_events` bounds loop expansion, including loops without timed
    /// events. Retained calls require an already expanded schedule.
    /// Each active instance of a per-controller link gets its own row.
    #[doc = include_str!("python_links/viz/Timeline/from_schedule.md")]
    pub fn from_schedule(schedule: &Scheduled, max_events: usize) -> Result<Self, TimelineError> {
        let retained = schedule.events(-1).map_err(TimelineError::Schedule)?;
        let root = retained.root_events();
        let too_large = || TimelineError::ExpansionLimit { limit: max_events };
        let Some(cost) = expansion_cost(root, 0, root.len())? else {
            return Err(too_large());
        };
        if cost > max_events {
            return Err(too_large());
        }

        // Only walk all occurrences after checking the retained schedule.
        let concrete;
        let events = if root
            .iter()
            .any(|event| matches!(event.kind, EventKind::Loop { .. }))
        {
            let limit = i64::try_from(max_events).unwrap_or(i64::MAX);
            concrete = schedule.events(limit).map_err(TimelineError::Schedule)?;
            concrete.root_events()
        } else {
            root
        };
        Self::layout(events, Some(schedule), max_events)
    }

    /// Use the labels supplied by the caller for known line or link IDs.
    ///
    /// This can name rows in a standalone event table or override the labels
    /// taken from a compiled schedule. An override applies to every row
    /// with that lane ID.
    pub fn with_labels(mut self, labels: &BTreeMap<TimelineLane, String>) -> Self {
        for row in &mut self.rows {
            if let Some(label) = labels.get(&row.lane) {
                row.label.clone_from(label);
            }
        }
        self
    }

    /// The pulse and classical link rows in display order.
    pub fn rows(&self) -> &[TimelineRow] {
        &self.rows
    }

    /// The marks in layout order. Per-controller link marks follow the
    /// order of the concrete classical call report.
    pub fn marks(&self) -> &[TimelineMark] {
        &self.marks
    }

    /// Horizontal axis limits including the schedule plot's margins.
    pub fn axis_cycles(&self) -> [f64; 2] {
        let end = self.end_cycles as f64;
        [-0.02 * end, 1.05 * end]
    }

    fn layout(
        events: &[Event],
        schedule: Option<&Scheduled>,
        max_events: usize,
    ) -> Result<Self, TimelineError> {
        let per_controller: BTreeSet<_> = schedule
            .into_iter()
            .flat_map(|schedule| schedule.target().native_control().per_controller_links())
            .collect();
        let mut lanes = BTreeSet::new();
        let mut marks = Vec::new();
        let mut last_end = None;
        let mut span_count = 0;
        let mut add_span = |key, kind: &str, start: i64, width: i64| {
            if span_count == max_events {
                return Err(TimelineError::ExpansionLimit { limit: max_events });
            }
            span_count += 1;
            let end = start
                .checked_add(width)
                .filter(|_| width >= 0)
                .ok_or(TimelineError::InvalidSpan)?;
            last_end = Some(last_end.map_or(end, |last: i64| last.max(end)));
            lanes.insert(key);

            let (style, width) = match kind {
                "drive" => (TimelineMarkKind::Drive, width),
                "readout" | "probe" => (TimelineMarkKind::Readout, width),
                "wait" if width > 0 => (TimelineMarkKind::Wait, width),
                "submit" => (TimelineMarkKind::Submit, width.max(1)),
                "answer" => (TimelineMarkKind::Answer, 0),
                _ => return Ok(()),
            };
            marks.push((key, start, width, style));
            Ok(())
        };
        for event in events {
            let EventKind::Timed {
                kind,
                line,
                duration_cycles,
                ..
            } = &event.kind
            else {
                return Err(TimelineError::StructuredSchedule);
            };
            let start = event.start_cycles.ok_or(TimelineError::UnscheduledEvent)?;
            let width = duration_cycles.ok_or(TimelineError::UnscheduledEvent)?;
            let lane = match kind.as_str() {
                "submit" | "answer" if per_controller.contains(line) => continue,
                "submit" | "answer" => TimelineLane::Link(*line),
                _ => TimelineLane::Line(*line),
            };
            add_span((lane, None), kind, start, width)?;
        }
        if let Some(schedule) = schedule
            && !per_controller.is_empty()
        {
            // Only the concrete report associates submits and takes with a controller.
            for entry in schedule
                .classical_report()
                .map_err(TimelineError::Schedule)?
            {
                let call = entry.call;
                if !per_controller.contains(&call.link) {
                    continue;
                }
                let key = (TimelineLane::Link(call.link), call.controller);
                let start = call.submit_cycles.ok_or(TimelineError::UnscheduledEvent)?;
                let width = call
                    .submit_duration_cycles
                    .ok_or(TimelineError::UnscheduledEvent)?;
                add_span(key, "submit", start, width)?;
                if let Some(taken) = call.taken_cycles {
                    add_span(key, "answer", taken, 0)?;
                }
            }
        }

        let lines = match schedule {
            Some(schedule) if !lanes.is_empty() => schedule
                .timeline_line_labels()
                .map_err(TimelineError::Schedule)?,
            _ => Vec::new(),
        };
        let row_by_lane: BTreeMap<_, _> = lanes.iter().copied().zip(0..).collect();
        let rows = lanes
            .into_iter()
            .map(|(lane, controller)| TimelineRow {
                lane,
                label: match lane {
                    TimelineLane::Line(index) => usize::try_from(index)
                        .ok()
                        .and_then(|index| lines.get(index))
                        .cloned()
                        .unwrap_or_else(|| format!("line {index}")),
                    TimelineLane::Link(index) => {
                        let name = schedule.and_then(|schedule| schedule.link_names().get(&index));
                        let mut label = match name {
                            Some(name) => format!("link {name}"),
                            None => format!("link {index}"),
                        };
                        if let Some(controller) = controller {
                            write!(label, "@{controller}").unwrap();
                        }
                        label
                    }
                },
            })
            .collect();
        let marks = marks
            .into_iter()
            .map(|(lane, start_cycles, width_cycles, kind)| TimelineMark {
                row: row_by_lane[&lane],
                start_cycles,
                width_cycles,
                kind,
            })
            .collect();
        Ok(Self {
            rows,
            marks,
            end_cycles: last_end.unwrap_or(100),
        })
    }

    /// Render the layout as a standalone SVG with a title and cycle axis.
    pub fn to_svg(&self, title: &str) -> String {
        self.render_svg(title, None)
    }

    /// Render a standalone SVG with the given width and height in inches.
    ///
    /// Both dimensions must be positive and finite. The SVG view box scales
    /// to fit the requested figure size.
    pub fn to_svg_with_size(&self, title: &str, size: [f64; 2]) -> Result<String, TimelineError> {
        check_figure_size(size)?;
        Ok(self.render_svg(title, Some(size)))
    }

    fn render_svg(&self, title: &str, size: Option<[f64; 2]>) -> String {
        let plot = SvgPlot::new(self);
        let title = xml_text(title);
        let height = plot.bottom + 62;
        let size = size
            .map(|[width, height]| format!(r#" width="{width}in" height="{height}in""#))
            .unwrap_or_default();
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg"{size} viewBox="0 0 960 {height}" role="img" aria-labelledby="title">
<title id="title">{title}</title>
"#
        );
        svg.push_str(WAIT_PATTERN);
        svg.push_str(r##"<g font-family="sans-serif" font-size="13" fill="#1a1a1a">"##);
        writeln!(
            svg,
            r#"<text x="480" y="27" text-anchor="middle" font-size="18">{title}</text>"#
        )
        .unwrap();
        SvgPlot::legend(
            &mut svg,
            self.rows
                .iter()
                .any(|row| matches!(row.lane, TimelineLane::Link(_))),
        );
        plot.grid(&mut svg, self.end_cycles, self.rows.len().max(1));
        for (index, row) in self.rows.iter().enumerate() {
            let y = plot.row_center(index) + 5.0;
            let label = xml_text(&row.label);
            writeln!(
                svg,
                r#"<text x="158" y="{y}" text-anchor="end">{label}</text>"#
            )
            .unwrap();
        }
        for mark in &self.marks {
            plot.mark(&mut svg, mark);
        }
        svg.push_str(
            "</g>
</svg>
",
        );
        svg
    }

    /// Write SVG text to the named file. The parent folder must already exist.
    pub fn save_schedule(&self, path: impl AsRef<Path>, title: &str) -> Result<(), TimelineError> {
        self.save_svg(path.as_ref(), title, None)
    }

    /// Write SVG text with the given figure size in inches to the named file.
    /// The parent folder must already exist.
    #[doc = include_str!("python_links/viz/Timeline/save_schedule_with_size.md")]
    pub fn save_schedule_with_size(
        &self,
        path: impl AsRef<Path>,
        title: &str,
        size: [f64; 2],
    ) -> Result<(), TimelineError> {
        check_figure_size(size)?;
        self.save_svg(path.as_ref(), title, Some(size))
    }

    fn save_svg(
        &self,
        path: &Path,
        title: &str,
        size: Option<[f64; 2]>,
    ) -> Result<(), TimelineError> {
        check_schedule_parent(path)?;
        fs::write(path, self.render_svg(title, size)).map_err(TimelineError::Io)
    }
}

fn check_figure_size(size: [f64; 2]) -> Result<(), TimelineError> {
    if size.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(TimelineError::InvalidFigureSize);
    }
    Ok(())
}

fn check_schedule_parent(path: &Path) -> Result<(), TimelineError> {
    let Some(folder) = path
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
    else {
        return Ok(());
    };
    match fs::metadata(folder) {
        // For an existing file parent, let the write return the native error.
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            Err(TimelineError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("save_schedule(): folder {folder:?} does not exist; create it first"),
            )))
        }
        Err(error) => Err(TimelineError::Io(error)),
    }
}

// Empty loops still cost one walk per iteration. Refuse huge or unresolved
// schedules before asking the native walk to expand them.
fn expansion_cost(
    events: &[Event],
    mut index: usize,
    end: usize,
) -> Result<Option<usize>, TimelineError> {
    let mut total = 0_usize;
    while index < end {
        let event = &events[index];
        let cost = match event.kind {
            EventKind::Timed { .. } => Some(1),
            EventKind::Loop { trips: 0 } => Some(0),
            EventKind::Loop { trips } => {
                let body = expansion_cost(events, index + 1, event.subtree_end)?;
                body.and_then(|cost| cost.max(1).checked_mul(trips as usize))
            }
            EventKind::Call { .. } => return Err(TimelineError::StructuredSchedule),
        };
        let Some(next) = cost.and_then(|cost| total.checked_add(cost)) else {
            return Ok(None);
        };
        total = next;
        index = event.subtree_end;
    }
    Ok(Some(total))
}

const WAIT_PATTERN: &str = r##"<defs>
<pattern id="wait" patternUnits="userSpaceOnUse" width="5" height="5">
<rect width="5" height="5" fill="#b8bdc2" fill-opacity="0.3"/>
<path d="M-1 1L1 -1M0 5L5 0M4 6L6 4" stroke="#b8bdc2"/>
</pattern>
</defs>
"##;

struct SvgPlot {
    min_cycle: f64,
    scale: f64,
    bottom: usize,
}

impl SvgPlot {
    const LEFT: f64 = 170.0;
    const WIDTH: f64 = 760.0;
    const TOP: usize = 86;
    const ROW_HEIGHT: usize = 36;

    fn new(timeline: &Timeline) -> Self {
        let [min_cycle, max_cycle] = timeline.axis_cycles();
        Self {
            min_cycle,
            scale: Self::WIDTH / (max_cycle - min_cycle).max(1.0),
            bottom: Self::TOP + Self::ROW_HEIGHT * timeline.rows.len().max(1),
        }
    }

    fn x(&self, cycle: f64) -> f64 {
        Self::LEFT + (cycle - self.min_cycle) * self.scale
    }

    fn row_center(&self, index: usize) -> f64 {
        (Self::TOP + Self::ROW_HEIGHT * index + Self::ROW_HEIGHT / 2) as f64
    }

    fn legend(svg: &mut String, has_links: bool) {
        let entries = [
            ("Drive", TimelineMarkKind::Drive),
            ("Readout", TimelineMarkKind::Readout),
            ("Wait", TimelineMarkKind::Wait),
            ("Classical call", TimelineMarkKind::Submit),
        ];
        let count = if has_links {
            entries.len()
        } else {
            entries.len() - 1
        };
        let left = if has_links { 596 } else { 678 };
        let mut x = left;
        for (label, kind) in entries.into_iter().take(count) {
            let fill = kind.fill();
            writeln!(
                svg,
                r##"<rect x="{x}" y="52" width="13" height="11" fill="{fill}"/>
<text x="{}" y="62" fill="#5c636a">{label}</text>"##,
                x + 18,
            )
            .unwrap();
            x += 82;
        }
    }

    fn grid(&self, svg: &mut String, end_cycles: i64, row_count: usize) {
        let left = Self::LEFT;
        let width = Self::WIDTH;
        let top = Self::TOP;
        for row in 0..=row_count {
            let y = top + row * Self::ROW_HEIGHT;
            writeln!(svg, r##"<path d="M{left} {y}h{width}" stroke="#e8e8e8"/>"##).unwrap();
        }
        let bottom = self.bottom;
        let tick_count = end_cycles.clamp(0, 5);
        for tick in 0..=tick_count {
            let cycle = end_cycles as f64 * tick as f64 / tick_count.max(1) as f64;
            let x = self.x(cycle);
            writeln!(
                svg,
                r##"<path d="M{x:.2} {top}V{bottom}" stroke="#e8e8e8"/>
<text x="{x:.2}" y="{}" text-anchor="middle" fill="#5c636a">{cycle:.0}</text>"##,
                bottom + 18,
            )
            .unwrap();
        }
        writeln!(
            svg,
            r##"<path d="M{left} {bottom}h{width}" stroke="#b8bdc2"/>
<text x="550" y="{}" text-anchor="middle" fill="#5c636a">{TIME_LABEL}</text>"##,
            bottom + 40,
        )
        .unwrap();
    }

    fn mark(&self, svg: &mut String, mark: &TimelineMark) {
        let x = self.x(mark.start_cycles as f64);
        let y = self.row_center(mark.row);
        let fill = mark.kind.fill();
        if mark.kind == TimelineMarkKind::Answer {
            writeln!(
                svg,
                r#"<path class="answer" d="M{:.2} {}h10l-5 10z" fill="{fill}"/>"#,
                x - 5.0,
                y - 5.0,
            )
            .unwrap();
            return;
        }

        let row_height = Self::ROW_HEIGHT as f64;
        let (height, edge, opacity) = match mark.kind {
            TimelineMarkKind::Wait => (row_height * 0.44, "none", "1"),
            TimelineMarkKind::Submit => (row_height * 0.6, "white", "1"),
            _ => (row_height * 0.6, "white", "0.9"),
        };
        let y = y - height / 2.0;
        let width = mark.width_cycles as f64 * self.scale;
        writeln!(
            svg,
            r#"<rect class="event" x="{x:.2}" y="{y:.2}" width="{width:.2}" height="{height:.2}" fill="{fill}" stroke="{edge}" stroke-width="0.8" opacity="{opacity}"/>"#,
        ).unwrap();
    }
}

impl TimelineMarkKind {
    fn fill(self) -> &'static str {
        if self == Self::Wait {
            "url(#wait)"
        } else {
            self.color()
        }
    }
}

fn xml_text(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '\u{0}'..='\u{8}'
            | '\u{b}'..='\u{c}'
            | '\u{e}'..='\u{1f}'
            | '\u{fffe}'
            | '\u{ffff}' => {
                // These code points are not valid even as references in XML 1.0.
                escaped.push('\u{fffd}');
            }
            _ => escaped.push(ch),
        }
    }
    escaped
}
