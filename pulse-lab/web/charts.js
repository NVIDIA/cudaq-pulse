// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export function formatValue(value, digits = 7) {
  if (value === undefined || value === null) return "—";
  if (typeof value === "number") return Number(value.toPrecision(digits)).toString();
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function option(value, label, selected = false) {
  return new Option(label, String(value), selected, selected);
}

export function coordinates(result) {
  return result.display_point ?? result.point ?? {};
}

export function metricKeys(points) {
  return [...new Set(points.flatMap(point => {
    return Object.entries(point.metrics ?? {})
      .filter(([, value]) => typeof value === "number" && Number.isFinite(value))
      .map(([key]) => key);
  }))];
}

function uniqueValues(points, key) {
  return [...new Set(points.map(point => coordinates(point)[key]).filter(value => value !== undefined))]
    .sort((a, b) => typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b)));
}

function axisCoordinates(axis, points) {
  if (!axis) return [];
  return Array.isArray(axis.samples) ? axis.samples : uniqueValues(points, axis.name);
}

function limitTicks(values, maximum) {
  const count = Math.min(values.length, maximum);
  if (count < 2) return count ? [0] : [];
  return Array.from({ length: count }, (_, index) => Math.round(index * (values.length - 1) / (count - 1)));
}

const colors = [[15, 26, 43], [22, 45, 70], [31, 68, 100], [43, 91, 127], [59, 115, 151],
  [83, 139, 174], [112, 164, 194], [147, 189, 213], [184, 214, 230], [222, 237, 246]];

const tickFractions = [0, 0.25, 0.5, 0.75, 1];

export function instrumentKey(label, kind) {
  const key = element("span", "instrument-key", label);
  key.dataset.mark = kind;
  return key;
}

export function chartReadout(label, value) {
  const pair = element("span", "instrument-readout-item");
  pair.append(element("span", "", label), element("strong", "", value));
  return pair;
}

function ramp(value) {
  const index = Math.min(colors.length - 1, Math.max(0, Math.floor(value * colors.length)));
  return "rgb(" + colors[index].join(",") + ")";
}

function chartLabel(axis) {
  if (!axis) return "Point";
  return axis.unit ? axis.label + " (" + axis.unit + ")" : axis.label;
}

function showTable(container, points, axes, metric, selectPoint, selected) {
  const wrapper = element("div", "table-wrap");
  const table = element("table", "result-table");
  const head = table.createTHead().insertRow();
  for (const title of ["Point", ...axes.map(chartLabel), metric || "Metrics"]) {
    const cell = element("th", "", title);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  points.forEach(point => {
    const row = body.insertRow();
    const button = element("button", "link-button", String(point.index + 1));
    if (point.index === selected) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => selectPoint(point.index));
    row.insertCell().append(button);
    axes.forEach(axis => {
      row.insertCell().textContent = formatValue(coordinates(point)[axis.name]);
    });
    row.insertCell().textContent = formatValue(metric ? point.metrics?.[metric] : point.metrics);
  });
  wrapper.append(table);
  container.append(wrapper);
}

export function showSweep(container, options) {
  const { points, axes: inputAxes, metric, selectPoint, selected, slices = {}, selectSlice, comparePoints } = options;
  if (!points.length) {
    const empty = element("div", "empty");
    empty.append(element("p", "", "Run a sweep to see its results and inspect individual points."));
    container.replaceChildren(empty);
    return () => {};
  }
  const axes = inputAxes.map(axis => ({ ...axis, label: axis.label || axis.name }));
  const figure = element("figure", "chart-block instrument-chart");
  const tools = element("figcaption", "instrument-tools");
  const key = element("div", "instrument-legend");
  const controls = element("div", "chart-controls");
  const plotted = axes.slice(0, 2);
  const activeSlices = {};
  for (const axis of axes.slice(2)) {
    const values = axisCoordinates(axis, points);
    const selectedSlice = slices[axis.name] ?? values[0];
    activeSlices[axis.name] = selectedSlice;
    const label = element("label", "", chartLabel(axis));
    const selector = element("select");
    values.forEach((value, index) => selector.append(option(index, formatValue(value), value === selectedSlice)));
    selector.addEventListener("change", () => selectSlice(axis.name, values[Number(selector.value)]));
    label.append(selector);
    controls.append(label);
  }
  const visiblePoints = points.filter(point => {
    return Object.entries(activeSlices).every(([key, value]) => coordinates(point)[key] === value);
  });
  const selectedOption = visiblePoints.find(point => point.index === selected);
  const pointLabel = element("label", "", "Point");
  const pointSelector = element("select");
  if (!selectedOption) pointSelector.append(option("", "Select a point", true));
  for (const point of visiblePoints) {
    const bindings = plotted.map(axis => formatValue(coordinates(point)[axis.name])).join(" · ");
    pointSelector.append(option(point.index, bindings ? "#" + (point.index + 1) + " · " + bindings : "#" + (point.index + 1), point.index === selected));
  }
  pointSelector.addEventListener("change", () => {
    if (pointSelector.value !== "") selectPoint(Number(pointSelector.value));
  });
  pointLabel.append(pointSelector);
  controls.append(pointLabel);
  const canvas = element("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", (metric || "Sweep results") + " by " + plotted.map(chartLabel).join(" and ") + ". Use the point menu to inspect a cell.");
  const showPlot = Boolean(metric && plotted.length);
  const readout = element("div", "instrument-readout");
  function inspect(point) {
    const coord = point && coordinates(point);
    const value = point?.metrics?.[metric];
    readout.replaceChildren();
    if (!point) {
      readout.append(element("span", "", "Select a point to inspect its measurements."));
      return;
    }
    readout.append(chartReadout("Point", "#" + (point.index + 1)), ...axes.map(axis => {
      return chartReadout(axis.label, formatValue(coord[axis.name]) + (axis.unit ? " " + axis.unit : ""));
    }));
    if (metric) readout.append(chartReadout(metric, formatValue(value)));
  }
  tools.append(key, controls);
  figure.append(tools);
  if (showPlot) {
    if (plotted.length === 1) key.append(instrumentKey(metric, "observed"));
    if (plotted.length === 2) key.append(instrumentKey(metric, "heatmap"));
    if (comparePoints?.length) key.append(instrumentKey("Shared point", "comparison"));
    figure.append(canvas);
  }
  inspect(selectedOption);
  figure.append(readout);
  const details = element("details", "result-data");
  details.append(element("summary", "", "Point table"));
  details.open = !showPlot;
  if (details.open) showTable(details, visiblePoints, axes, metric, selectPoint, selected);
  details.addEventListener("toggle", () => {
    if (details.open && details.childElementCount === 1) showTable(details, visiblePoints, axes, metric, selectPoint, selected);
  });
  figure.append(details);
  container.replaceChildren(figure);
  const horizontal = axisCoordinates(plotted[0], visiblePoints);
  const vertical = axisCoordinates(plotted[1], visiblePoints);
  const horizontalIndex = new Map(horizontal.map((value, index) => [value, index]));
  const verticalIndex = new Map(vertical.map((value, index) => [value, index]));
  const other = new Set((comparePoints ?? []).map(point => {
    return JSON.stringify(axes.map(axis => coordinates(point)[axis.name]));
  }));
  let layout = null;

  function draw() {
    if (!canvas.isConnected || !canvas.clientWidth || !canvas.clientHeight) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(ratio, ratio);
    const style = getComputedStyle(container);
    const textColor = style.getPropertyValue("--dim").trim() || "#ababab";
    const ink = style.getPropertyValue("--ink").trim() || "#ffffff";
    const border = style.getPropertyValue("--border").trim() || "#383838";
    const accent = style.getPropertyValue("--accent").trim() || "#76b900";
    const x = vertical.length ? 80 : 65;
    const y = 19;
    const plotWidth = Math.max(width - x - (vertical.length ? 74 : 25), 30);
    const plotHeight = Math.max(height - y - 49, 25);
    const columnWidth = plotWidth / horizontal.length;
    const rowHeight = vertical.length ? plotHeight / vertical.length : plotHeight;
    const numericAxis = !vertical.length && horizontal.length > 1 && horizontal.every(Number.isFinite);
    const [axisMin, axisMax] = numericAxis ? horizontal.reduce(([min, max], value) => [Math.min(min, value), Math.max(max, value)], [Infinity, -Infinity]) : [];
    const inset = 13;
    const columnCenter = index => numericAxis && axisMax > axisMin
      ? x + inset + (horizontal[index] - axisMin) * (plotWidth - 2 * inset) / (axisMax - axisMin)
      : x + (index + 0.5) * columnWidth;
    const values = visiblePoints.map(point => point.metrics?.[metric]).filter(Number.isFinite);
    if (!values.length || !horizontal.length) {
      layout = null;
      context.fillStyle = textColor;
      context.font = "12px sans-serif";
      context.textAlign = "center";
      context.fillText("No measured values in this slice", width / 2, height / 2);
      return;
    }
    const lower = values.reduce((a, b) => Math.min(a, b));
    const upper = values.reduce((a, b) => Math.max(a, b));
    const margin = upper === lower ? Math.max(Math.abs(upper) * 0.1, 1e-9) : 0;
    const normalized = value => (value - lower + margin) / (upper - lower + 2 * margin);
    const pointsByCell = new Map();
    context.font = "11px monospace";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.strokeStyle = border;
    if (!vertical.length) {
      context.strokeRect(x, y, plotWidth, plotHeight);
      for (const t of tickFractions) {
        const py = y + (1 - t) * plotHeight;
        context.beginPath();
        context.moveTo(x, py);
        context.lineTo(x + plotWidth, py);
        context.stroke();
        context.fillStyle = textColor;
        context.textAlign = "right";
        context.fillText(formatValue(lower - margin + t * (upper - lower + 2 * margin), 4), x - 8, py);
      }
    }
    const rendered = [];
    for (const point of visiblePoints) {
      const value = point.metrics?.[metric];
      if (!Number.isFinite(value)) continue;
      const coord = coordinates(point);
      const column = horizontalIndex.get(coord[plotted[0]?.name]) ?? -1;
      const row = vertical.length ? vertical.length - 1 - (verticalIndex.get(coord[plotted[1]?.name]) ?? -1) : 0;
      if (column < 0 || row < 0 || (vertical.length && row >= vertical.length)) continue;
      const left = x + column * columnWidth;
      const top = y + row * rowHeight;
      const cx = columnCenter(column);
      const cy = vertical.length ? top + rowHeight / 2 : y + (1 - normalized(value)) * plotHeight;
      pointsByCell.set(column + ":" + row, point);
      rendered.push({ point, left, top, cx, cy, value });
      if (vertical.length) {
        context.fillStyle = ramp(normalized(value));
        context.fillRect(left, top, columnWidth, rowHeight);
      }
    }
    if (!vertical.length && rendered.length) {
      rendered.sort((left, right) => left.cx - right.cx);
      context.strokeStyle = accent;
      context.lineWidth = 1.6;
      context.beginPath();
      rendered.forEach(({ cx, cy }, index) => index ? context.lineTo(cx, cy) : context.moveTo(cx, cy));
      context.stroke();
    }
    const chosen = rendered.find(({ point }) => point.index === selected);
    for (const { point, cx, cy } of rendered) {
      const overlap = other.has(JSON.stringify(axes.map(axis => coordinates(point)[axis.name])));
      if (!vertical.length || overlap) {
        context.fillStyle = overlap ? (vertical.length ? "#ffffff" : ink) : accent;
        context.beginPath();
        context.arc(cx, cy, overlap ? 2 : 3, 0, Math.PI * 2);
        context.fill();
      }
    }
    if (chosen) {
      context.strokeStyle = vertical.length ? "#ffffff" : ink;
      context.lineWidth = 1;
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(chosen.cx, y);
      context.lineTo(chosen.cx, y + plotHeight);
      if (vertical.length) {
        context.moveTo(x, chosen.cy);
        context.lineTo(x + plotWidth, chosen.cy);
      }
      context.stroke();
      context.setLineDash([]);
      context.lineWidth = 1.8;
      if (vertical.length && columnWidth > 8 && rowHeight > 8) {
        context.strokeStyle = "#141414";
        context.strokeRect(chosen.left + 1, chosen.top + 1, columnWidth - 2, rowHeight - 2);
        context.strokeStyle = "#ffffff";
        context.strokeRect(chosen.left + 2.5, chosen.top + 2.5, columnWidth - 5, rowHeight - 5);
      } else {
        context.beginPath();
        context.arc(chosen.cx, chosen.cy, 5.5, 0, Math.PI * 2);
        context.stroke();
      }
    }
    context.fillStyle = textColor;
    context.textAlign = "center";
    const maximumTicks = Math.max(2, Math.floor(plotWidth / 78));
    if (numericAxis && axisMax > axisMin) {
      const ticks = maximumTicks < 5 ? [0, 0.5, 1] : tickFractions;
      for (const fraction of ticks) {
        context.fillText(formatValue(axisMin + (axisMax - axisMin) * fraction, 4), x + inset + fraction * (plotWidth - 2 * inset), y + plotHeight + 11);
      }
    } else {
      for (const tick of limitTicks(horizontal, maximumTicks)) {
        context.fillText(formatValue(horizontal[tick], 4), columnCenter(tick), y + plotHeight + 11);
      }
    }
    context.fillStyle = ink;
    context.font = "12px sans-serif";
    context.fillText(chartLabel(plotted[0]), x + plotWidth / 2, height - 13, plotWidth);
    if (vertical.length) {
      context.font = "11px monospace";
      context.textAlign = "right";
      context.fillStyle = textColor;
      for (const tick of limitTicks(vertical, Math.max(2, Math.floor(plotHeight / 44)))) {
        context.fillText(formatValue(vertical[tick], 4), x - 8, y + (vertical.length - 0.5 - tick) * rowHeight);
      }
      context.save();
      context.translate(16, y + plotHeight / 2);
      context.rotate(-Math.PI / 2);
      context.textAlign = "center";
      context.fillStyle = ink;
      context.font = "12px sans-serif";
      context.fillText(chartLabel(plotted[1]), 0, 0, plotHeight);
      context.restore();
      const scaleX = x + plotWidth + 13;
      const bands = margin ? 1 : colors.length;
      for (let band = 0; band < bands; band++) {
        context.fillStyle = ramp(1 - (band + 0.5) / bands);
        const top = Math.round(band * plotHeight / bands);
        const bottom = Math.round((band + 1) * plotHeight / bands);
        context.fillRect(scaleX, y + top, 9, bottom - top);
      }
      context.textAlign = "left";
      context.fillStyle = textColor;
      const ticks = margin ? [0.5] : [0, 0.5, 1];
      for (const tick of ticks) {
        const ty = y + Math.max(3, Math.min(plotHeight - 3, (1 - tick) * plotHeight));
        context.fillText(formatValue(lower + tick * (upper - lower), 3), scaleX + 14, ty);
      }
    }
    layout = { x, y, plotWidth, plotHeight, columnWidth, rowHeight, pointsByCell, line: numericAxis ? rendered : null };
  }
  function pointAt(event) {
    if (!layout) return null;
    const bounds = canvas.getBoundingClientRect();
    const px = event.clientX - bounds.left - layout.x;
    const py = event.clientY - bounds.top - layout.y;
    if (px < 0 || py < 0 || px >= layout.plotWidth || py >= layout.plotHeight) return null;
    if (layout.line?.length) {
      const location = px + layout.x;
      let low = 0;
      let high = layout.line.length - 1;
      while (low < high) {
        const middle = Math.floor((low + high) / 2);
        const boundary = (layout.line[middle].cx + layout.line[middle + 1].cx) / 2;
        if (location <= boundary) high = middle;
        else low = middle + 1;
      }
      return layout.line[low].point;
    }
    return layout.pointsByCell.get(Math.floor(px / layout.columnWidth) + ":" + Math.floor(py / layout.rowHeight));
  }
  let hovered = selectedOption;
  canvas.addEventListener("pointermove", event => {
    const point = pointAt(event) ?? selectedOption;
    if (hovered === point) return;
    hovered = point;
    inspect(point);
  });
  canvas.addEventListener("pointerleave", () => {
    hovered = selectedOption;
    inspect(selectedOption);
  });
  canvas.addEventListener("click", event => {
    const point = pointAt(event);
    if (point) selectPoint(point.index);
  });
  let observer;
  if (canvas.isConnected) {
    observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();
  }
  return () => observer?.disconnect();
}

export function scheduleEvents(schedule) {
  if (!schedule) return [];
  const events = Array.isArray(schedule) ? schedule : schedule.events ?? schedule.instructions ?? [];
  return events.map((event, index) => {
    const tickNs = schedule.tick_ns ?? schedule.clock_period_ns;
    const rawStart = event.start_tick ?? event.start_cycle ?? event.start_ticks ?? event.start_cycles ?? event.start;
    const rawDuration = event.duration_ticks ?? event.duration_cycles ?? event.duration;
    const start = event.start_ns ?? (Number.isFinite(tickNs) && Number.isFinite(rawStart) ? rawStart * tickNs : rawStart);
    const duration = event.duration_ns ?? (Number.isFinite(tickNs) && Number.isFinite(rawDuration) ? rawDuration * tickNs : rawDuration);
    const rawEnd = event.end_tick ?? event.end_cycle ?? event.end_ticks ?? event.end_cycles ?? event.end;
    const end = event.end_ns ?? (Number.isFinite(tickNs) && Number.isFinite(rawEnd) ? rawEnd * tickNs : rawEnd);
    const explicitNs = [event.start_ns, event.end_ns, event.duration_ns, tickNs].some(Number.isFinite);
    const kind = event.kind ?? event.operation ?? event.op ?? event.type ?? "event";
    const startValue = Number.isFinite(start) ? start : 0;
    return {
      event, index, kind: String(kind),
      name: String(event.label ?? event.name ?? kind),
      lane: String(event.channel ?? event.lane ?? event.line ?? event.site ?? event.resource ?? "program"),
      timed: Number.isFinite(start),
      start: startValue,
      duration: Number.isFinite(duration) ? duration : Number.isFinite(end) ? Math.max(end - startValue, 0) : 0,
      unit: explicitNs ? "ns" : schedule.unit ?? schedule.time_unit ?? "ticks",
    };
  });
}

export function plannedConditions(event) {
  const controls = event?.controller?.conditions;
  if (Array.isArray(controls) && controls.length) return controls;
  return Array.isArray(event?.conditions) ? event.conditions : [];
}

const timelineZoom = new WeakMap();

function eventMark(kind) {
  const operation = kind.toLowerCase();
  if (/acq|measure|capture|readout/.test(operation)) return "readout";
  if (/sync|barrier|wait|delay/.test(operation)) return "timing";
  if (/freq|phase|frame|gain|offset|register|set_/.test(operation)) return "control";
  return "pulse";
}

export function showTimeline(container, events, selected, onSelect, options = {}) {
  if (!events.length) {
    const empty = element("div", "empty");
    empty.append(element("p", "", "Compile a routine or select a scheduled result."));
    container.replaceChildren(empty);
    return;
  }
  const view = element("div", "timeline-instrument");
  const toolbar = element("div", "instrument-tools timeline-tools");
  const scroll = element("div", "timeline-scroll");
  const graph = element("div", "timeline-playback");
  const timed = events.filter(event => event.timed !== false);
  const untimed = events.filter(event => event.timed === false);
  const duration = timed.reduce((end, event) => Math.max(end, event.start + event.duration), 0);
  const total = Math.max(duration, options.extent ?? 0) || 1;
  const unit = events[0].unit;
  const active = events.find(event => event.index === selected);
  const percent = time => Math.max(0, Math.min(100, time / total * 100));
  const selectionPosition = active && active.timed !== false ? percent(active.start) : null;
  const channels = Map.groupBy(timed, event => event.lane);
  const legend = element("div", "instrument-legend");
  const marks = new Set(events.map(event => eventMark(event.kind)));
  for (const [mark, label] of [["pulse", "Pulse"], ["readout", "Readout"], ["control", "Control"], ["timing", "Timing"]]) {
    if (marks.has(mark)) legend.append(instrumentKey(label, mark));
  }
  if (events.some(item => plannedConditions(item.event).length)) {
    const key = instrumentKey("Conditional", "conditional");
    key.title = "Scheduled on a conditional path";
    legend.append(key);
  }
  const zoom = timelineZoom.get(container) ?? 1;
  const zoomLabel = element("label", "instrument-select", "Zoom");
  const zoomSelect = element("select");
  zoomSelect.append(option(1, "Fit", zoom === 1), ...[2, 4, 8].map(value => option(value, `${value}×`, value === zoom)));
  zoomLabel.append(zoomSelect);
  toolbar.append(legend);
  if (timed.length) toolbar.append(zoomLabel);
  const rulerRow = element("div", "channel-lane timeline-ruler");
  rulerRow.append(element("span", "lane-label", `Time (${unit})`));
  const ruler = element("div", "time-ruler");
  tickFractions.forEach(fraction => {
    const tick = element("span", "", formatValue(total * fraction, 5));
    tick.style.left = `${fraction * 100}%`;
    ruler.append(tick);
  });
  rulerRow.append(ruler);
  graph.append(rulerRow);
  function eventButton(event, label) {
    const conditions = plannedConditions(event.event);
    const button = element("button", "pulse-event", label);
    button.type = "button";
    button.dataset.kind = event.kind;
    button.dataset.mark = eventMark(event.kind);
    if (conditions.length) button.dataset.conditional = "true";
    button.title = event.name + (event.timed === false ? " · Timing unavailable" :
      ` · ${formatValue(event.start)} ${event.unit} · ${formatValue(event.duration)} ${event.unit} duration`);
    if (conditions.length) button.title += " · Planned condition";
    button.setAttribute("aria-label", event.lane + ": " + button.title);
    button.setAttribute("aria-pressed", String(selected === event.index));
    button.addEventListener("click", click => {
      onSelect(event.index);
      if (click.detail === 0) container.querySelector('.pulse-event[aria-pressed="true"]')?.focus({ preventScroll: true });
    });
    return button;
  }
  for (const [lane, laneEvents] of channels) {
    const row = element("div", "channel-lane");
    const label = element("span", "lane-label", lane);
    label.title = lane;
    row.append(label);
    const track = element("div", "channel-track");
    if (selectionPosition !== null) {
      const playhead = element("i", "timeline-playhead");
      playhead.style.left = `${selectionPosition}%`;
      playhead.setAttribute("aria-hidden", "true");
      track.append(playhead);
    }
    const tiers = [];
    [...laneEvents].sort((a, b) => a.start - b.start || a.index - b.index).forEach(event => {
      const button = eventButton(event, event.name);
      const start = percent(event.start);
      const end = percent(event.start + event.duration);
      const slot = tiers.findIndex(endTime => endTime <= start);
      const tier = slot < 0 ? tiers.length : slot;
      tiers[tier] = Math.max(end, start + 1.5);
      button.dataset.instant = String(event.duration <= 0);
      button.style.setProperty("--event-start", `${start}%`);
      button.style.setProperty("--event-span", `${Math.max(0, end - start)}%`);
      button.style.setProperty("--event-tier", tier);
      track.append(button);
      options.decorate?.(event, button, track, total, tier);
    });
    track.style.setProperty("--lane-tiers", tiers.length);
    row.append(track);
    graph.append(row);
  }
  const readout = element("div", "instrument-readout");
  if (active) {
    readout.append(chartReadout("Selected", active.name), chartReadout("Channel", active.lane),
      chartReadout("Start", selectionPosition === null ? "Unavailable" : `${formatValue(active.start)} ${active.unit}`),
      chartReadout("Duration", `${formatValue(active.duration)} ${active.unit}`));
  } else {
    readout.append(chartReadout("Channels", channels.size), chartReadout("Events", events.length),
      chartReadout("Duration", `${formatValue(duration)} ${unit}`));
  }
  function setZoom(value) {
    timelineZoom.set(container, value);
    graph.style.setProperty("--timeline-width", `${value * 100}%`);
    if (selectionPosition !== null) scroll.scrollLeft = (scroll.scrollWidth - scroll.clientWidth) * selectionPosition / 100;
  }
  zoomSelect.addEventListener("change", () => setZoom(Number(zoomSelect.value)));
  scroll.append(graph);
  view.append(toolbar);
  if (timed.length) view.append(scroll);
  if (untimed.length) {
    const list = element("div", "timeline-untimed");
    list.append(element("span", "", "Timing unavailable"));
    for (const event of untimed) list.append(eventButton(event, `${event.lane} · ${event.name}`));
    view.append(list);
  }
  view.append(readout);
  container.replaceChildren(view);
  setZoom(zoom);
}

export function showFit(container, samples, name, metric) {
  const valid = samples.filter(sample => [sample.x, sample.observed, sample.fitted].every(Number.isFinite));
  if (valid.length < 2) return () => {};
  const ordered = [...valid].sort((a, b) => a.x - b.x);
  const figure = element("figure", "fit-chart instrument-chart");
  const legend = element("figcaption", "instrument-tools instrument-legend");
  legend.append(instrumentKey(metric + " observed", "observed"), instrumentKey("Fit", "fit"), instrumentKey("Residual", "residual"));
  figure.append(legend);
  const canvas = element("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "Observed and fitted " + metric + " against " + name + ", followed by residuals.");
  figure.append(canvas);
  const details = element("details", "result-data");
  details.append(element("summary", "", "Fit sample table"));
  const wrapper = element("div", "table-wrap");
  const table = element("table", "result-table");
  const titles = table.createTHead().insertRow();
  [name, "Observed", "Fit", "Residual"].forEach(title => {
    const cell = element("th", "", title);
    cell.scope = "col";
    titles.append(cell);
  });
  const rows = table.createTBody();
  for (const sample of ordered) {
    const row = rows.insertRow();
    [sample.x, sample.observed, sample.fitted, sample.observed - sample.fitted].forEach(value => {
      row.insertCell().textContent = formatValue(value, 5);
    });
  }
  wrapper.append(table);
  details.append(wrapper);
  figure.append(details);
  container.append(figure);

  function draw() {
    if (!canvas.clientWidth || !canvas.clientHeight) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(ratio, ratio);
    const style = getComputedStyle(container);
    const edgeColor = style.getPropertyValue("--border").trim();
    const textColor = style.getPropertyValue("--dim").trim();
    const fitColor = style.getPropertyValue("--accent").trim();
    const pointColor = style.getPropertyValue("--blue").trim();
    const residualColor = style.getPropertyValue("--orange").trim();
    const left = 65;
    const right = width - 23;
    const top = 16;
    const bottom = Math.round(height * 0.55);
    const residualTop = bottom + 22;
    const residualBottom = height - 43;
    const mid = (residualTop + residualBottom) / 2;
    const firstX = ordered[0].x;
    const xSpan = ordered.at(-1).x - firstX || 1;
    const values = ordered.flatMap(sample => [sample.observed, sample.fitted]);
    const minimum = values.reduce((lower, value) => Math.min(lower, value));
    const maximum = values.reduce((upper, value) => Math.max(upper, value));
    const padding = (maximum - minimum) * 0.07 || Math.max(Math.abs(maximum) * 0.1, 1e-9);
    const lower = minimum - padding;
    const upper = maximum + padding;
    const maximumError = ordered.reduce((maximum, sample) => Math.max(maximum, Math.abs(sample.observed - sample.fitted)), 1e-10);
    const mapX = value => ordered.at(-1).x === firstX ? (left + right) / 2 : left + (value - firstX) * (right - left) / xSpan;
    const mapY = value => bottom - (value - lower) * (bottom - top) / (upper - lower || 1);
    context.font = "11px monospace";
    context.textBaseline = "middle";
    context.strokeStyle = edgeColor;
    context.strokeRect(left, top, right - left, bottom - top);
    context.strokeRect(left, residualTop, right - left, residualBottom - residualTop);
    context.beginPath();
    context.moveTo(left, mid);
    context.lineTo(right, mid);
    context.stroke();
    context.textAlign = "right";
    context.fillStyle = textColor;
    const errorScale = maximumError * 1.1;
    for (const fraction of [0, 0.5, 1]) {
      const y = top + (bottom - top) * fraction;
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillText(formatValue(upper - (upper - lower) * fraction, 4), left - 7, y);
      const residualY = residualTop + (residualBottom - residualTop) * fraction;
      context.fillText(formatValue(errorScale * (1 - 2 * fraction), 3), left - 7, residualY);
    }
    context.textAlign = "center";
    const timeTicks = ordered.at(-1).x === firstX ? [0.5] : width < 400 ? [0, 0.5, 1] : tickFractions;
    for (const fraction of timeTicks) {
      const x = left + (right - left) * fraction;
      context.beginPath();
      context.moveTo(x, top);
      context.lineTo(x, bottom);
      context.moveTo(x, residualTop);
      context.lineTo(x, residualBottom);
      context.stroke();
      context.fillText(formatValue(firstX + (ordered.at(-1).x - firstX) * fraction, 4), x, residualBottom + 12);
    }
    context.font = "12px sans-serif";
    context.fillText(name, (left + right) / 2, height - 12, right - left);
    context.strokeStyle = fitColor;
    context.lineWidth = 1.5;
    context.beginPath();
    ordered.forEach((sample, index) => {
      const x = mapX(sample.x);
      if (index) context.lineTo(x, mapY(sample.fitted));
      else context.moveTo(x, mapY(sample.fitted));
    });
    context.stroke();
    for (const sample of ordered) {
      const x = mapX(sample.x);
      context.fillStyle = pointColor;
      context.beginPath();
      context.arc(x, mapY(sample.observed), 2.5, 0, Math.PI * 2);
      context.fill();
      context.fillStyle = residualColor;
      context.beginPath();
      context.arc(x, mid - (sample.observed - sample.fitted) * (residualBottom - residualTop) / (errorScale * 2), 2.5, 0, Math.PI * 2);
      context.fill();
    }
  }
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  draw();
  return () => observer.disconnect();
}
