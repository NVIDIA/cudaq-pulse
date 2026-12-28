// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { chartReadout, formatValue, instrumentKey } from "./charts.js";

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

export function waveformEvents(program) {
  if (!program || !Array.isArray(program.events)) return [];
  return program.events.filter(event => event && event.waveform != null).map(event => {
    const definition = typeof event.waveform === "number" ? program.waveforms?.[event.waveform] : event.waveform;
    const samples = event.samples ?? (typeof event.waveform === "number" ? program.samples?.[event.waveform] : null);
    const real = samples?.re;
    const imag = samples?.im;
    return {
      event, definition,
      rate: Number(program.sample_rate_ghz),
      samples: Array.isArray(real) && real.every(Number.isFinite) && real.length
        ? { real, imag: Array.isArray(imag) && imag.length === real.length && imag.every(Number.isFinite) ? imag : null }
        : null,
    };
  });
}

function trace(canvas, samples, rate) {
  const bounds = canvas.getBoundingClientRect();
  const width = Math.round(bounds.width);
  const height = Math.round(bounds.height);
  if (width < 180 || height < 100) return null;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const plot = canvas.getContext("2d");
  if (!plot) return;
  plot.scale(ratio, ratio);
  const style = getComputedStyle(canvas);
  const text = style.getPropertyValue("--dim").trim();
  const first = style.getPropertyValue("--accent").trim() || "#76b900";
  const second = style.getPropertyValue("--blue").trim() || "#00d4ff";
  const border = style.getPropertyValue("--border").trim();
  const left = 65, top = 20, right = width - 21, bottom = height - 46;
  const peak = 1.1 * Math.max(1e-6, ...[samples.real, samples.imag ?? []].map(series => series.reduce((max, value) => Math.max(max, Math.abs(value)), 0)));
  const count = samples.real.length;
  const time = rate > 0 ? count / rate : count;
  plot.strokeStyle = border;
  plot.lineWidth = 1;
  plot.font = "11px monospace";
  plot.fillStyle = text;
  plot.textBaseline = "middle";
  plot.textAlign = "right";
  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    const y = top + (bottom - top) * fraction;
    plot.strokeStyle = fraction === 0.5 ? text : border;
    plot.beginPath();
    plot.moveTo(left, y);
    plot.lineTo(right, y);
    plot.stroke();
    plot.fillText(formatValue((1 - 2 * fraction) * peak, 3), left - 8, y);
  }
  plot.textAlign = "center";
  plot.strokeStyle = border;
  const fractions = width < 340 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1];
  for (const fraction of fractions) {
    const x = left + (right - left) * fraction;
    plot.beginPath();
    plot.moveTo(x, top);
    plot.lineTo(x, bottom);
    plot.stroke();
    plot.fillText(formatValue(rate > 0 ? time * fraction : Math.round(time * fraction), 5), x, bottom + 14);
  }
  plot.font = "12px sans-serif";
  plot.fillText(rate > 0 ? "Envelope time (ns)" : "Sample index", (left + right) / 2, height - 12);
  function series(values, color, dash) {
    if (!values) return;
    plot.strokeStyle = color;
    plot.lineWidth = 1.5;
    plot.setLineDash(dash);
    const stride = Math.max(1, Math.ceil(values.length / (right - left) / 2));
    const y = value => top + (1 - value / peak) * (bottom - top) / 2;
    if (stride > 1) {
      // Preserve short extrema when a sample file has many more points than pixels.
      for (let index = 0; index < values.length; index += stride) {
        let minimum = values[index];
        let maximum = values[index];
        for (let offset = index + 1; offset < Math.min(index + stride, values.length); offset++) {
          minimum = Math.min(minimum, values[offset]);
          maximum = Math.max(maximum, values[offset]);
        }
        const x = left + index / values.length * (right - left);
        plot.beginPath();
        plot.moveTo(x, y(minimum));
        plot.lineTo(x, y(maximum));
        plot.stroke();
      }
      return;
    }
    plot.beginPath();
    for (let index = 0; index < values.length; index++) {
      const x = left + index / values.length * (right - left);
      if (index === 0) plot.moveTo(x, y(values[index]));
      plot.lineTo(x + (right - left) / values.length, y(values[index]));
      if (index + 1 < values.length) plot.lineTo(x + (right - left) / values.length, y(values[index + 1]));
    }
    plot.stroke();
    if (!dash.length) {
      const middle = y(0);
      plot.lineTo(right, middle);
      plot.lineTo(left, middle);
      plot.closePath();
      plot.fillStyle = color;
      plot.globalAlpha = 0.13;
      plot.fill();
      plot.globalAlpha = 1;
    }
  }
  series(samples.real, first, []);
  series(samples.imag, second, [4, 3]);
  plot.setLineDash([]);
  return { left, right, top, bottom };
}

export function waveformViewer(program, scheduledEvent) {
  const events = waveformEvents(program);
  if (!events.length) return null;
  const view = node("section", undefined, "waveform-viewer");
  const tools = node("div", undefined, "instrument-tools");
  const title = node("h3", "Controller envelope");
  const controls = node("label", "Event", "instrument-select");
  const selector = node("select");
  const graph = node("div", undefined, "waveform-body");
  const clock = Number(program.clock_ghz);
  const initial = events.findIndex(({ event }) => event.start_cycles === scheduledEvent?.start_cycles &&
    event.line === scheduledEvent?.line && event.qudit === scheduledEvent?.qudit &&
    (scheduledEvent?.duration_cycles == null || event.duration_cycles === scheduledEvent.duration_cycles));
  for (const [index, { event, definition }] of events.entries()) {
    const start = clock > 0 && Number.isFinite(event.start_cycles) ? ` at ${formatValue(event.start_cycles / clock)} ns` : "";
    selector.append(new Option(`${event.kind} · line ${event.line ?? "—"}${start} · ${definition?.shape ?? "envelope"}`, index));
  }
  selector.value = String(Math.max(0, initial));
  controls.append(selector);
  tools.append(title, controls);
  view.append(tools, graph);
  let observer;
  function render() {
    observer?.disconnect();
    const { event, definition, samples, rate } = events[Number(selector.value)];
    const facts = node("div", undefined, "instrument-readout");
    if (Number.isFinite(event.frequency_hz)) facts.append(chartReadout("Carrier frequency", `${formatValue(event.frequency_hz / 1e6)} MHz`));
    if (Number.isFinite(event.phase_rad)) facts.append(chartReadout("Phase", `${formatValue(event.phase_rad)} rad`));
    if (rate > 0) facts.append(chartReadout("Sample rate", `${formatValue(rate)} GSa/s`));
    if (samples) facts.append(chartReadout("Samples", samples.real.length));
    graph.replaceChildren();
    if (samples) {
      const panel = node("div", undefined, "waveform-plot");
      const chart = node("canvas");
      chart.setAttribute("role", "img");
      chart.setAttribute("aria-label", "Exported pulse envelope. I is the solid line." + (samples.imag ? " Q is the dashed line." : ""));
      const legend = node("div", undefined, "instrument-legend waveform-key");
      legend.append(instrumentKey("I", "fit"));
      if (samples.imag) legend.append(instrumentKey("Q", "quadrature"));
      legend.append(node("span", "Amplitude", "waveform-unit"));
      const cursor = node("div", undefined, "waveform-cursor");
      cursor.hidden = true;
      const values = node("div", undefined, "waveform-sample-values");
      panel.append(chart, cursor);
      graph.append(legend, panel, facts, values);
      let layout;
      const redraw = () => {
        if (!chart.isConnected) {
          watcher.disconnect();
          return;
        }
        cursor.hidden = true;
        values.replaceChildren();
        layout = trace(chart, samples, rate);
      };
      const watcher = new ResizeObserver(redraw);
      observer = watcher;
      watcher.observe(chart);
      requestAnimationFrame(redraw);
      chart.addEventListener("pointermove", pointer => {
        if (!layout) return;
        const x = pointer.clientX - chart.getBoundingClientRect().left;
        if (x < layout.left || x > layout.right) {
          cursor.hidden = true;
          values.replaceChildren();
          return;
        }
        const sample = Math.min(samples.real.length - 1, Math.floor((x - layout.left) / (layout.right - layout.left) * samples.real.length));
        cursor.style.left = `${x}px`;
        cursor.style.top = `${layout.top}px`;
        cursor.style.height = `${layout.bottom - layout.top}px`;
        cursor.hidden = false;
        values.replaceChildren(chartReadout("Sample", sample), chartReadout("I", formatValue(samples.real[sample])));
        if (samples.imag) values.append(chartReadout("Q", formatValue(samples.imag[sample])));
      });
      chart.addEventListener("pointerleave", () => {
        cursor.hidden = true;
        values.replaceChildren();
      });
    } else {
      if (facts.childElementCount) graph.append(facts);
      const details = node("details", undefined, "result-data");
      details.open = true;
      details.append(node("summary", "Waveform definition"), node("pre", JSON.stringify(definition ?? event.waveform, null, 2), "artifact-reader"));
      graph.append(details);
    }
    if (Array.isArray(event.conditions) && event.conditions.length) {
      const conditions = node("details");
      conditions.append(node("summary", "Controller branch conditions"), node("pre", JSON.stringify(event.conditions, null, 2), "artifact-reader"));
      graph.append(conditions);
    }
  }
  selector.addEventListener("change", render);
  render();
  return view;
}
