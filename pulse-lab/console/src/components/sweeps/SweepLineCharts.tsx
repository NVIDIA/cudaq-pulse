// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Fragment, memo, useCallback, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, type TooltipProps } from "recharts";
import { axisLabel, displayPoint, formatValue, sweepAxes, type Fit, type SweepPoint, type SweepRun } from "./sweepData";

const button = "rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)] disabled:opacity-50";
const chartTick = { fill: "var(--pl-fg-muted)", fontSize: "0.625rem" };
const chartLabel = { fill: "var(--pl-fg-subtle)", fontSize: "0.625rem" };
const sampleDot = { r: 2.5, fill: "var(--pl-sig-probe)", stroke: "var(--pl-sig-probe)", strokeWidth: 1 };
const activeDot = { r: 4, fill: "var(--pl-sig-probe)", stroke: "var(--pl-surface-1)", strokeWidth: 1.5 };

function chartTooltip(xName: string, series: Record<string, string>) {
  return function ChartTooltip({ active, payload }: TooltipProps<number, string>) {
    if (!active || !payload?.length) return null;
    return <dl className="sweep-chart-tooltip">
      <dt>{xName}</dt><dd>{formatValue(payload[0].payload?.x)}</dd>
      {payload.map(item => <Fragment key={String(item.dataKey)}>
        <dt>{series[String(item.dataKey)] ?? item.name}</dt><dd>{formatValue(item.value)}</dd>
      </Fragment>)}
    </dl>;
  };
}

export const LineResults = memo(function LineResults({ run, points, values, metric, selectedIndex, onSelect }: {
  run: SweepRun;
  points: SweepPoint[];
  values: Map<number, number>;
  metric: string;
  selectedIndex: number | null;
  onSelect: (index: number) => void;
}) {
  const [hoverTooltip, setHoverTooltip] = useState(false);
  const axis = sweepAxes(run)[0];
  const { plotted, numeric } = useMemo(() => {
    if (!axis || !values.size) return { plotted: [], numeric: false };
    const samples: Array<{ index: number; coordinate: number | boolean | string; value: number | null }> = [];
    for (let i = 0; i < points.length; i++) {
      const point = points[i];
      const coordinate = displayPoint(point)[axis.name];
      if (coordinate !== undefined) {
        samples.push({ index: point.index, coordinate, value: values.get(point.index) ?? null });
      }
    }
    const isNumeric = samples.every(sample => typeof sample.coordinate === "number");
    if (isNumeric) samples.sort((left, right) => Number(left.coordinate) - Number(right.coordinate));
    const data = samples.map(sample => ({
      ...sample, x: typeof sample.coordinate === "number" ? sample.coordinate : String(sample.coordinate),
    }));
    return { plotted: data, numeric: isNumeric };
  }, [axis, points, values]);
  const xName = useMemo(() => axis ? axisLabel(axis) : "", [axis]);
  const tooltipContent = useMemo(() => chartTooltip(xName, { value: metric }), [xName, metric]);
  const select = useCallback((pos: number) => {
    setHoverTooltip(false);
    const sample = plotted[pos];
    if (sample) onSelect(sample.index);
  }, [plotted, onSelect]);
  const renderDot = useCallback(({ cx, cy, payload }: { cx?: number; cy?: number; payload?: typeof plotted[number] }) => {
    if (!payload || payload.value === null || typeof cx !== "number" || typeof cy !== "number") return <g key={payload?.index} />;
    const { index } = payload;
    const pressed = index === selectedIndex;
    return <circle key={index} cx={cx} cy={cy} r={pressed ? 4.5 : 3}
      className={`sweep-line-dot ${pressed ? "is-selected" : ""}`} aria-hidden="true"
      onClick={event => { event.stopPropagation(); setHoverTooltip(false); onSelect(index); }} />;
  }, [selectedIndex, onSelect]);

  if (!axis || !values.size) return null;
  const position = plotted.findIndex(sample => sample.index === selectedIndex);
  const selected = plotted[position];
  const previous = position === -1 ? plotted.length - 1 : position - 1;
  const next = position + 1;

  return (
    <div className="min-w-0">
      <figure className="min-w-0" aria-label={metric + " line sweep"}>
        <div className="h-60 min-w-0 cursor-crosshair rounded focus-visible:outline focus-visible:outline-1 focus-visible:outline-[var(--pl-accent)]"
          role="group" aria-label="Sweep plot" tabIndex={0}
          aria-description="Left and right arrow keys step through sweep points. Home and End select the first and last point."
          onPointerMove={event => { if (event.pointerType !== "touch") setHoverTooltip(true); }}
          onPointerLeave={() => setHoverTooltip(false)}
          onKeyDown={event => {
            if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            const destinations: Record<string, number> = { ArrowLeft: previous, ArrowRight: next, Home: 0, End: plotted.length - 1 };
            const destination = destinations[event.key];
            if (destination === undefined) return;
            event.preventDefault();
            select(destination);
          }}>
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <LineChart data={plotted} margin={{ top: 12, left: 6, right: 16, bottom: 16 }} className="sweep-line-chart"
              onClick={state => select(state.activeTooltipIndex ?? -1)}>
              <CartesianGrid stroke="var(--pl-grid-line)" />
              <XAxis dataKey="x" type={numeric ? "number" : "category"} domain={numeric ? ["dataMin", "dataMax"] : undefined}
                tick={chartTick} stroke="var(--pl-line-strong)" minTickGap={12} tickFormatter={value => {
                  const label = formatValue(value);
                  return label.length > 14 ? label.slice(0, 13) + "…" : label;
                }} label={{ value: xName, position: "insideBottom", offset: -10, ...chartLabel }} />
              <YAxis width={68} tick={chartTick} stroke="var(--pl-line-strong)" tickFormatter={value => formatValue(value, 4)}
                label={{ value: metric, angle: -90, position: "insideLeft", offset: 0, style: { textAnchor: "middle" }, ...chartLabel }} />
              <Tooltip active={hoverTooltip ? undefined : false} cursor={hoverTooltip ? { stroke: "var(--pl-line-strong)" } : false}
                content={tooltipContent} />
              <Line type="linear" dataKey="value" stroke="var(--pl-accent)" strokeWidth={1.5} isAnimationActive={false}
                dot={renderDot} activeDot={hoverTooltip ? { ...activeDot, pointerEvents: "none" } : false} />
              {selected && <ReferenceLine x={selected.x} stroke="var(--pl-sig-probe)" strokeDasharray="3 3" />}
              {selected && selected.value !== null && <ReferenceDot x={selected.x} y={selected.value} r={5}
                fill="none" stroke="var(--pl-sig-probe)" strokeWidth={1} ifOverflow="visible" pointerEvents="none" />}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </figure>
      <div className="mt-2 flex min-w-0 flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-2">
        <div role="status" className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 break-words">
          {selected ? <>
            <span className="font-semibold">Point {selected.index + 1}</span>
            <span className="min-w-0">{xName} <span className="font-mono">{formatValue(selected.coordinate)}</span></span>
            <span className="min-w-0">{metric} <span className="font-mono">{formatValue(selected.value)}</span></span>
          </> : <span className="text-[var(--muted)]">Select a point on the plot.</span>}
        </div>
        <div role="group" aria-label="Sweep point navigation" className="flex gap-1">
          <button type="button" className={button} aria-label="Previous sweep point" disabled={previous < 0}
            onClick={() => select(previous)}>Previous</button>
          <button type="button" className={button} aria-label="Next sweep point" disabled={next >= plotted.length}
            onClick={() => select(next)}>Next</button>
        </div>
      </div>
    </div>
  );
});

export const RabiFitChart = memo(function RabiFitChart({ samples, fitAxisLabel, metric }: {
  samples: NonNullable<Fit["samples"]>;
  fitAxisLabel: string;
  metric: string;
}) {
  const tooltipContent = useMemo(() => chartTooltip(fitAxisLabel, { observed: "Observed " + metric, fitted: "Fitted model" }), [fitAxisLabel, metric]);
  return (
    <figure className="min-w-0 space-y-1">
      <div className="h-56 min-w-0" role="img" aria-label="Rabi model and observed samples">
        <ResponsiveContainer width="100%" height="100%" minWidth={0}>
          <LineChart data={samples} margin={{ top: 14, left: 6, right: 12, bottom: 16 }}>
            <CartesianGrid stroke="var(--pl-grid-line)" />
            <XAxis type="number" dataKey="x" domain={["dataMin", "dataMax"]} tick={chartTick} stroke="var(--pl-line-strong)"
              minTickGap={12} tickFormatter={value => formatValue(value, 4)}
              label={{ value: fitAxisLabel, position: "insideBottom", offset: -10, ...chartLabel }} />
            <YAxis width={68} tick={chartTick} stroke="var(--pl-line-strong)" tickFormatter={value => formatValue(value, 4)}
              label={{ value: metric, angle: -90, position: "insideLeft", offset: 0, style: { textAnchor: "middle" }, ...chartLabel }} />
            <Tooltip content={tooltipContent}
              cursor={{ stroke: "var(--pl-line-strong)" }} />
            <Line dataKey="fitted" name="Fitted model" stroke="var(--pl-accent)" strokeWidth={2} isAnimationActive={false} dot={false} />
            <Line dataKey="observed" name="Observed" stroke="none" isAnimationActive={false} dot={sampleDot} activeDot={activeDot} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="flex flex-wrap justify-center gap-3 text-[0.6875rem] text-[var(--muted)]">
        <span><span aria-hidden="true" style={{ color: "var(--pl-sig-probe)" }}>●</span> Observed {metric}</span>
        <span><span aria-hidden="true" style={{ color: "var(--pl-accent)" }}>━</span> Fitted model</span>
      </figcaption>
    </figure>
  );
});
