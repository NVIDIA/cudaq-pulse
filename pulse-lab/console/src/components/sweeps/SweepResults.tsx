// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Fragment, useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, type TooltipProps } from "recharts";
import { rpc, scopedUrl } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import Panel from "../common/Panel";
import RecordedMeasurements from "../controller/RecordedMeasurements";
import Heatmap from "./Heatmap";
import "./sweeps.css";
import {
  axisLabel, axisValues, buildHeatmap, displayPoint, formatValue, getMetrics, isRabiAmplitudeAxis, matchingPoints, metricValues, sweepAxes,
  type Calibration, type Comparison, type Coordinates, type Fit, type SweepAxis, type SweepPoint, type SweepRun,
} from "./sweepData";

const input = "w-full min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1";
const filterField = "grid min-w-0 max-w-full gap-1 break-words";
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
const button = "rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)] disabled:opacity-50";
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);

interface ResultProps {
  run: SweepRun | null;
  runs: SweepRun[];
  experimentMode: boolean;
  calibration?: boolean;
  initialPoint?: number;
  onPointSelect?: (point: number | null) => void;
  onCalibrationChange?: () => void;
}

function Parameters({ heading, values }: { heading: string; values: Record<string, unknown> }) {
  if (!Object.keys(values).length) return null;
  return (
    <div className="min-w-0">
      <h3 className="mb-2 font-semibold">{heading}</h3>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
        {Object.entries(values).map(([name, value]) => (
          <div key={name} className="min-w-0 border-b border-[var(--border)] py-1">
            <dt className="break-words text-[var(--muted)]">{name}</dt>
            <dd className="break-words font-mono">{formatValue(value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function PointDetails({ run, point, calibration }: { run: SweepRun; point: SweepPoint; calibration: boolean }) {
  const [detail, setDetail] = useState<SweepPoint | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (calibration) return;
    let active = true;
    setDetail(null);
    setError("");
    rpc<SweepPoint>("get_point", { id: run.id, index: point.index }).then(value => {
      if (active) setDetail(value);
    }).catch(exception => {
      if (active) setError(errorText(exception));
    });
    return () => { active = false; };
  }, [run.id, run.status, point.index, calibration]);
  const recorded = detail ?? point;
  const query = new URLSearchParams({ run: run.id, point: String(point.index) });
  const artifacts = Object.keys(recorded.artifacts ?? {});
  const measurementArtifact = artifacts.includes("measurement_branches");
  const shotsArtifact = artifacts.includes("shot_records");
  const otherArtifacts = artifacts.filter(name => name !== "measurement_branches" && name !== "shot_records");
  const hasReadout = recorded.measurements != null || recorded.branches != null || recorded.record_count !== undefined || measurementArtifact || shotsArtifact;
  const artifactHref = (name: string) => scopedUrl("/artifact?" + new URLSearchParams({ id: run.id, index: String(point.index), name }));

  return (
    <Panel title={"Point " + (point.index + 1)} actions={<Link to={{ pathname: "/run", search: query.toString() }}
      className={button + " text-xs"}>{calibration ? "Inspect in Run" : "Inspect execution"}</Link>}>
      <div className="space-y-3 text-xs">
        <Parameters heading="Parameters" values={displayPoint(recorded)} />
        <Parameters heading="Recorded metrics" values={recorded.metrics} />
        {!calibration && hasReadout && <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold">Readout and feedback</h3>
            {measurementArtifact && <Link to={"/run?" + query + "&view=measurements"} className={button}>
              Inspect full readout
            </Link>}
          </div>
          <RecordedMeasurements point={recorded} loading={false}
            download={measurementArtifact ? artifactHref("measurement_branches") : undefined}
            shotsDownload={shotsArtifact ? artifactHref("shot_records") : undefined} />
        </div>}
        {!calibration && otherArtifacts.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {otherArtifacts.map(name => (
              <a key={name} href={artifactHref(name)} download={browserRuntime ? undefined : true} className={button + " break-all"}>{name}</a>
            ))}
          </div>
        )}
        {error && <p role="alert" className="text-[var(--danger)]">{error}</p>}
      </div>
    </Panel>
  );
}

function LineResults({ run, points, values, metric, selectedIndex, onSelect }: {
  run: SweepRun;
  points: SweepPoint[];
  values: Map<number, number>;
  metric: string;
  selectedIndex: number | null;
  onSelect: (index: number) => void;
}) {
  const [hoverTooltip, setHoverTooltip] = useState(false);
  const axis = sweepAxes(run)[0];
  if (!axis || !values.size) return null;
  const samples = points.flatMap(point => {
    const coordinate = displayPoint(point)[axis.name];
    return coordinate === undefined ? [] : [{ index: point.index, coordinate, value: values.get(point.index) ?? null }];
  });
  const numeric = samples.every(sample => typeof sample.coordinate === "number");
  if (numeric) samples.sort((left, right) => Number(left.coordinate) - Number(right.coordinate));
  const plotted = samples.map(sample => ({
    ...sample, x: typeof sample.coordinate === "number" ? sample.coordinate : String(sample.coordinate),
  }));
  const position = plotted.findIndex(sample => sample.index === selectedIndex);
  const selected = plotted[position];
  const previous = position === -1 ? plotted.length - 1 : position - 1;
  const next = position + 1;

  function select(position: number) {
    setHoverTooltip(false);
    const sample = plotted[position];
    if (sample) onSelect(sample.index);
  }

  const xName = axisLabel(axis);
  const renderDot = ({ cx, cy, payload }: { cx?: number; cy?: number; payload?: typeof plotted[number] }) => {
    if (!payload || payload.value === null || typeof cx !== "number" || typeof cy !== "number") return <g key={payload?.index} />;
    const { index } = payload;
    const pressed = index === selectedIndex;
    function choose() {
      setHoverTooltip(false);
      onSelect(index);
    }
    return <circle key={index} cx={cx} cy={cy} r={pressed ? 4.5 : 3}
      className={`sweep-line-dot ${pressed ? "is-selected" : ""}`} aria-hidden="true"
      onClick={event => { event.stopPropagation(); choose(); }} />;
  };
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
                content={chartTooltip(xName, { value: metric })} />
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
            <span className="min-w-0">{axisLabel(axis)} <span className="font-mono">{formatValue(selected.coordinate)}</span></span>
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
}

function AnalysisPanel({ run, metric, point, slices, defaultAxis, onCalibrationChange }: {
  run: SweepRun;
  metric: string;
  point: SweepPoint | null;
  slices: Coordinates;
  defaultAxis: string;
  onCalibrationChange?: () => void;
}) {
  const axes = sweepAxes(run);
  const [axis, setAxis] = useState(defaultAxis);
  const [fit, setFit] = useState<Fit | null>(null);
  const [parameter, setParameter] = useState(defaultAxis);
  const [calibration, setCalibration] = useState<Calibration | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const basis = point ? displayPoint(point) : slices;
  const fixed = Object.fromEntries(axes.flatMap(({ name }) => {
    const value = basis[name];
    return name === axis || value === undefined ? [] : [[name, value]];
  }));
  const coordinates = { id: run.id, axis: axis || undefined, metric, point_index: point?.index, fixed };
  const scope = Object.entries(fit?.fixed ?? fixed);
  const review = calibration && new URLSearchParams({
    run: run.id, point: String(calibration.analysis.point_index), revision: calibration.id,
    ...(run.recipe_path ? { recipe: run.recipe_path } : {}),
  });
  const fitAxis = axes.find(item => item.name === axis);
  const rabiAvailable = isRabiAmplitudeAxis(fitAxis);
  const fitAxisLabel = fitAxis ? axisLabel(fitAxis) : fit?.unit ? `${axis} (${fit.unit})` : axis;

  async function work(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try { await action(); }
    catch (exception) { setError(errorText(exception)); }
    finally { setBusy(false); }
  }

  function analyze(method: Fit["method"]) {
    void work(async () => {
      setCalibration(null);
      setFit(null);
      setFit(await rpc<Fit>("analyze_run", { ...coordinates, method }));
    });
  }

  return (
    <Panel title="Calibration Analysis">
      <div className="space-y-3 text-xs">
        <p className="break-words text-[var(--muted)]">{run.recipe.name} · Run {run.id.slice(0, 8)} · Metric {metric}</p>
        <p className="break-words text-[var(--muted)]">{scope.length
          ? "Fixed slice · " + scope.map(([name, value]) => `${name} ${formatValue(value)}`).join(" · ")
          : "All recorded points"}</p>
        <div className="flex flex-wrap items-end gap-2">
          {!!axes.length && (
            <label className={filterField}>Fit axis
              <select value={axis} disabled={busy} className={input} onChange={event => {
                const name = event.target.value;
                setAxis(name);
                setParameter(name);
                setFit(null);
                setCalibration(null);
              }}>
                {axes.map(axis => <option value={axis.name} key={axis.name}>{axisLabel(axis)}</option>)}
              </select>
            </label>
          )}
          <button type="button" disabled={busy} className={button} onClick={() => analyze("peak")}>Find peak</button>
          <button type="button" disabled={!rabiAvailable || busy} className={button} onClick={() => analyze("rabi")}>Fit Rabi</button>
        </div>
        {!rabiAvailable && <p className="text-[var(--pl-fg-muted)]">Rabi fitting requires a drive amplitude axis.</p>}
        {fit && (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <p className="break-words font-mono">{fit.method === "rabi" ? "π amplitude" : "Peak coordinate"} {formatValue(fit.value)} {fit.unit}
                {fit.rmse !== undefined && " · RMSE " + formatValue(fit.rmse)}</p>
              {run.results?.some(result => result.index === fit.point_index) && <Link className={button} to={{
                pathname: "/run", search: new URLSearchParams({ run: run.id, point: String(fit.point_index) }).toString(), hash: "program",
              }}>Inspect recorded peak</Link>}
            </div>
            {fit.samples && (
              <figure className="min-w-0 space-y-1">
                <div className="h-56 min-w-0" aria-label="Rabi model and observed samples">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                    <LineChart data={fit.samples} margin={{ top: 14, left: 6, right: 12, bottom: 16 }}>
                      <CartesianGrid stroke="var(--pl-grid-line)" />
                      <XAxis type="number" dataKey="x" domain={["dataMin", "dataMax"]} tick={chartTick} stroke="var(--pl-line-strong)"
                        minTickGap={12} tickFormatter={value => formatValue(value, 4)}
                        label={{ value: fitAxisLabel, position: "insideBottom", offset: -10, ...chartLabel }} />
                      <YAxis width={68} tick={chartTick} stroke="var(--pl-line-strong)" tickFormatter={value => formatValue(value, 4)}
                        label={{ value: metric, angle: -90, position: "insideLeft", offset: 0, style: { textAnchor: "middle" }, ...chartLabel }} />
                      <Tooltip content={chartTooltip(fitAxisLabel, { observed: "Observed " + metric, fitted: "Fitted model" })}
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
            )}
            {typeof fit.value === "number" && (
              <div className="flex flex-wrap items-end gap-2">
                <label className={filterField}>Calibration parameter
                  <input className={input} value={parameter} disabled={busy} onChange={event => setParameter(event.target.value)} />
                </label>
                <button type="button" className={button} disabled={busy || !parameter.trim()} onClick={() => {
                  void work(async () => {
                    setCalibration(await rpc<Calibration>("propose_calibration", {
                      ...coordinates, parameter: parameter.trim(), method: fit.method,
                    }));
                    onCalibrationChange?.();
                  });
                }}>Propose calibration</button>
              </div>
            )}
          </>
        )}
        {calibration && (
          <div className="flex flex-wrap items-center gap-2 rounded border border-[var(--border)] p-2">
            <span className="min-w-0 break-words">{calibration.parameter} · {calibration.target} · {calibration.status}</span>
            {calibration.status === "proposed" && review && (
              <Link className={button} to={{ pathname: "/calibration", search: review.toString(), hash: "archive" }}>Review revision</Link>
            )}
          </div>
        )}
        {error && <p role="alert" className="break-words text-[var(--danger)]">{error}</p>}
      </div>
    </Panel>
  );
}

function SweepResults({ run, runs, experimentMode, calibration = false, initialPoint, onPointSelect, onCalibrationChange }: ResultProps) {
  const axes = sweepAxes(run);
  const points = run?.results ?? [];
  const metrics = getMetrics(points);
  const [chosenMetric, setMetric] = useState("");
  const linked = points.find(point => point.index === initialPoint);
  const [localIndex, setLocalIndex] = useState<number | null>(linked?.index ?? null);
  const selectedIndex = onPointSelect ? linked?.index ?? null : localIndex;
  const setSelectedIndex = onPointSelect ?? setLocalIndex;
  const [slices, setSlices] = useState<Coordinates>(() => linked ? displayPoint(linked) : {});
  const [projection, setProjection] = useState<[string, string]>();
  const [transposed, setTransposed] = useState(false);
  const [comparisonChoice, setCompareChoice] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [compareError, setCompareError] = useState("");
  const metric = metrics.includes(chosenMetric) ? chosenMetric : metrics.includes("population") ? "population" : metrics[0] ?? "";
  const candidates = runs.filter(other => other.id !== run?.id && other.action === "run" && other.status === "succeeded");
  const projectedX = axes.find(axis => axis.name === projection?.[0]);
  const projectedY = axes.find(axis => axis.name === projection?.[1]);
  const [baseX, baseY] = projectedX && projectedY ? [projectedX, projectedY] : axes;
  const [xAxis, yAxis] = transposed && baseY ? [baseY, baseX] : [baseX, baseY];
  const plottedAxes = [xAxis, yAxis].filter((axis): axis is SweepAxis => Boolean(axis));
  const fixedAxes = axes.filter(axis => axis !== xAxis && axis !== yAxis).map(axis => ({ axis, values: axisValues(axis, points) }))
    .filter(({ values }) => values.length > 0);
  const sliceValues = Object.fromEntries(fixedAxes.map(({ axis, values }) => {
    const value = slices[axis.name];
    return [axis.name, value !== undefined && values.includes(value) ? value : values[0]];
  }));
  const sliceKey = JSON.stringify(sliceValues);
  const visible = matchingPoints(run, sliceValues);
  const selectedPoint = visible.find(point => point.index === selectedIndex) ?? (visible.length === 1 ? visible[0] : null);
  const values = metricValues(visible, metric, comparison);
  const heatmap = buildHeatmap(xAxis, yAxis, visible, values);
  const metricLabel = comparison ? "Δ " + metric : metric;
  const linkedReadout = Boolean(onPointSelect);
  useEffect(() => {
    if (linked && linkedReadout) setSlices(current => ({ ...current, ...displayPoint(linked) }));
  }, [linked, linkedReadout]);

  function project(horizontal: string, vertical: string) {
    if (selectedPoint) setSlices(current => ({ ...current, ...displayPoint(selectedPoint) }));
    setProjection([horizontal, vertical]);
    setTransposed(false);
  }

  useEffect(() => {
    let active = true;
    setComparison(null);
    setCompareError("");
    if (comparisonChoice && run?.status === "succeeded") {
      rpc<Comparison>("compare_runs", { first: run.id, second: comparisonChoice }).then(result => {
        if (active) setComparison(result);
      }).catch(exception => {
        if (active) setCompareError(errorText(exception));
      });
    }
    return () => { active = false; };
  }, [run?.id, run?.status, comparisonChoice]);

  const pointChoices = visible.map(point => ({
    index: point.index,
    label: (point.index + 1) + " · " + plottedAxes.map(axis =>
      `${axis.label || axis.name} ${formatValue(displayPoint(point)[axis.name])}`).join(" / "),
  }));
  let result: ReactNode;
  if (!run || !points.length) {
    result = <p className="text-xs text-[var(--muted)]">{run ? run.error || "Waiting for recorded results."
      : calibration ? "Run a calibration to record results." : "Run the experiment to record data."}</p>;
  } else if (axes.length === 1) {
    result = <LineResults run={run} points={visible} values={values} metric={metricLabel}
      selectedIndex={selectedPoint?.index ?? null} onSelect={setSelectedIndex} />;
  } else if (axes.length && comparison) {
    result = <p className="text-xs text-[var(--muted)]">No matching values for this metric and slice.</p>;
  } else if (axes.length) {
    result = <p className="text-xs text-[var(--muted)]">Select a recorded point to inspect available results.</p>;
  }

  const controls = (
    <>
    {run && (
      <div className="flex flex-wrap items-center gap-2 text-[var(--muted)]">
        <span className="font-mono">{run.id.slice(0, 12)}</span>
        <span>·</span><span>{run.status}</span>
        <span>·</span><span className="min-w-0 break-words">{run.execution?.backend ?? run.recipe.backend ?? "simulator"}</span>
        {run.action === "compile" && <Link to={"/?" + new URLSearchParams({ run: run.id })} className={button}>Open compiled schedule</Link>}
      </div>
    )}
    {!!points.length && (
      <div className="flex flex-wrap items-end gap-2">
        {metrics.length > 0 && <label className={filterField}>Metric
          <select className={input} value={metric} onChange={event => setMetric(event.target.value)}>
            {metrics.map(metric => <option key={metric}>{metric}</option>)}
          </select>
        </label>}
        {pointChoices.length > 1 && (
          <label className={filterField}>Point
            <select className={input} value={selectedPoint?.index ?? ""} onChange={event => setSelectedIndex(event.target.value === "" ? null : Number(event.target.value))}>
              <option value="">Select a point</option>
              {pointChoices.map(choice => <option key={choice.index} value={choice.index}>{choice.label}</option>)}
            </select>
          </label>
        )}
        {run?.status === "succeeded" && !!candidates.length && (
          <label className={filterField}>Compare run
            <select className={input} value={comparisonChoice} onChange={event => setCompareChoice(event.target.value)}>
              <option value="">None</option>
              {candidates.map(other => <option key={other.id} value={other.id}>{other.recipe.name} · {other.id.slice(0, 8)}</option>)}
            </select>
          </label>
        )}
      </div>
    )}
    {!!points.length && axes.length > 2 && xAxis && yAxis && (
      <div className="flex min-w-0 flex-wrap items-start gap-x-5 gap-y-2 border-t border-[var(--border)] pt-2">
        <fieldset className="grid min-w-0 grid-cols-2 gap-2">
          <legend className="mb-1 font-semibold">Heatmap axes</legend>
          <label className={filterField}>X axis
            <select className={input} value={xAxis.name} onChange={event => project(event.target.value, yAxis.name)}>
              {axes.map(axis => <option key={axis.name} value={axis.name} disabled={axis === yAxis}>{axisLabel(axis)}</option>)}
            </select>
          </label>
          <label className={filterField}>Y axis
            <select className={input} value={yAxis.name} onChange={event => project(xAxis.name, event.target.value)}>
              {axes.map(axis => <option key={axis.name} value={axis.name} disabled={axis === xAxis}>{axisLabel(axis)}</option>)}
            </select>
          </label>
        </fieldset>
        {!!fixedAxes.length && <fieldset className="flex min-w-0 flex-wrap items-end gap-2">
          <legend className="mb-1 font-semibold">Fixed slice</legend>
          {fixedAxes.map(({ axis, values }) => (
            <label className={filterField} key={axis.name}>{axisLabel(axis)}
              <select className={input} value={values.indexOf(sliceValues[axis.name])} onChange={event => {
                setSlices(current => ({ ...current, [axis.name]: values[Number(event.target.value)] }));
                setSelectedIndex(null);
              }}>
                {values.map((value, index) => <option value={index} key={index}>{formatValue(value)}</option>)}
              </select>
            </label>
          ))}
        </fieldset>}
      </div>
    )}
    {comparison && <p className="text-[var(--muted)]">{comparison.matched_points} matching points · selected run − comparison run</p>}
    {compareError && <p className="text-[var(--danger)]" role="alert">{compareError}</p>}
    </>
  );

  const analysis = !experimentMode && run?.status === "succeeded" && metric
    ? <AnalysisPanel key={JSON.stringify([run.id, metric, baseX?.name, selectedPoint?.index, sliceKey])}
      run={run} metric={metric} point={selectedPoint} slices={sliceValues}
      defaultAxis={baseX?.name ?? ""} onCalibrationChange={onCalibrationChange} />
    : null;

  return (
    <div className="min-w-0 space-y-4">
      {heatmap ? (
        <Heatmap key={metricLabel} heatmapData={heatmap} selectedIndex={selectedPoint?.index ?? null} onSelect={setSelectedIndex}
          transposed={transposed} onTranspose={() => setTransposed(value => !value)} sliceKey={sliceKey} controls={controls} valueLabel={metricLabel} />
      ) : (
        <Panel title={experimentMode ? "Experiment Results" : calibration ? "Calibration results" : "Sweep Results"}>
          <div className="space-y-3 text-xs">{controls}{result}</div>
        </Panel>
      )}
      {!onPointSelect && (experimentMode || selectedPoint) && (
        <section id="readout" className="scroll-mt-24">
          {run && selectedPoint
            ? <PointDetails key={run.id + selectedPoint.index} run={run} point={selectedPoint} calibration={calibration} />
            : <Panel title="Readout"><p className="text-xs text-[var(--muted)]">Select a recorded point to inspect readout data.</p></Panel>}
        </section>
      )}
      {!experimentMode && (
        <section id="optimizer" className="scroll-mt-24">
          <div id="fit" className="scroll-mt-24" />
          {analysis ?? (
            <Panel title="Calibration Analysis">
              <p className="text-xs text-[var(--muted)]">{run?.status === "succeeded"
                ? "The selected run has no metrics to analyze."
                : calibration ? "Run a calibration to fit its recorded metrics." : "Calibration analysis is available after a sweep records metrics."}</p>
            </Panel>
          )}
        </section>
      )}
    </div>
  );
}

export default SweepResults;
