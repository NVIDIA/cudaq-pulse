// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { lazy, Suspense, useEffect, useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { rpc, scopedUrl } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import { recordedMetricLabel } from "../../pulse/simulationModel";
import LearnButton from "../common/LearnButton";
import Panel from "../common/Panel";
import RecordedMeasurements from "../controller/RecordedMeasurements";
import Heatmap from "./Heatmap";
import "./sweeps.css";
import {
  activeRun, axisLabel, axisValues, buildHeatmap, displayPoint, formatValue, getMetrics, isRabiAmplitudeAxis, matchingPoints, metricValues, sweepAxes,
  type Calibration, type Comparison, type Coordinates, type Fit, type SweepAxis, type SweepPoint, type SweepRun,
} from "./sweepData";

const LineResults = lazy(() => import("./SweepLineCharts").then(module => ({ default: module.LineResults })));
const RabiFitChart = lazy(() => import("./SweepLineCharts").then(module => ({ default: module.RabiFitChart })));

const input = "w-full min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1";
const filterField = "grid min-w-0 max-w-full gap-1 break-words";
const button = "rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)] disabled:opacity-50";
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
const noPoints: SweepPoint[] = [];

interface ResultProps {
  run: SweepRun | null;
  errorHint?: string;
  runs: SweepRun[];
  experimentMode: boolean;
  calibration?: boolean;
  initialPoint?: number;
  defaultPoint?: number;
  onPointSelect?: (point: number | null) => void;
  renderPointAction?: (point: SweepPoint) => ReactNode;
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
        <Parameters heading="Recorded metrics" values={Object.fromEntries(Object.entries(recorded.metrics)
          .map(([name, value]) => [recordedMetricLabel(name, run.simulation_model), value]))} />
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
    <Panel title="Calibration Analysis" actions={<LearnButton topic="pulse_lab_fit_method" compact />}>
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
                pathname: "/run", search: new URLSearchParams({ run: run.id, point: String(fit.point_index) }).toString(), hash: "recorded-run",
              }}>Inspect recorded peak</Link>}
            </div>
            {fit.samples && (
              <Suspense fallback={<div className="h-56" role="status">Loading Rabi fit…</div>}>
                <RabiFitChart samples={fit.samples} fitAxisLabel={fitAxisLabel} metric={metric} />
              </Suspense>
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

function SweepResults({ run, runs, experimentMode, calibration = false, initialPoint, defaultPoint, onPointSelect, renderPointAction, onCalibrationChange, errorHint }: ResultProps) {
  const axes = useMemo(() => sweepAxes(run), [run]);
  const points = run?.results ?? noPoints;
  const metrics = useMemo(() => getMetrics(points), [points]);
  const [chosenMetric, setMetric] = useState("");
  const linked = useMemo(() => points.find(point => point.index === initialPoint), [points, initialPoint]);
  const defaultSlice = useMemo(() => {
    if (defaultPoint === undefined) return undefined;
    const point = points.find(item => item.index === defaultPoint);
    return point ? displayPoint(point) : undefined;
  }, [points, defaultPoint]);
  const [localIndex, setLocalIndex] = useState<number | null>(linked?.index ?? null);
  const linkedReadout = Boolean(onPointSelect);
  const selectedIndex = linkedReadout ? linked?.index ?? defaultPoint ?? null : localIndex;
  const setSelectedIndex = onPointSelect ?? setLocalIndex;
  const [slices, setSlices] = useState<Coordinates>(() => linked ? displayPoint(linked) : {});
  const [projection, setProjection] = useState<[string, string]>();
  const [transposed, setTransposed] = useState(false);
  const [comparisonChoice, setCompareChoice] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [compareError, setCompareError] = useState("");
  const metric = metrics.includes(chosenMetric) ? chosenMetric : metrics.includes("population") ? "population" : metrics[0] ?? "";
  const candidates = useMemo(() => runs.filter(other => other.id !== run?.id && other.action === "run" && other.status === "succeeded"), [runs, run?.id]);
  const projectedX = axes.find(axis => axis.name === projection?.[0]);
  const projectedY = axes.find(axis => axis.name === projection?.[1]);
  const [baseX, baseY] = projectedX && projectedY ? [projectedX, projectedY] : axes;
  const [xAxis, yAxis] = transposed && baseY ? [baseY, baseX] : [baseX, baseY];
  const fixedAxes = useMemo(() => axes.filter(axis => axis !== xAxis && axis !== yAxis)
    .map(axis => ({ axis, values: axisValues(axis, points) })).filter(({ values }) => values.length > 0),
    [axes, points, xAxis, yAxis]);
  const sliceValues = useMemo(() => Object.fromEntries(fixedAxes.map(({ axis, values }) => {
    const value = slices[axis.name] ?? defaultSlice?.[axis.name];
    return [axis.name, value !== undefined && values.includes(value) ? value : values[0]];
  })), [fixedAxes, slices, defaultSlice]);
  const sliceKey = useMemo(() => JSON.stringify(sliceValues), [sliceValues]);
  const visible = useMemo(() => matchingPoints(run, sliceValues), [run, sliceValues]);
  const selectedPoint = useMemo(() => visible.find(point => point.index === selectedIndex)
    ?? (!linkedReadout && visible.length === 1 ? visible[0] : null), [visible, selectedIndex, linkedReadout]);
  const values = useMemo(() => metricValues(visible, metric, comparison), [visible, metric, comparison]);
  const heatmap = useMemo(() => buildHeatmap(xAxis, yAxis, visible, values), [xAxis, yAxis, visible, values]);
  const observable = recordedMetricLabel(metric, run?.simulation_model);
  const populationWarning = metric === "population" ? comparison?.population_warning : undefined;
  const metricLabel = comparison && !populationWarning ? "Δ " + observable : observable;
  useEffect(() => {
    if (!linked || !linkedReadout || !fixedAxes.length) return;
    const coordinates = displayPoint(linked);
    setSlices(current => {
      const changed = fixedAxes.flatMap(({ axis, values }) => {
        const bound = current[axis.name];
        const active = values.includes(bound) ? bound : values[0];
        const next = coordinates[axis.name];
        return values.includes(next) && next !== active ? [[axis.name, next] as const] : [];
      });
      return changed.length ? { ...current, ...Object.fromEntries(changed) } : current;
    });
  }, [fixedAxes, linked, linkedReadout]);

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

  const pointOptions = useMemo(() => {
    const plottedAxes = [xAxis, yAxis].filter((axis): axis is SweepAxis => Boolean(axis));
    return visible.map(point => {
      const coordinates = displayPoint(point);
      const label = plottedAxes.map(axis => `${axis.label || axis.name} ${formatValue(coordinates[axis.name])}`).join(" / ");
      return <option key={point.index} value={point.index}>{point.index + 1} · {label}</option>;
    });
  }, [visible, xAxis, yAxis]);
  let result: ReactNode;
  if (!run || !points.length) {
    let message = calibration ? "Run a calibration to record results." : "Run the experiment to record data.";
    if (run?.error) message = errorHint ?? run.error;
    else if (activeRun(run)) message = "Waiting for recorded results.";
    else if (run?.status === "succeeded" && run.action === "compile") message = "Compilation recorded a schedule. Run the experiment to collect data.";
    else if (run) message = "This run recorded no results.";
    result = <p className="text-xs text-[var(--muted)]">{message}</p>;
  } else if (populationWarning) {
    result = null;
  } else if (axes.length === 1) {
    result = values.size > 0 ? <Suspense fallback={<div className="h-60" role="status">Loading sweep plot…</div>}>
      <LineResults run={run} points={visible} values={values} metric={metricLabel}
        selectedIndex={selectedPoint?.index ?? null} onSelect={setSelectedIndex} />
    </Suspense> : null;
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
            {metrics.map(metric => <option key={metric} value={metric}>{recordedMetricLabel(metric, run?.simulation_model)}</option>)}
          </select>
        </label>}
        {pointOptions.length > 1 && (
          <label className={filterField}>Point
            <select className={input} value={selectedPoint?.index ?? ""} onChange={event => setSelectedIndex(event.target.value === "" ? null : Number(event.target.value))}>
              <option value="">Select a point</option>
              {pointOptions}
            </select>
          </label>
        )}
        {selectedPoint && renderPointAction?.(selectedPoint)}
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
    {populationWarning && <p className="text-xs text-[var(--muted)]" role="status">{populationWarning}</p>}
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
