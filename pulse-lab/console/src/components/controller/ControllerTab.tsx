// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { rpc, scopedUrl } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import { rememberWorkspaceRunPoint } from "../../pulse/Workspace";
import { recordedMetricLabel } from "../../pulse/simulationModel";
import LearnButton from "../common/LearnButton";
import RecordedAcquisitionWindows from "./RecordedAcquisitionWindows";
import RecordedDensityMatrix from "./RecordedDensityMatrix";
import RecordedIqScatter from "./RecordedIqScatter";
import RecordedMeasurements from "./RecordedMeasurements";
import RecordedShotCounts from "./RecordedShotCounts";
import RecordedSimulationRun from "./RecordedSimulationRun";
import RecordedSimulationModel from "./RecordedSimulationModel";
import RecordedSourceInputs from "./RecordedSourceInputs";
import RecordedWaveforms from "./RecordedWaveforms";
import {
  artifactLabel, formatValue, getArtifacts, record, sourceQuery, statusLabel,
  type RecordedArtifact, type RecordedPoint, type RecordedRun,
} from "./recordedTypes";

const panelStyle = "min-w-0 space-y-3 rounded-lg border border-[var(--pl-line)] bg-[var(--pl-surface-1)] p-3";
const fieldStyle = "min-w-0 w-full rounded border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2 py-1 text-xs text-[var(--pl-fg)]";
const linkStyle = "text-xs text-[var(--pl-accent-fg)] underline underline-offset-2";
const measurementArtifact = "measurement_branches";
const acquisitionArtifact = "acquisition_windows";
const shotsArtifact = "shot_records";
const iqArtifact = "iq_samples";
const densityArtifact = "density_matrix";
const inlineArtifacts = new Set([measurementArtifact, acquisitionArtifact, shotsArtifact, iqArtifact, densityArtifact]);
const outputAnchors = new Set(["measurements", "iq", "density-matrix", "envelopes", "core"]);

const message = (error: unknown) => error instanceof Error ? error.message : typeof error === "string" ? error : formatValue(record(error).message ?? error);

function isOutputDownload(name: string) {
  return !/(?:^|[_.:/-])(?:controller|schedule|scheduled|mlir|bytecode|diagnostics|logs?)(?:[_.:/-]|$)/i.test(name);
}

function artifactHref(run: RecordedRun, name: string, index?: number) {
  const params = new URLSearchParams({ id: run.id, name });
  if (index !== undefined) params.set("index", String(index));
  return scopedUrl(`/artifact?${params}`);
}

function useArtifact(id: string | undefined, name: string | undefined, index: number | undefined) {
  const key = id && name ? JSON.stringify([id, name, index]) : undefined;
  const [state, setState] = useState<{ key: string; value?: RecordedArtifact; error?: string }>();
  useEffect(() => {
    if (!id || !name || !key) return;
    let current = true;
    rpc<RecordedArtifact>("read_artifact", { id, name, ...(index === undefined ? {} : { index }) })
      .then(value => { if (current) setState({ key, value }); })
      .catch(error => { if (current) setState({ key, error: message(error) }); });
    return () => { current = false; };
  }, [id, index, key, name]);
  const current = key !== undefined && state?.key === key ? state : undefined;
  return { value: current?.value, error: current?.error, loading: Boolean(key && !current) };
}

function Metrics({ values, model }: { values: Array<[string, unknown]>; model?: RecordedRun["simulation_model"] }) {
  return <dl className="grid grid-cols-2 gap-x-3 gap-y-2 text-xs sm:grid-cols-3">
    {values.filter(([, value]) => value !== undefined && value !== null).map(([label, value]) => <div key={label} className="min-w-0">
        <dt data-metric={label} className="break-words text-[var(--pl-fg-muted)]">{recordedMetricLabel(label, model)}</dt>
      <dd className="break-words font-mono">{formatValue(value)}</dd>
    </div>)}
  </dl>;
}

function pointLabel(point: RecordedPoint) {
  const bindings = Object.entries(point.display_point ?? point.point ?? {})
    .map(([name, value]) => `${name} ${formatValue(value)}`);
  return [`#${point.index + 1}`, ...bindings].join(" · ");
}

export interface RecordedSelection {
  run: RecordedRun | null;
  errorInControls?: boolean;
  runs: RecordedRun[];
  loading: boolean;
  selectRun: (id: string) => void;
  refresh: () => void;
  plotPointPicker?: boolean;
  workspaceId?: string;
  actions?: ReactNode;
}

export default function RecordedController({
  run, runs, loading, selectRun, refresh, plotPointPicker = false, workspaceId, actions, errorInControls,
}: RecordedSelection) {
  const location = useLocation();
  const navigate = useNavigate();
  const search = new URLSearchParams(location.search);
  const runId = run?.id;
  const requestedPoint = search.get("point");
  const pointNumber = requestedPoint !== null && /^\d+$/.test(requestedPoint) ? Number(requestedPoint) : NaN;
  const queryPoint = Number.isSafeInteger(pointNumber) ? pointNumber : undefined;
  const [pointSnapshot, setPointSnapshot] = useState<{ point?: RecordedPoint; error?: string; key: string }>();
  const [pointRevision, refreshPoint] = useState(0);
  const [requestedShots, setRequestedShots] = useState<string>();

  const points = run?.results ?? [];
  const index = requestedPoint === null ? points[0]?.index : queryPoint;
  const pointSummary = points.find(point => point.index === index);
  const pointKey = runId && pointSummary ? JSON.stringify([runId, index, run?.status, pointRevision]) : undefined;
  useEffect(() => {
    if (!runId || index === undefined || !pointKey) return;
    let current = true;
    rpc<RecordedPoint>("get_point", { id: runId, index })
      .then(point => { if (current) setPointSnapshot({ key: pointKey, point }); })
      .catch(error => { if (current) setPointSnapshot({ key: pointKey, error: message(error) }); });
    return () => { current = false; };
  }, [index, pointKey, runId]);

  const pointState = pointKey && pointSnapshot?.key === pointKey ? pointSnapshot : undefined;
  const point = pointState?.point;
  const pointMissing = run && requestedPoint !== null && !pointSummary;
  useEffect(() => {
    if (!workspaceId || !runId || pointMissing) return;
    const query = new URLSearchParams(location.search);
    if (query.get("run") === runId) rememberWorkspaceRunPoint(workspaceId, query);
  }, [workspaceId, runId, pointMissing, location.search]);
  const metrics = Object.entries(point?.metrics ?? pointSummary?.metrics ?? {});
  const runOnly = !points.length && requestedPoint === null;
  const names = getArtifacts(point?.artifacts ?? (runOnly ? run?.artifacts : undefined));
  const controllerName = names.includes("controller") ? "controller" : undefined;
  const measurementName = names.includes(measurementArtifact) ? measurementArtifact : undefined;
  const acquisitionName = names.includes(acquisitionArtifact) ? acquisitionArtifact : undefined;
  const shotsName = names.includes(shotsArtifact) ? shotsArtifact : undefined;
  const iqName = names.includes(iqArtifact) ? iqArtifact : undefined;
  const densityName = names.includes(densityArtifact) ? densityArtifact : undefined;
  const shotKey = shotsName && runId ? JSON.stringify([runId, point?.index]) : undefined;
  const shotsOpen = shotKey !== undefined && shotKey === requestedShots;
  const controller = useArtifact(runId, controllerName, point?.index);
  const measurements = useArtifact(runId, measurementName, point?.index);
  const acquisition = useArtifact(runId, acquisitionName, point?.index);
  const shots = useArtifact(runId, shotsOpen ? shotsName : undefined, point?.index);
  const iq = useArtifact(runId, iqName, point?.index);
  const density = useArtifact(runId, densityName, point?.index);
  const controllerProgram = useMemo(() => {
    if (controller.value?.encoding !== "utf-8") return;
    try { return JSON.parse(controller.value.text) as unknown; } catch { return undefined; }
  }, [controller.value]);

  const routine = run?.recipe?.routine;
  const composition = routine?.options?.control_composition;
  const language = routine?.kind === "visual" ? routine.options?.language : routine?.kind;
  const sdkSimulation = run?.execution?.mode === "simulator" && language === "python";
  const snapshotsLoading = loading || Boolean(pointKey && !pointState);
  const statusError = pointState?.error ?? (errorInControls || run?.error === undefined ? undefined : message(run.error));
  const source = run && !run.source_inputs?.length ? sourceQuery(run, point) : undefined;
  const outputDownloads = names.filter(name => !inlineArtifacts.has(name) && isOutputDownload(name));
  const runDownloads = runOnly ? [] : getArtifacts(run?.artifacts).filter(name => !inlineArtifacts.has(name) && isOutputDownload(name));
  const hasDownloads = outputDownloads.length + runDownloads.length > 0;
  const hasReadout = Boolean(measurementName || acquisitionName || shotsName || iqName || point?.record_count ||
    (Array.isArray(point?.measurements) && point.measurements.length) || (Array.isArray(point?.branches) && point.branches.length));
  const anchor = location.hash.slice(1) || (search.get("view") === "measurements" ? "measurements" : "");
  const anchorPending = snapshotsLoading || (anchor === "iq" && iq.loading) ||
    (anchor === "density-matrix" && density.loading) || (anchor === "envelopes" && controller.loading);
  useEffect(() => {
    if (!runId || pointMissing || anchorPending || !outputAnchors.has(anchor)) return;
    document.getElementById(anchor)?.scrollIntoView?.({ block: "start" });
  }, [anchor, anchorPending, index, pointMissing, runId]);

  return <section id="recorded-run" aria-labelledby="recorded-outputs-title" className="min-w-0 scroll-mt-24 space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 id="recorded-outputs-title" className="pl-section-title">Recorded outputs</h2>
      {actions}
    </div>
    <div className={panelStyle}>
      <div className="flex min-w-0 flex-wrap items-end gap-2">
        <label className="min-w-0 grow basis-52 space-y-1 text-xs text-[var(--pl-fg-muted)]">
          <span>Recorded run</span>
          <select className={fieldStyle} value={runId ?? ""} disabled={loading || !runs.length}
            onChange={event => selectRun(event.currentTarget.value)}>
            <option value="" disabled>{loading ? "Loading runs…" : "Select a run"}</option>
            {runId && !runs.some(item => item.id === runId) && <option value={runId}>{runId.slice(0, 12)}</option>}
            {runs.map(item => <option key={item.id} value={item.id}>
              {item.recipe?.name ?? item.recipe_path ?? "Run"} · {item.action === "compile" ? "Compile" : "Run"} · {statusLabel(item.status)} · {item.id.slice(0, 8)}
            </option>)}
          </select>
        </label>
        {(!plotPointPicker && points.length > 1 || pointMissing) && <label className="min-w-0 grow basis-36 space-y-1 text-xs text-[var(--pl-fg-muted)]">
          <span>Recorded point</span>
          <select className={fieldStyle} value={index ?? ""} onChange={event => {
            const next = new URLSearchParams(search);
            if (runId) next.set("run", runId);
            next.set("point", event.currentTarget.value);
            navigate({ pathname: location.pathname, search: next.toString(), hash: location.hash }, { replace: true });
          }}>
            {pointMissing && <option disabled value={index ?? ""}>{queryPoint === undefined ? "Invalid point" : `#${queryPoint + 1} unavailable`}</option>}
            {points.map(result => <option value={result.index} key={result.index}>{pointLabel(result)}</option>)}
          </select>
        </label>}
        <button type="button" className="pl-button pl-button--sm" onClick={() => { refresh(); refreshPoint(value => value + 1); }}
          disabled={loading || (!run && !runs.length)}>Refresh</button>
      </div>
      {run && <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--pl-fg-muted)]">
        {run.action === "compile" && <span>Compile output</span>}
        <span className="pl-badge">{statusLabel(run.status)}</span>
        {run.execution?.backend ?? run.execution?.mode}
        {points.length > 1 && <span>{run.completed_points ?? points.length} of {run.point_count ?? points.length} points recorded</span>}
      </div>}
      {run?.action === "compile" && <p className="text-xs text-[var(--pl-fg-muted)]">
        Choose Run experiment to simulate the saved experiment and generate results.
      </p>}
      {typeof composition === "string" && <p className="break-words text-xs text-[var(--pl-fg-muted)]">
        Recorded control composition <code>{composition}</code>
      </p>}
      {statusError && <p role="alert" className="break-words text-xs text-[var(--pl-danger-fg)]">{statusError}</p>}
      {pointMissing && <p role="status" className="text-xs text-[var(--pl-fg-muted)]">This point has no recorded result. Select another point to view its outputs.</p>}
      {plotPointPicker && points.length > 1 && pointSummary && <p className="break-words text-xs text-[var(--pl-fg-muted)]">
        Recorded point <span className="font-mono">{pointLabel(pointSummary)}</span>
      </p>}
      {snapshotsLoading && <p role="status" className="text-xs text-[var(--pl-fg-muted)]">Loading recorded outputs…</p>}
      {!run && !snapshotsLoading && <p className="text-xs text-[var(--pl-fg-muted)]">Run an experiment to record outputs here.</p>}
      {!snapshotsLoading && metrics.length > 0 && <div className="space-y-2">
        <h3 className="text-xs font-semibold">Metrics</h3>
        <Metrics values={metrics} model={run?.simulation_model} />
      </div>}
      {run?.simulation_model && <RecordedSimulationModel key={run.id} model={run.simulation_model}
        populations={point?.populations} hasDensityMatrix={Boolean(densityName)} />}
      {(hasReadout || densityName || controllerName || hasDownloads) && <nav aria-label="Recorded output views" className="flex flex-wrap gap-2">
        {hasReadout && <Link className="pl-button pl-button--sm" to={{ search: location.search, hash: "measurements" }}>Readout</Link>}
        {iqName && <Link className="pl-button pl-button--sm" to={{ search: location.search, hash: "iq" }}>I/Q scatter</Link>}
        {densityName && <Link className="pl-button pl-button--sm" to={{ search: location.search, hash: "density-matrix" }}>Density matrix</Link>}
        {controllerName && <Link className="pl-button pl-button--sm" to={{ search: location.search, hash: "envelopes" }}>Waveform envelopes</Link>}
        {hasDownloads && <Link className="pl-button pl-button--sm" to={{ search: location.search, hash: "core" }}>Downloads</Link>}
      </nav>}
      {run && <>
        <RecordedSimulationRun key={run.id} run={run} point={point} disabled={loading} refresh={refresh} />
        <RecordedSourceInputs key={`source-inputs:${run.id}`} run={run} point={point?.index} />
      </>}
      {source && <Link className={linkStyle} to={source.href}>Open captured source</Link>}
    </div>

    {run && !pointMissing && (run.action !== "compile" || hasReadout) && <section id="measurements" aria-labelledby="recorded-readout-title" className="scroll-mt-24 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="recorded-readout-title" className="pl-section-title">Readout</h3>
        {hasReadout && <LearnButton topic="pulse_lab_readout_counts" compact />}
      </div>
      <div className={panelStyle}>
        {iqName && <div id="iq" className="scroll-mt-24">
          <RecordedIqScatter key={`${run.id}:${point?.index}`} artifact={iq.value}
            loading={iq.loading} error={iq.error} download={artifactHref(run, iqName, point?.index)}
            origin={run.recorded_iq} hardware={run.execution?.mode === "hardware"}
            transfer={!browserRuntime && sdkSimulation && run.input_revision && point && run.status === "succeeded"
              ? { id: run.id, input_revision: run.input_revision, index: point.index } : undefined} />
        </div>}
        {acquisitionName && <RecordedAcquisitionWindows artifact={acquisition.value}
          loading={acquisition.loading} error={acquisition.error} download={artifactHref(run, acquisitionName, point?.index)} />}
        {!run.recorded_iq && <RecordedMeasurements key={`${run.id}:${index}`} point={point} artifact={measurements.value}
          loading={snapshotsLoading || measurements.loading} error={measurements.error}
          download={measurementName ? artifactHref(run, measurementName, point?.index) : undefined}
          shotsDownload={shotsName ? artifactHref(run, shotsName, point?.index) : undefined} />}
        {shotKey && <div className="space-y-2 text-xs">
          <button type="button" className="pl-button pl-button--sm" aria-expanded={shotsOpen} aria-controls="shot-counts"
            onClick={() => setRequestedShots(shotsOpen ? undefined : shotKey)}>{shotsOpen ? "Hide shot counts" : "Show shot counts"}</button>
          <div id="shot-counts" hidden={!shotsOpen}>
            {shotsOpen && <RecordedShotCounts key={shotKey} artifact={shots.value} loading={shots.loading} error={shots.error} />}
          </div>
        </div>}
      </div>
    </section>}

    {run && densityName && <div id="density-matrix" className={`scroll-mt-24 ${panelStyle}`}>
      <RecordedDensityMatrix key={`${run.id}:${point?.index}`} artifact={density.value}
        loading={density.loading} error={density.error} download={artifactHref(run, densityName, point?.index)} />
    </div>}

    {run && controllerName && <section id="envelopes" aria-labelledby="recorded-envelope-title" className="scroll-mt-24 space-y-2">
      <h3 id="recorded-envelope-title" className="pl-section-title">Waveform envelopes</h3>
      <div className={panelStyle}>
        <RecordedWaveforms key={`${runId}:${index}`} program={controllerProgram}
          status={controller.error ?? (controller.loading ? "Loading waveform envelopes…" :
            controller.value?.encoding === "download" ? "This waveform export is too large to display." : undefined)} />
        {controller.value?.encoding === "download" &&
          <a className={linkStyle} href={artifactHref(run, controllerName, point?.index)}
            download={browserRuntime ? undefined : true}>Download waveform export</a>}
      </div>
    </section>}

    {run && hasDownloads && <section id="core" aria-labelledby="recorded-downloads-title" className="scroll-mt-24 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="recorded-downloads-title" className="pl-section-title">Output downloads</h3>
        <LearnButton topic="pulse_lab_download_results" compact />
      </div>
      <ul className={panelStyle}>
        {outputDownloads.map(name => <li key={name}>
          <a className={linkStyle} href={artifactHref(run, name, point?.index)} download={browserRuntime ? undefined : true}>
            Download {artifactLabel(name)}
          </a>
        </li>)}
        {runDownloads.map(name => <li key={`run:${name}`}>
          <a className={linkStyle} href={artifactHref(run, name)} download={browserRuntime ? undefined : true}>
            Download {artifactLabel(name)} (whole run)
          </a>
        </li>)}
      </ul>
    </section>}
  </section>;
}
