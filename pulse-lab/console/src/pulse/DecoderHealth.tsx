// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Panel from "../components/common/Panel";
import QecReadoutMappingEditor from "./QecReadoutMappingEditor";
import QecMemoryPanel from "./QecMemoryPanel";
import RecordedDetectorRounds from "./RecordedDetectorRounds";
import StarterDetectorPanel from "./StarterDetectorPanel";
import PulseEvidenceGuide from "./qec/PulseEvidenceGuide";
import { showQecOverview } from "./qec/navigation";
import { starterDetectorFixture } from "./starterDetectors";
import {
  artifactLabel, formatValue, getArtifacts, isActive, record, sourceQuery, statusLabel,
  type RecordedArtifact, type RecordedPoint, type RecordedRun,
} from "../components/controller/recordedTypes";
import {
  decoderBranchCalls, decoderDiagnostics, decoderEvidencePoint, decoderMetrics, decoderSummary,
  hasConfiguredDecoder, hasDecoderEvidence, isDecoderArtifact, type DecoderCall,
} from "./decoderData";
import { rpc, scopedUrl } from "./rpc";

const muted = "text-[var(--pl-fg-muted)]";
const input = "h-8 w-full min-w-0 rounded border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2 text-xs";
const button = "pl-button";
const link = "text-[var(--pl-accent-fg)] underline underline-offset-2";
const card = "min-w-0 bg-[var(--pl-surface-1)] p-3";
const cardTitle = "pl-eyebrow";
const pageSize = 20;

const message = (error: unknown) => error instanceof Error ? error.message : formatValue(record(error).message ?? error);
const ns = (value?: number) => value === undefined ? "—" : `${formatValue(value)} ns`;
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumSignificantDigits: 4 });

function pointLabel(point: RecordedPoint) {
  const bindings = Object.entries(point.display_point ?? point.point ?? {}).map(([key, value]) => `${key} ${formatValue(value)}`);
  return [`#${point.index + 1}`, ...bindings].join(" · ");
}

function runLabel(run: RecordedRun) {
  const time = run.created_at ? new Date(run.created_at) : undefined;
  const date = time && Number.isFinite(time.getTime()) ? time.toLocaleString() : undefined;
  const routine = run.recipe?.routine;
  const adapter = routine?.kind === "visual" ? record(routine.options).language : routine?.kind;
  const adapterLabel = adapter === "rust" ? "Rust" : adapter === "python" ? "Python" : adapter === "command" ? "Command" : undefined;
  const decoder = hasDecoderEvidence(run) ? "Decoder evidence" : hasConfiguredDecoder(routine?.options) ? "Decoder configured" : undefined;
  return [run.recipe?.name, adapterLabel, run.id.slice(0, 8), decoder, date, statusLabel(run.status)].filter(Boolean).join(" · ");
}

function callOutcome(call: DecoderCall) {
  if (call.inTime === true) return <span className="pl-chip pl-chip--succeeded">On time</span>;
  if (call.inTime === false) return <span className="pl-chip pl-chip--failed">Late</span>;
  return <span className={muted}>Unreported</span>;
}

function FeedbackTable({ calls }: { calls: DecoderCall[] }) {
  const [page, setPage] = useState(0);
  const pageCount = Math.ceil(calls.length / pageSize);
  const visiblePage = Math.max(0, Math.min(page, pageCount - 1));
  const visible = calls.slice(pageSize * visiblePage, pageSize * (visiblePage + 1));
  const hasBranches = calls.some(call => call.branchIndex !== undefined);
  return <div className="space-y-2">
    <div className="max-h-[28rem] overflow-auto rounded-md border border-[var(--pl-line)] bg-[var(--pl-surface-1)]">
      <table aria-label="Decoder feedback records" className="w-full min-w-[38rem] text-left text-xs tabular-nums">
        <thead className="sticky top-0 bg-[var(--pl-surface-2)] text-[var(--pl-fg-muted)]">
          <tr>{["Function", ...(hasBranches ? ["Branch"] : []), "Started (ns)", "Latency (ns)", "Deadline (ns)", "Outcome", "Input / answer"].map(title =>
            <th key={title} scope="col" className="whitespace-nowrap px-2 py-2 font-medium">{title}</th>)}</tr>
        </thead>
        <tbody>{visible.map((call, index) => <tr key={index} className="border-t border-[var(--pl-line)] align-top hover:bg-[var(--pl-surface-2)]">
          <th scope="row" className="max-w-52 break-all px-2 py-2 font-mono font-medium">{call.name}</th>
          {hasBranches && <td className="whitespace-nowrap px-2 py-2 font-mono">
            {call.branchIndex === undefined ? "—" : `#${call.branchIndex + 1}`}
            {call.branchProbability !== undefined && <span className={`ml-1 ${muted}`}>{percent.format(call.branchProbability)}</span>}
          </td>}
          {[call.startNs, call.latencyNs, call.deadlineNs].map((value, cell) =>
            <td key={cell} className="px-2 py-2 font-mono tabular-nums">{formatValue(value)}</td>)}
          <td className="whitespace-nowrap px-2 py-2">{callOutcome(call)}</td>
          <td className="min-w-24 px-2 py-2">
            {call.inputs === undefined && call.answer === undefined ? "—" : <details>
              <summary className={`cursor-pointer ${link}`}>Inspect</summary>
              <dl className="mt-2 space-y-1 font-mono">
                {([["Inputs", call.inputs], ["Answer", call.answer]] as const).map(([name, value]) => value !== undefined &&
                  <div key={name}><dt className={muted}>{name}</dt><dd className="max-h-24 overflow-auto break-all">{formatValue(value)}</dd></div>)}
              </dl>
            </details>}
          </td>
        </tr>)}</tbody>
      </table>
    </div>
    {pageCount > 1 && <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
      <button type="button" className={`${button} pl-button--sm`} disabled={!visiblePage} onClick={() => setPage(visiblePage - 1)}>Previous</button>
      <span className={`${muted} tabular-nums`}>{visiblePage * pageSize + 1}–{visiblePage * pageSize + visible.length} of {calls.length}</span>
      <button type="button" className={`${button} pl-button--sm`} disabled={visiblePage >= pageCount - 1} onClick={() => setPage(visiblePage + 1)}>Next</button>
    </div>}
  </div>;
}

async function readJsonArtifact(id: string, name: string, index?: number) {
  const artifact = await rpc<RecordedArtifact>("read_artifact", { id, name, ...(index === undefined ? {} : { index }) });
  if (artifact.encoding !== "utf-8") throw new Error(`${name} is available as a raw download.`);
  return artifact.text;
}

function artifactHref(id: string, name: string, index?: number) {
  const query = new URLSearchParams({ id, name });
  if (index !== undefined) query.set("index", String(index));
  return scopedUrl("/artifact?" + query);
}

export default function DecoderHealth({ starter, workspaceRevision, onInterpreterSettings }: {
  starter?: string;
  workspaceRevision?: number;
  onInterpreterSettings?: () => void;
}) {
  const [search, setSearch] = useSearchParams();
  const requestedRun = search.get("run");
  const discoverDefault = requestedRun === null;
  const showOverview = showQecOverview(search);
  const fixture = showOverview ? starterDetectorFixture(starter) : undefined;
  const [revision, refresh] = useState(0);
  const [listing, setListing] = useState<{ runs?: RecordedRun[]; error?: string }>();
  const [runLoad, setRunLoad] = useState<{ id: string; value?: RecordedRun; error?: string }>();
  const [pointLoad, setPointLoad] = useState<{ key: string; value?: RecordedPoint; error?: string }>();
  const [evidenceLoad, setEvidenceLoad] = useState<{
    key: string; report?: ReturnType<typeof decoderDiagnostics>; fullBranches?: unknown[]; problems: string[];
  }>();

  useEffect(() => {
    let current = true;
    rpc<RecordedRun[]>("list_runs", discoverDefault ? { decoder_discovery: true } : undefined).then(runs => {
      if (current) setListing({ runs: runs.filter(run => run.action === "run") });
    }).catch(error => { if (current) setListing({ error: message(error) }); });
    return () => { current = false; };
  }, [discoverDefault, revision]);

  const runs = listing?.runs ?? [];
  const firstEvidence = runs.find(run => run.status === "succeeded" && hasDecoderEvidence(run));
  const firstDecoder = runs.find(run => run.status === "succeeded" && hasConfiguredDecoder(run.recipe?.routine?.options));
  const runId = requestedRun ?? firstEvidence?.id ?? firstDecoder?.id;
  const runState = runLoad?.id === runId ? runLoad : undefined;
  const run = runState?.value;
  useEffect(() => {
    if (!runId) return;
    let current = true;
    let timer: number | undefined;
    async function read(id: string) {
      try {
        const value = await rpc<RecordedRun>("get_run", { id });
        if (!current) return;
        setRunLoad({ id, value });
        if (isActive(value.status)) timer = window.setTimeout(() => void read(id), 1500);
      } catch (error) {
        if (current) setRunLoad({ id, error: message(error) });
      }
    }
    void read(runId);
    return () => { current = false; window.clearTimeout(timer); };
  }, [revision, runId]);

  const points = run?.results ?? [];
  const requestedPoint = search.get("point");
  const preferredPoint = decoderEvidencePoint(run);
  const index = requestedPoint === null
    ? points.find(point => point.index === preferredPoint)?.index ?? points[0]?.index
    : points.find(point => String(point.index) === requestedPoint)?.index;
  const pointKey = runId && index !== undefined ? JSON.stringify([runId, index, run?.status]) : undefined;
  const pointState = pointLoad?.key === pointKey ? pointLoad : undefined;
  const point = pointState?.value;
  useEffect(() => {
    if (!runId || !pointKey || index === undefined) return;
    let current = true;
    rpc<RecordedPoint>("get_point", { id: runId, index }).then(value => {
      if (current) setPointLoad({ key: pointKey, value });
    }).catch(error => { if (current) setPointLoad({ key: pointKey, error: message(error) }); });
    return () => { current = false; };
  }, [index, pointKey, revision, runId]);

  const artifacts = getArtifacts(point?.artifacts);
  const runArtifacts = getArtifacts(run?.artifacts).filter(isDecoderArtifact);
  const pointDiagnostic = artifacts.find(isDecoderArtifact);
  const diagnosticName = pointDiagnostic ?? runArtifacts[0];
  const diagnosticIndex = pointDiagnostic ? index : undefined;
  const previewBranches = Array.isArray(point?.branches) ? point.branches : [];
  const hasTruncatedBranches = (point?.branch_count ?? 0) > previewBranches.length;
  const branchName = hasTruncatedBranches && artifacts.includes("measurement_branches") ? "measurement_branches" : undefined;
  const evidenceKey = runId && (diagnosticName || branchName)
    ? JSON.stringify([runId, pointKey, diagnosticName, diagnosticIndex, branchName]) : undefined;
  const evidence = evidenceLoad?.key === evidenceKey ? evidenceLoad : undefined;
  useEffect(() => {
    if (!runId || !evidenceKey) return;
    let current = true;
    const diagnostics = diagnosticName ? readJsonArtifact(runId, diagnosticName, diagnosticIndex).then(decoderDiagnostics) : Promise.resolve(undefined);
    const branches = branchName && index !== undefined ? readJsonArtifact(runId, branchName, index).then(raw => {
      const payload = record(JSON.parse(raw));
      if (!Array.isArray(payload.branches)) throw new Error("The branch export does not contain branch records.");
      return payload.branches as unknown[];
    }) : Promise.resolve(undefined);
    void Promise.allSettled([diagnostics, branches]).then(([report, fullBranches]) => {
      if (!current) return;
      setEvidenceLoad({
        key: evidenceKey,
        report: report.status === "fulfilled" ? report.value : undefined,
        fullBranches: fullBranches.status === "fulfilled" ? fullBranches.value : undefined,
        problems: [report, fullBranches].flatMap(result => result.status === "rejected" ? [message(result.reason)] : []),
      });
    });
    return () => { current = false; };
  }, [branchName, diagnosticIndex, diagnosticName, evidenceKey, index, revision, runId]);

  const branchCalls = decoderBranchCalls(evidence?.fullBranches ?? previewBranches);
  const reportedCalls = evidence?.report?.calls ?? [];
  const calls = reportedCalls.length && (pointDiagnostic || !branchCalls.length) ? reportedCalls : branchCalls;
  const pointMetrics = decoderMetrics(point?.metrics);
  const reportedMetrics = evidence?.report?.metrics ?? [];
  const metrics = new Map(pointDiagnostic ? [...pointMetrics, ...reportedMetrics] : [...reportedMetrics, ...pointMetrics]);
  const artifactLinks = [...artifacts.map(name => ({ name, index })), ...runArtifacts.map(name => ({ name, index: undefined }))];
  const summary = decoderSummary(calls);
  const error = listing?.error ?? runState?.error ?? pointState?.error;
  const waiting = !listing || Boolean(runId && !runState) || Boolean(pointKey && !pointState) || Boolean(evidenceKey && !evidence);
  const source = run && point ? sourceQuery(run, point) : undefined;
  const workingRecipe = search.get("working_recipe");
  const controller = run && point ? `/run?${new URLSearchParams({
    run: run.id, point: String(point.index), view: "measurements", ...(workingRecipe && { recipe: workingRecipe }),
  })}#measurements` : undefined;
  const origin = run?.execution?.mode === "hardware" ? "Hardware recording" :
    run?.execution?.mode === "simulator" ? "Pulse simulation recording" :
      run?.execution?.mode === "recorded" ? "Imported recording" : undefined;
  const readoutMapping = run?.recipe?.routine?.options?.qec_readouts;
  const hasShots = artifacts.includes("shot_records");
  const mappingPath = hasShots && run?.status === "succeeded" ? run.recipe_path : undefined;
  const overviewSearch = new URLSearchParams(search);
  overviewSearch.set("overview", "1");
  function inspectionSearch() {
    return new URLSearchParams(showOverview ? overviewSearch : search);
  }
  function chooseRun(id: string) {
    const next = inspectionSearch();
    next.set("run", id);
    next.delete("point");
    setSearch(next);
  }
  function choosePoint(value: string) {
    if (!runId) return;
    const next = inspectionSearch();
    next.set("run", runId);
    next.set("point", value);
    setSearch(next);
  }
  let mappingSearch: string | undefined;
  if (mappingPath && runId && point) {
    const selection = inspectionSearch();
    selection.set("run", runId);
    selection.set("point", String(point.index));
    mappingSearch = selection.toString();
  }

  return <div className="min-w-0 space-y-3">
    <div id="decoder" className="scroll-mt-24 space-y-3">
      <header className="pl-page-head">
        <div className="min-w-0">
          <h1 className="pl-page-head__title">Decoder health</h1>
          <p className="pl-page-head__lede">Inspect detector events and decoder feedback from a Pulse run. The simulation and examples use modeled faults.</p>
        </div>
        {!showOverview && <Link className={button} to={{ search: overviewSearch.toString(), hash: "detector-simulation" }}>
          Show QEC simulation
        </Link>}
      </header>
      <PulseEvidenceGuide runPoint={controller} mappingSearch={mappingSearch} />
      {showOverview && <QecMemoryPanel key={starter ?? "workspace"} starter={starter}
        workspaceRevision={workspaceRevision} onInterpreterSettings={onInterpreterSettings} />}
      {fixture && <StarterDetectorPanel key={fixture.name} fixture={fixture} />}
      <div className="flex flex-wrap items-center gap-2 pt-2">
        <h2 className="pl-section-title">Recorded runs</h2>
        {origin && <span className="pl-badge">{origin}</span>}
      </div>
      <div className="flex flex-wrap items-end gap-2 rounded-md border border-[var(--pl-line)] bg-[var(--pl-surface-1)] p-2.5">
        <label className={`min-w-0 grow basis-64 space-y-1 text-xs ${muted}`}>Run
          <select aria-label="Run" className={`${input} block text-[var(--pl-fg)]`} value={runId ?? ""}
            disabled={!runs.length} onChange={event => chooseRun(event.target.value)}>
            <option value="">{!listing ? "Loading runs…" : runs.length ? "Choose a recorded run" : "No recorded runs"}</option>
            {runId && !runs.some(item => item.id === runId) && <option value={runId}>{run ? runLabel(run) : runId}</option>}
            {runs.map(item => <option key={item.id} value={item.id}>{runLabel(item)}</option>)}
          </select>
        </label>
        <label className={`min-w-0 grow basis-40 space-y-1 text-xs ${muted}`}>Point
          <select aria-label="Point" className={`${input} block text-[var(--pl-fg)]`} value={index ?? ""}
            disabled={!points.length} onChange={event => choosePoint(event.target.value)}>
            {index === undefined && <option value="">{points.length ? "Choose a recorded point" : "No recorded points"}</option>}
            {points.map(item => <option key={item.index} value={item.index}>{pointLabel(item)}</option>)}
          </select>
        </label>
        <button className={button} type="button" onClick={() => refresh(value => value + 1)}>Refresh</button>
      </div>
      {error && <p role="alert" className="text-xs text-[var(--pl-danger-fg)]">{error}</p>}
      {waiting && !error && <p role="status" className={`text-xs ${muted}`}>Loading recorded decoder data…</p>}
      {!waiting && !error && !runs.length && !runId && <div className="pl-empty">
        <p className="pl-empty__title">No experiment runs are recorded in this project.</p>
        <p>Record a Pulse experiment in Run to inspect its readouts or decoder feedback here.</p>
      </div>}
      {run && requestedPoint !== null && index === undefined && (
        <p role="status" className={`text-xs ${muted}`}>The requested point has no recorded result. Choose another point to inspect it.</p>
      )}
      {run && <dl className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-[var(--pl-line)] bg-[var(--pl-line)] shadow-sm sm:grid-cols-3">
        <div className={card}>
          <dt className={cardTitle}>Run status</dt>
          <dd className="mt-1 text-sm font-semibold">{statusLabel(run.status)}</dd>
          <dd className={`mt-1 break-words text-xs ${muted}`}>
            {[run.execution?.backend === "simulator" ? undefined : run.execution?.backend, run.recipe?.target].filter(Boolean).join(" · ")}
          </dd>
        </div>
        <div className={card}>
          <dt className={cardTitle}>Deadline outcomes</dt>
          <dd className={`mt-1 text-sm font-semibold tabular-nums ${summary.late ? "text-[var(--pl-danger-fg)]" : ""}`}>
            {summary.onTime || summary.late ? `${summary.onTime} on time · ${summary.late} late` : "Unreported"}
          </dd>
          {calls.length > 0 && <dd className={`mt-1 text-xs ${muted}`}>{summary.unknown} unreported</dd>}
        </div>
        <div className={card}>
          <dt className={cardTitle}>Median recorded latency</dt>
          <dd className="mt-1 text-sm font-semibold tabular-nums">{summary.median === undefined ? "Unreported" : ns(summary.median)}</dd>
          {summary.latencyCount > 0 && <dd className={`mt-1 text-xs ${muted}`}>{summary.latencyCount} timed feedback records</dd>}
        </div>
      </dl>}
      {run?.error !== undefined && <p role="alert" className="break-words text-xs text-[var(--pl-danger-fg)]">{message(run.error)}</p>}
    </div>

    <div className="grid min-w-0 items-start gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(15rem,23%)]">
      <div id="telemetry" className="min-w-0 scroll-mt-24">
        <Panel title="Decoder telemetry">
          <div className="space-y-3">
            {evidence?.problems.map(problem => <p role="status" key={problem} className={`break-words text-xs ${muted}`}>{problem}</p>)}
            {evidence?.report && !pointDiagnostic && <p className={`text-xs ${muted}`}>Run-wide telemetry</p>}
            {evidence?.report?.status && <p className="break-words text-xs">
              <strong>{evidence.report.decoder ?? "Decoder"}</strong> · {evidence.report.status}
            </p>}
            {metrics.size > 0 && <dl className="grid gap-2 border-b border-[var(--pl-line)] pb-3 sm:grid-cols-2 lg:grid-cols-3">
              {[...metrics].map(([name, value]) => <div key={name} className="min-w-0 text-xs">
                <dt className={`break-all ${muted}`}>{name}</dt><dd className="font-mono">{formatValue(value)}</dd>
              </div>)}
            </dl>}
            {calls.length > 0 ? <>
              {calls.some(call => call.branchIndex !== undefined) && <p className={`text-xs ${muted}`}>
                One record per decoder call in each available branch. Branch percentages are modeled probabilities.
              </p>}
              {hasTruncatedBranches && !evidence?.fullBranches && !evidence?.report?.calls.length && <p className={`text-xs ${muted}`}>
                Showing {previewBranches.length} of {point?.branch_count} recorded branches.
              </p>}
              <FeedbackTable key={pointKey} calls={calls} />
            </> : !waiting && <div className="pl-empty"><p>
              {!point ? "Select a run with a recorded point." : metrics.size > 0 || evidence?.report?.status
                ? "This point has no call-level records." : "This point contains no named decoder feedback or decoder metrics."}
            </p></div>}
            {readoutMapping !== undefined && runId && point && run?.status === "succeeded" &&
              <RecordedDetectorRounds key={`readouts:${pointKey}:${revision}`} run={runId} point={point.index}
                mapping={readoutMapping} hasShots={hasShots} pointMeasurements={point.measurements} />}
            {run && mappingPath && point &&
              <QecReadoutMappingEditor key={`mapping:${pointKey}:${revision}`} run={run}
                path={mappingPath} point={point.index} pointMeasurements={point.measurements} />}
          </div>
        </Panel>
      </div>
      <div id="decoder-artifacts" className="min-w-0 scroll-mt-24">
        <Panel title="Recorded artifacts">
          {source && <p className="mb-3 break-words text-xs"><Link to={source.href} className={link}>Captured source</Link></p>}
          {runId && artifactLinks.length > 0 ? <ul className="space-y-2 text-xs">
            {artifactLinks.map(({ name, index: artifactIndex }) => <li key={`${artifactIndex}:${name}`} className="min-w-0 break-all">
              <a href={artifactHref(runId, name, artifactIndex)} className={link} download={browserRuntime ? undefined : true}>
                {artifactIndex === undefined ? "Run telemetry · " + name : isDecoderArtifact(name) ? "Decoder telemetry · " + name : artifactLabel(name)}
              </a>
            </li>)}
          </ul> : <div className="pl-empty"><p>No artifacts for the selected point.</p></div>}
        </Panel>
      </div>
    </div>
  </div>;
}
import { browserRuntime } from "./runtimeMode";
