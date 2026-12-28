import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import SectionHeader from "../common/SectionHeader";
import { rpc, scopedUrl } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import { decoderBranchCalls, decoderEvidencePoint, decoderMetrics, isDecoderArtifact } from "../../pulse/decoderData";
import RecordedAcquisitionWindows from "./RecordedAcquisitionWindows";
import RecordedDensityMatrix from "./RecordedDensityMatrix";
import RecordedIqScatter from "./RecordedIqScatter";
import RecordedMeasurements from "./RecordedMeasurements";
import RecordedMotionRoutes from "./RecordedMotionRoutes";
import RecordedReadoutRouting from "./RecordedReadoutRouting";
import RecordedPulseTimeline from "./RecordedPulseTimeline";
import RecordedSharedOutputs from "./RecordedSharedOutputs";
import RecordedShotCounts from "./RecordedShotCounts";
import RecordedSimulationRun from "./RecordedSimulationRun";
import RecordedSourceInputs from "./RecordedSourceInputs";
import RecordedWaveforms from "./RecordedWaveforms";
import {
  artifactLabel, broadcastQudits, buildTimeline, controllerReadoutRoutes, formatValue, getArtifacts, graphQuery, operationTone, record,
  recordedControllerPartition, recordedSharedOutputs, requestedControllerPartition, scheduleEvents, sourceQuery, statusLabel,
  type Fields, type RecordedArtifact, type RecordedReadoutRoute,
  type RecordedPoint, type RecordedRun, type ScheduleEvent,
} from "./recordedTypes";

const panelStyle = "min-w-0 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-3";
const fieldStyle = "max-w-full min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)]";
const controlStyle = "rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)] hover:border-[var(--accent)] disabled:opacity-40";
const linkStyle = "text-[var(--accent)] underline underline-offset-2 hover:text-[var(--text)]";
const PAGE_SIZE = 100;
const MEASUREMENT_ARTIFACT = "measurement_branches";
const ACQUISITION_ARTIFACT = "acquisition_windows";
const SHOT_ARTIFACT = "shot_records";
const IQ_ARTIFACT = "iq_samples";
const DENSITY_ARTIFACT = "density_matrix";

const message = (error: unknown) => error instanceof Error ? error.message : typeof error === "string" ? error : formatValue(record(error).message ?? error);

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

function Facts({ values }: { values: Array<[string, unknown]> }) {
  return <dl className="grid grid-cols-2 gap-x-3 gap-y-2 text-xs sm:grid-cols-3">
    {values.filter(([, value]) => value !== undefined && value !== null).map(([label, value]) => <div key={label} className="min-w-0">
      <dt className="text-[var(--muted)]">{label}</dt>
      <dd className="break-words font-mono">{formatValue(value)}</dd>
    </div>)}
  </dl>;
}

function pointLabel(point: RecordedPoint) {
  const values = point.display_point ?? point.point ?? {};
  const bindings = Object.entries(values).map(([name, value]) => `${name} ${formatValue(value)}`);
  return `#${point.index + 1}${bindings.length ? " · " + bindings.join(" · ") : ""}`;
}

function recordedFields(event: ScheduleEvent, route?: RecordedReadoutRoute): Array<[string, unknown]> {
  const raw = event.raw;
  const ctl = record(raw.controller);
  const broadcast = broadcastQudits(event);
  return [
    ["Instruction", event.kind === "move" ? event.label : event.kind],
    ["Channel", event.lane],
    ...(route ? [
      ["Logical readout line", String(route.logicalLine)],
      ["Readout controller", route.controller === undefined ? "Unreported" : String(route.controller)],
      ["Readout driver", route.driver ?? "Unreported"],
      ["Physical line place", route.physicalPlace === undefined ? "Unreported" : String(route.physicalPlace)],
    ] as Array<[string, unknown]> : []),
    ["Start", event.start === undefined ? undefined : `${formatValue(event.start)} ${event.unit}`],
    ["Duration", event.duration === undefined ? undefined : `${formatValue(event.duration)} ${event.unit}`],
    broadcast ? ["Broadcast qudits", broadcast] : ["Qudit", route?.qudit ?? raw.qudit ?? event.qudits?.[0]],
    ["Operation ID", raw.operation_id],
    ["Waveform", ctl.shape],
    ["Frequency (Hz)", ctl.frequency_hz ?? raw.frequency_hz],
    ["Phase (rad)", ctl.phase_rad ?? raw.phase_rad],
    ["Segment", raw.segment],
    ["Iteration", raw.iteration],
  ];
}

function InstructionList({ events, active, choose }: {
  events: ScheduleEvent[];
  active?: number;
  choose: (index: number) => void;
}) {
  const [manualPage, setManualPage] = useState<{ page: number; at: number | undefined }>();
  const count = Math.max(1, Math.ceil(events.length / PAGE_SIZE));
  const position = events.findIndex(event => event.index === active);
  const page = manualPage && active === manualPage.at ? Math.min(count - 1, manualPage.page) : Math.floor(Math.max(0, position) / PAGE_SIZE);
  const visible = events.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  if (!events.length) return <p className="text-xs text-[var(--muted)]">No instructions recorded for this channel and point.</p>;
  return <div className="space-y-2">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <span className="text-xs font-semibold">Instruction memory</span>
      <span className="font-mono text-[10px] text-[var(--muted)]">{events.length} instrs</span>
    </div>
    <div className="max-h-96 max-w-full overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
      <table className="w-full text-left font-mono text-[10px]">
        <thead className="sticky top-0 bg-[var(--panel)] text-[var(--muted)]">
          <tr>{["Index", "Instruction", "Channel", "Start", "Duration"].map(column => <th key={column} scope="col" className="px-2 py-1.5">{column}</th>)}</tr>
        </thead>
        <tbody>{visible.map(event => {
          const broadcast = broadcastQudits(event);
          return <tr key={event.index} data-addr={event.index}
            className={event.index === active ? "bg-[var(--panel)]" : "hover:bg-[var(--panel)]/50"}>
            <td className="px-2 py-1 text-right">
              <button type="button" aria-pressed={active === event.index}
                aria-label={`Inspect instruction ${event.index} ${event.label}${broadcast ? ` broadcast to ${broadcast}` : ""}`}
                onClick={() => choose(event.index)} className="rounded px-1 text-[var(--accent)] hover:underline">{event.index}</button>
            </td>
            <td className="min-w-20 break-words px-2 py-1" style={{ color: operationTone(event.kind) }}>{event.label}{event.conditions.length ? " ⤶" : ""}</td>
            <td className="min-w-16 break-words px-2 py-1">{event.lane}
              {broadcast && <span className="block text-[var(--muted)]">Broadcast · {broadcast}</span>}
            </td>
            <td className="whitespace-nowrap px-2 py-1">{event.start === undefined ? "—" : `${formatValue(event.start)} ${event.unit}`}</td>
            <td className="whitespace-nowrap px-2 py-1">{event.duration === undefined ? "—" : `${formatValue(event.duration)} ${event.unit}`}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>
    {count > 1 && <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-[var(--muted)]">
      <button type="button" className={controlStyle} disabled={page === 0} onClick={() => setManualPage({ page: page - 1, at: active })}>Previous page</button>
      {page + 1} / {count}
      <button type="button" className={controlStyle} disabled={page === count - 1} onClick={() => setManualPage({ page: page + 1, at: active })}>Next page</button>
    </div>}
  </div>;
}

export interface RecordedSelection {
  run: RecordedRun | null;
  runs: RecordedRun[];
  loading: boolean;
  selectRun: (id: string) => void;
  refresh: () => void;
  actions?: ReactNode;
}

export default function RecordedController({ run, runs, loading, selectRun, refresh, actions }: RecordedSelection) {
  const [search, setSearch] = useSearchParams();
  const runId = run?.id;
  const requestedPoint = search.get("point");
  const focusMeasurements = search.get("view") === "measurements";
  const pointNumber = requestedPoint !== null && /^\d+$/.test(requestedPoint) ? Number(requestedPoint) : NaN;
  const queryPoint = Number.isSafeInteger(pointNumber) ? pointNumber : undefined;
  const [pointSnapshot, setPointSnapshot] = useState<{ point?: RecordedPoint; error?: string; key: string }>();
  const [pointRevision, refreshPoint] = useState(0);
  const [channel, setChannel] = useState<string>();
  const [active, setActive] = useState<number>();
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [pickedArtifact, setPickedArtifact] = useState<string>();
  const measurementSection = useRef<HTMLElement>(null);
  const recordedPicker = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const picker = recordedPicker.current;
    const section = picker?.parentElement;
    if (!picker || !section) return;
    const measure = () => section.style.setProperty("--pulse-recorded-picker-height", `${picker.offsetHeight}px`);
    const observer = new ResizeObserver(measure);
    measure();
    observer.observe(picker);
    return () => observer.disconnect();
  }, []);

  const points = run?.results ?? [];
  const index = requestedPoint === null ? points[0]?.index : queryPoint;
  const recorded = index !== undefined && points.some(point => point.index === index);
  const pointKey = runId && recorded ? JSON.stringify([runId, index, run?.status, pointRevision]) : undefined;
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
  const choosePoint = (value: string) => {
    const next = new URLSearchParams(search);
    if (runId) next.set("run", runId);
    if (value) next.set("point", value);
    else next.delete("point");
    setSearch(next, { replace: true });
  };

  // A named point can have its own schedule and artifacts. Use run-level data only
  // when no point selection was requested and the run has no point snapshots.
  const runOnly = !points.length && requestedPoint === null;
  const schedule = point?.schedule ?? (runOnly ? run?.schedule : undefined);
  const names = useMemo(() => getArtifacts(point?.artifacts ?? (runOnly ? run?.artifacts : undefined)), [point?.artifacts, run?.artifacts, runOnly]);
  const events = useMemo(() => scheduleEvents(schedule), [schedule]);
  const moves = useMemo(() => events.filter(event => event.kind === "move"), [events]);
  const shown = useMemo(() => channel === undefined ? events : events.filter(event => event.lane === channel), [channel, events]);
  const timeline = useMemo(() => buildTimeline(shown, schedule), [schedule, shown]);
  const channels = useMemo(() => {
    const result = new Map<string, ScheduleEvent[]>();
    events.forEach(event => {
      if (result.has(event.lane)) result.get(event.lane)!.push(event);
      else result.set(event.lane, [event]);
    });
    return result;
  }, [events]);

  useEffect(() => {
    setPlaying(false);
    setActive(undefined);
    setChannel(undefined);
    setPickedArtifact(undefined);
  }, [index, runId]);

  const selected = events.find(event => event.index === active);
  const position = shown.findIndex(event => event.index === active);
  const terminal = position + 1 >= shown.length;
  useEffect(() => {
    if (!playing) return;
    if (terminal) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setActive(shown[position + 1]?.index), 550 / speed);
    return () => window.clearTimeout(timer);
  }, [playing, position, shown, speed, terminal]);

  const selectInstruction = (value: number) => {
    setActive(value);
    setPlaying(false);
  };
  const defaultArtifact = names.includes("controller") ? "controller" : names[0];
  const selectedArtifact = pickedArtifact && names.includes(pickedArtifact) ? pickedArtifact : defaultArtifact;
  const measurementName = names.includes(MEASUREMENT_ARTIFACT) ? MEASUREMENT_ARTIFACT : undefined;
  const acquisitionName = names.includes(ACQUISITION_ARTIFACT) ? ACQUISITION_ARTIFACT : undefined;
  const shotsName = names.includes(SHOT_ARTIFACT) ? SHOT_ARTIFACT : undefined;
  const iqName = names.includes(IQ_ARTIFACT) ? IQ_ARTIFACT : undefined;
  const densityName = names.includes(DENSITY_ARTIFACT) ? DENSITY_ARTIFACT : undefined;
  const shotKey = shotsName && run ? JSON.stringify([run.id, point?.index]) : undefined;
  const [requestedShots, setRequestedShots] = useState<string>();
  const shotsOpen = shotKey !== undefined && shotKey === requestedShots;
  const controller = useArtifact(run?.id, names.includes("controller") ? "controller" : undefined, point?.index);
  const measurements = useArtifact(run?.id, measurementName, point?.index);
  const acquisition = useArtifact(run?.id, acquisitionName, point?.index);
  const shots = useArtifact(run?.id, shotsOpen || selectedArtifact === shotsName ? shotsName : undefined, point?.index);
  const iq = useArtifact(run?.id, iqName, point?.index);
  const density = useArtifact(run?.id, densityName, point?.index);
  const sharedArtifact = selectedArtifact === "controller" || selectedArtifact === measurementName ||
    selectedArtifact === acquisitionName || selectedArtifact === shotsName || selectedArtifact === iqName || selectedArtifact === densityName;
  const inspected = useArtifact(run?.id, sharedArtifact ? undefined : selectedArtifact, point?.index);
  const artifact = selectedArtifact === "controller" ? controller : selectedArtifact === measurementName ? measurements :
    selectedArtifact === acquisitionName ? acquisition : selectedArtifact === shotsName ? shots :
    selectedArtifact === iqName ? iq : selectedArtifact === densityName ? density : inspected;
  const controllerProgram = useMemo(() => {
    if (controller.value?.encoding !== "utf-8") return;
    try { return JSON.parse(controller.value.text) as unknown; } catch { return undefined; }
  }, [controller.value]);
  const partition = recordedControllerPartition(controllerProgram);
  const requestedPartition = requestedControllerPartition(run?.recipe?.routine?.options);
  const routine = run?.recipe?.routine;
  const language = routine?.kind === "visual" ? routine.options?.language : routine?.kind;
  const sdkSimulation = run?.execution?.mode === "simulator" && (language === "python" || language === "rust");
  const driveOutputs = useMemo(() => recordedSharedOutputs(controllerProgram, "drive"), [controllerProgram]);
  const readoutOutputs = useMemo(() => recordedSharedOutputs(controllerProgram, "readout"), [controllerProgram]);
  const readoutRoutes = useMemo(() => controllerReadoutRoutes(controllerProgram, schedule), [controllerProgram, schedule]);
  const selectedRoute = selected?.kind === "readout"
    ? readoutRoutes.find(route => route.logicalLine === selected.raw.line) : undefined;

  const snapshotsLoading = loading || Boolean(pointKey && !pointState);
  const pointMissing = run && requestedPoint !== null && !recorded;
  const measurementLocation = focusMeasurements && run && !snapshotsLoading && !pointMissing ? `${run.id}:${index}` : undefined;
  useEffect(() => {
    if (measurementLocation) measurementSection.current?.scrollIntoView({ block: "start" });
  }, [measurementLocation]);
  const source = run ? sourceQuery(run, point, selected) : undefined;
  const graph = run ? graphQuery(run, point, selected) : null;
  const qecPoint = run?.action === "run" && run.status === "succeeded" && point &&
    (shotsName || names.some(isDecoderArtifact) || getArtifacts(run.artifacts).some(isDecoderArtifact) ||
      decoderEvidencePoint(run) === point.index || decoderMetrics(point.metrics).length ||
      decoderBranchCalls(point.branches).length) ? point.index : undefined;
  const workingRecipe = search.get("recipe");
  const statusError = pointState?.error ?? (run?.error === undefined ? undefined : message(run.error));
  const engine = record(schedule).engine;

  return (
    <section id="recorded-run" className="min-w-0 scroll-mt-24 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Recorded runs</h2>
        {actions}
      </div>
      <div ref={recordedPicker} className="sticky top-[var(--pulse-tabs-height,3rem)] z-10 space-y-2 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-3">
        <div className="flex min-w-0 flex-wrap items-end gap-2">
          <label className="min-w-0 grow basis-52 text-[10px] text-[var(--muted)]">Recorded run
            <select className={fieldStyle + " block w-full"} value={runId ?? ""} disabled={loading} onChange={event => selectRun(event.currentTarget.value)}>
              <option value="" disabled>{loading ? "Loading runs…" : "Select a run"}</option>
              {runId && !runs.some(item => item.id === runId) && <option value={runId}>{runId.slice(0, 12)}</option>}
              {runs.map(item => <option key={item.id} value={item.id}>
                {item.recipe?.name ?? item.recipe_path ?? "Run"} · {item.action} · {item.id.slice(0, 8)}
              </option>)}
            </select>
          </label>
          {(points.length > 0 || requestedPoint !== null) && <label className="min-w-0 grow basis-36 text-[10px] text-[var(--muted)]">Recorded point
            <select className={fieldStyle + " block w-full"} value={index ?? ""} onChange={event => choosePoint(event.currentTarget.value)}>
              {pointMissing && <option disabled value={index ?? ""}>{queryPoint === undefined ? "Invalid point" : `#${queryPoint + 1} unavailable`}</option>}
              {points.map(result => <option value={result.index} key={result.index}>{pointLabel(result)}</option>)}
            </select>
          </label>}
          <button type="button" className={controlStyle} onClick={() => { refresh(); refreshPoint(value => value + 1); }} disabled={loading}>Refresh</button>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 rounded border border-[var(--border)] px-2 py-1 font-mono text-[10px] text-[var(--accent)]">
            {run ? statusLabel(run.status) : snapshotsLoading ? "Loading" : "No run selected"}
          </span>
          <button type="button" className={controlStyle} disabled={!shown.length || position < 0}
            aria-label="Reset instruction replay" onClick={() => { setActive(undefined); setPlaying(false); }}>Reset</button>
          <button type="button" className={controlStyle} disabled={position <= 0} aria-label="Previous instruction"
            onClick={() => selectInstruction(shown[position - 1].index)}>◀</button>
          <button type="button" className={controlStyle} disabled={!shown.length}
            onClick={() => {
              if (playing) setPlaying(false);
              else {
                if (terminal || position < 0) setActive(shown[0].index);
                setPlaying(true);
              }
            }}>{playing ? "Pause replay" : "Replay"}</button>
          <button type="button" className={controlStyle} disabled={terminal} aria-label="Next instruction"
            onClick={() => selectInstruction(shown[position + 1].index)}>▶</button>
          <label className="flex items-center gap-1 text-[10px] text-[var(--muted)]">Speed
            <select className={fieldStyle} value={speed} onChange={event => setSpeed(Number(event.currentTarget.value))}>
              {[0.5, 1, 2, 4].map(value => <option key={value} value={value}>{value}×</option>)}
            </select>
          </label>
          <span aria-live="polite" className="ml-auto font-mono text-[10px] text-[var(--muted)]">
            {position < 0 ? "Ready to replay" : `Instruction ${position + 1}/${shown.length}`}
          </span>
        </div>
      </div>

      {statusError && <p role="alert" className="rounded border border-[var(--border)] p-3 text-xs text-rose-400">{statusError}</p>}
      {pointMissing && <p role="status" className="text-xs text-[var(--muted)]">This point has no recorded result. Select another point to inspect its schedule.</p>}
      {!run && !snapshotsLoading && runs.length === 0 && <p className={panelStyle + " text-xs text-[var(--muted)]"}>
        Run the selected experiment or compile its source in <Link className={linkStyle} to="/">Compiler</Link> to record results here.
      </p>}

      <section id="pulse-timeline" className="scroll-mt-36">
        <SectionHeader label="Schedule" title="Recorded pulse timeline" />
        <div className="mt-2"><RecordedPulseTimeline timeline={timeline} selection={selected} onSelect={selectInstruction} /></div>
        {run && moves.length > 0 && <RecordedMotionRoutes key={`${run.id}:${index}`}
          run={run} schedule={schedule} moves={moves} selected={selected} onSelect={instruction => {
            if (channel && moves.find(move => move.index === instruction)?.lane !== channel) setChannel(undefined);
            selectInstruction(instruction);
          }} />}
      </section>

      <section id="program" className="scroll-mt-36">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SectionHeader label="Program" title="Recorded program overview" />
          {run?.action === "run" && run.status === "succeeded" && !run.recorded_iq && points.length > 0 && (
            <Link className={controlStyle} to={{
              pathname: "/calibration",
              search: new URLSearchParams({ run: run.id, ...(run.recipe_path ? { recipe: run.recipe_path } : {}),
                ...(point ? { point: String(point.index) } : {}) }).toString(),
              hash: "heatmap",
            }}>Analyze in Calibration</Link>
          )}
        </div>
        <div className={panelStyle + " mt-2 space-y-3"}>
          {run ? <>
            <Facts values={[
              ["Recorded experiment", run.recipe?.name ?? run.recipe_path],
              ["Run ID", run.recorded_iq?.id ?? run.id],
              ["Target", run.recipe?.target],
              ["Adapter", engine ?? run.recipe?.routine?.kind],
              ["Action", run.action],
              ["Execution", run.execution?.backend ?? run.execution?.mode],
              ["Source revision", run.source_revision?.slice(0, 12)],
              ["Input revision", (run.recorded_iq?.input_revision ?? run.input_revision)?.slice(0, 12)],
              ["Source", run.editor_draft ? "Compiled editor draft" : undefined],
              ["Points", `${run.completed_points ?? points.length} / ${run.point_count ?? points.length}`],
              ["Clock (GHz)", record(schedule).clock_ghz],
              ["Duration (ns)", record(schedule).duration_ns],
              ["Controller export partition", partition?.index],
              ["Export clock", partition?.clockGHz === undefined ? undefined : `${formatValue(partition.clockGHz)} GHz`],
              ["Export sample rate", partition?.sampleRateGHz === null ? "No samples" :
                partition?.sampleRateGHz === undefined ? undefined : `${formatValue(partition.sampleRateGHz)} GSa/s`],
              ["Requested controller partition", partition || snapshotsLoading || controller.loading ? undefined : requestedPartition],
            ]} />
            <RecordedSimulationRun key={run.id} run={run} point={point} disabled={loading} refresh={refresh} />
            <RecordedSourceInputs key={`source-inputs:${run.id}`} run={run} point={point?.index} />
            {point && <div className="space-y-2 border-t border-[var(--border)] pt-3">
              <h3 className="text-xs font-semibold">Point bindings and results</h3>
              <Facts values={Object.entries({ ...(point.display_point ?? point.point), ...point.metrics } as Fields)} />
            </div>}
            {densityName && <RecordedDensityMatrix key={`${run.id}:${point?.index}`} artifact={density.value}
              loading={density.loading} error={density.error} download={artifactHref(run, densityName, point?.index)} />}
            {!schedule && !snapshotsLoading && point && <p className="text-xs text-[var(--muted)]">No schedule export was retained for this point.</p>}
          </> : <p className="text-xs text-[var(--muted)]">{snapshotsLoading ? "Loading recorded program…" : "Select a recorded run."}</p>}
        </div>
      </section>

      <section id="measurements" ref={measurementSection} className="scroll-mt-36">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SectionHeader label="Measurements" title="Readout and feedback" />
          {run && qecPoint !== undefined && <Link className={controlStyle} to={{
            pathname: "/qec",
            search: new URLSearchParams({ run: run.id, point: String(qecPoint),
              ...(workingRecipe && { working_recipe: workingRecipe }) }).toString(),
            hash: "decoder",
          }}>Inspect in QEC</Link>}
        </div>
        <div className={panelStyle + " mt-2 space-y-3"}>
          <RecordedReadoutRouting routes={readoutRoutes} />
          <RecordedSharedOutputs key={`readout:${runId}:${index}`} role="readout" outputs={readoutOutputs} />
          {run && acquisitionName && <RecordedAcquisitionWindows artifact={acquisition.value}
            loading={acquisition.loading} error={acquisition.error} download={artifactHref(run, acquisitionName, point?.index)} />}
          {!run?.recorded_iq && <RecordedMeasurements key={`${runId ?? "empty"}:${index}`} point={point} artifact={measurements.value}
            loading={snapshotsLoading || measurements.loading} error={measurements.error}
            download={run && measurementName ? artifactHref(run, measurementName, point?.index) : undefined}
            shotsDownload={run && shotsName ? artifactHref(run, shotsName, point?.index) : undefined} />}
          {run && iqName && <RecordedIqScatter key={`${run.id}:${point?.index}`} artifact={iq.value}
            loading={iq.loading} error={iq.error} download={artifactHref(run, iqName, point?.index)}
            origin={run.recorded_iq} hardware={run.execution?.mode === "hardware"}
            transfer={!browserRuntime && sdkSimulation && run.input_revision && point && run.status === "succeeded"
              ? { id: run.id, input_revision: run.input_revision, index: point.index } : undefined} />}
          {shotKey && <div className="space-y-2 text-xs">
            <button type="button" className={controlStyle} aria-expanded={shotsOpen} aria-controls="shot-counts"
              onClick={() => setRequestedShots(shotsOpen ? undefined : shotKey)}>{shotsOpen ? "Hide shot counts" : "Show shot counts"}</button>
            <div id="shot-counts" hidden={!shotsOpen}>
              {shotsOpen && <RecordedShotCounts key={shotKey} artifact={shots.value} loading={shots.loading} error={shots.error} />}
            </div>
          </div>}
        </div>
      </section>

      <section id="board" className="scroll-mt-36">
        <SectionHeader label="Channels" title="Recorded control channels" />
        <div className={panelStyle + " mt-2 space-y-3"}>
          {channels.size > 0 ? <div className="flex flex-wrap gap-2">
            <button type="button" className={controlStyle} aria-pressed={channel === undefined}
              onClick={() => { setChannel(undefined); setPlaying(false); }}>All channels</button>
            {[...channels].map(([key, entries]) => <button type="button" key={key}
              className={controlStyle + " break-words"} aria-pressed={channel === key}
              onClick={() => { setChannel(key); setPlaying(false); setActive(undefined); }}>{key} · {entries.length}</button>)}
          </div> : <p className="text-xs text-[var(--muted)]">The recorded export has no channels for this selection.</p>}
          <RecordedSharedOutputs key={`${runId}:${index}`} role="drive" outputs={driveOutputs} />
        </div>
      </section>

      <div className="grid min-w-0 grid-cols-12 gap-4 md:gap-5 xl:gap-6">
        <section id="registers" className="col-span-12 min-w-0 scroll-mt-36 lg:col-span-5">
          <SectionHeader label="Inspection" title="Selected instruction details" />
          <div className={panelStyle + " mt-2 space-y-3"}>
            {selected ? <>
              <Facts values={recordedFields(selected, selectedRoute)} />
              {selected.conditions.length > 0 && <details>
                <summary className="cursor-pointer text-xs text-[var(--muted)]">Branch conditions</summary>
                <pre className="max-h-48 overflow-auto text-[10px]">{JSON.stringify(selected.conditions, null, 2)}</pre>
              </details>}
              <details>
                <summary className="cursor-pointer text-xs text-[var(--muted)]">Recorded instruction data</summary>
                <pre className="max-h-48 overflow-auto text-[10px]">{JSON.stringify(selected.raw, null, 2)}</pre>
              </details>
            </> : <p className="text-xs text-[var(--muted)]">Select an instruction to inspect it.</p>}
            {source && <Link className={linkStyle + " inline-block break-all text-xs"} to={source.href}>
              Open recorded source{source.line ? ` · line ${source.line}` : ""}
            </Link>}
            {graph && <div><Link className={linkStyle + " inline-block text-xs"} to={graph}>Open recorded graph</Link></div>}
          </div>
        </section>
        <section id="instructions" className="col-span-12 min-w-0 scroll-mt-36 lg:col-span-7">
          <SectionHeader label="Instructions" title="Recorded instruction listing" />
          <div className={panelStyle + " mt-2"}><InstructionList events={shown} active={active} choose={selectInstruction} /></div>
        </section>
      </div>

      <section id="envelopes" className="scroll-mt-36">
        <SectionHeader label="Waveforms" title="Waveform envelopes from controller export" />
        <div className={panelStyle + " mt-2"}>
          <RecordedWaveforms key={`${runId}:${index}`} program={controllerProgram} event={selected}
            status={controller.error ?? (controller.loading ? "Loading controller export…" :
              controller.value?.encoding === "download" ? "The export is too large for inline waveform inspection. Download it in Artifacts." : undefined)} />
        </div>
      </section>

      <section id="core" className="scroll-mt-36">
        <SectionHeader label="Artifacts" title="Recorded compiler outputs" />
        <div className={panelStyle + " mt-2 space-y-2"}>
          {run && selectedArtifact ? <>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex min-w-0 flex-wrap items-center gap-2 text-xs text-[var(--muted)]">Artifact
                <select className={fieldStyle} value={selectedArtifact} onChange={event => setPickedArtifact(event.currentTarget.value)}>
                  {names.map(name => <option key={name} value={name}>{artifactLabel(name)}</option>)}
                </select>
              </label>
              <a className={linkStyle + " text-xs"} href={artifactHref(run, selectedArtifact, point?.index)}
                download={browserRuntime ? undefined : true}>Download recorded artifact</a>
              {selectedArtifact === "controller" && record(controllerProgram).format === "cudaq-pulse.controller/2" &&
                <span className="text-[10px] text-[var(--muted)]">Controller v2</span>}
              {artifact.value && <span className="text-[10px] text-[var(--muted)]">{artifact.value.size.toLocaleString()} bytes</span>}
            </div>
            {artifact.loading && <p role="status" className="text-xs text-[var(--muted)]">Loading artifact…</p>}
            {artifact.error && <p role="alert" className="text-xs text-rose-400">{artifact.error}</p>}
            {artifact.value?.encoding === "utf-8" ? <pre tabIndex={0} className="max-h-72 max-w-full overflow-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[10px]" aria-label={artifactLabel(selectedArtifact)}>
              {artifact.value.text.length > 80000 ? artifact.value.text.slice(0, 80000) + "\n… Download the full artifact." : artifact.value.text}
            </pre> : artifact.value && <p className="text-xs text-[var(--muted)]">Download this file to inspect the full artifact.</p>}
          </> : <p className="text-xs text-[var(--muted)]">No artifacts retained for this selection.</p>}
          {Boolean(run?.diagnostics?.length) && <details>
            <summary className="cursor-pointer text-xs text-[var(--muted)]">Run diagnostics</summary>
            <pre className="max-h-48 overflow-auto text-[10px]">{JSON.stringify(run?.diagnostics, null, 2)}</pre>
          </details>}
        </div>
      </section>
    </section>
  );
}
