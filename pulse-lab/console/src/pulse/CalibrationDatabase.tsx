// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Panel from "../components/common/Panel";
import MeasuredDriveFields from "../components/compiler/MeasuredDriveFields";
import { preferredSweepRecipe, requestedSweepRecipe, type RecipeFile, type RecipeSummary, type SweepRun } from "../components/sweeps/sweepData";
import CarrierGraph from "../components/topology/CarrierGraph";
import { parseVisualChannels, type HardwareId } from "../components/topology/workspaceHardware";
import {
  calibrationForCarrier, calibrationSourcePath, collectDefinitionCalls, parseCalibrationProfile, qubitNumericFields,
  type CalibrationProfile, type DefinitionCall, type GateCalibration, type MlirDefinition,
} from "./calibrationData";
import QubitValueChart from "./calibration/QubitValueChart";
import ShaBadge from "./calibration/ShaBadge";
import { formatQuantity } from "./calibration/format";
import { readExperimentFile, readExperimentVisual, type ExperimentFile } from "./experimentInputs";
import { rpc } from "./rpc";
import { browserRuntime } from "./runtimeMode";
import type { Workspace } from "./Workspace";

type FileRow = { path: string };
type Catalog = { root: string; recipes: RecipeSummary[]; files: FileRow[]; errors: string[] };
type RecipeContext = { key: string; recipe?: RecipeFile; runId?: string; calls: DefinitionCall[]; drives?: number[]; error?: string };
type Document = { key: string; file?: ExperimentFile; data?: CalibrationProfile; error?: string };

const quiet = "text-xs text-[var(--muted)]";
const field = "min-h-8 min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 text-xs text-[var(--text)]";
const button = "min-h-8 rounded-md border border-[var(--border)] px-2 text-xs hover:border-[var(--accent)]";
const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);
const carrierLabel = (carrier: number) => `q${carrier}`;
const carrierList = (carriers: number[]) => carriers.map(carrierLabel).join(", ");
const noCalls: DefinitionCall[] = [];

function carrierParam(value: string | null) {
  if (value === null || !/^\d+$/.test(value)) return undefined;
  const result = Number(value);
  return Number.isSafeInteger(result) ? result : undefined;
}

type Entry = { id: string; label: string; context: string; data: GateCalibration | MlirDefinition; calls?: DefinitionCall[] };

function EntryList({ label, rows, active, select }: {
  label: string; rows: Entry[]; active?: string; select: (id: string) => void;
}) {
  if (!rows.length) return null;
  return <div className="min-w-0 space-y-1">
    <h3 className="text-xs font-semibold">{label} <span className={quiet}>({rows.length})</span></h3>
    <ul className="max-h-52 space-y-1 overflow-y-auto">
      {rows.map(row => <li key={row.id}>
        <button type="button" aria-pressed={active === row.id} onClick={() => select(row.id)}
          className={`flex w-full flex-wrap items-baseline justify-between gap-x-2 rounded border px-2 py-1.5 text-left ${active === row.id
            ? "border-[var(--accent)] bg-[var(--active)]" : "border-[var(--border)] hover:border-[var(--accent)]"}`}>
          <span className="min-w-0 break-all font-mono text-xs font-semibold">{row.label}</span>
          <span className={`${quiet} break-words`}>{row.context}</span>
        </button>
      </li>)}
    </ul>
  </div>;
}

function Details({ entry }: { entry: Entry }) {
  const [copy, setCopy] = useState("");
  const data = entry.data;
  const isMlir = "mlir" in data;
  const source = isMlir ? data.mlir : JSON.stringify(data.value, null, 2);
  async function copySource() {
    try {
      await navigator.clipboard.writeText(source);
      setCopy("Copied.");
    } catch {
      setCopy("Copy unavailable. Select the text in the source view.");
    }
  }
  return <div className="min-w-0 space-y-2">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="min-w-0 break-all font-mono text-xs font-semibold">{entry.label}</h3>
      <button type="button" className={button} onClick={() => void copySource()}>{isMlir ? "Copy MLIR" : "Copy record"}</button>
    </div>
    {copy && <p role="status" className={quiet}>{copy}</p>}
    <p className={`${quiet} break-all`}>Source field <code>{entry.data.source}</code></p>
    {entry.calls?.length ? <ul className="space-y-0.5">
      {entry.calls.map(call => <li key={call.operation} className={`${quiet} break-words`}>
        <code>{call.operation}</code> · {carrierList(call.carriers)}
      </li>)}
    </ul> : null}
    <pre tabIndex={0} aria-label={isMlir ? "Stored Pulse MLIR" : "Published calibration record"}
      className="max-h-80 overflow-auto rounded-md border border-[var(--border)] bg-[var(--bg)] p-3 font-mono text-xs leading-5"><code>{source}</code></pre>
  </div>;
}

export default function CalibrationDatabase({ workspace, recipeRevision, onRecipeSaved }: {
  workspace: Workspace;
  recipeRevision?: number;
  onRecipeSaved?: () => void;
}) {
  const [search, setSearch] = useSearchParams();
  const [catalog, setCatalog] = useState<Catalog>();
  const [context, setContext] = useState<RecipeContext>();
  const [document, setDocument] = useState<Document>();
  const [sourceChoice, setSourceChoice] = useState<{ key: string; path: string }>();
  const [selection, setSelection] = useState<number[]>([]);
  const [entry, setEntry] = useState<string>();
  const [reload, setReload] = useState(0);
  const [curveStatus, setCurveStatus] = useState("");
  const library = catalog?.root === workspace.root ? catalog : undefined;
  const recipes = library?.recipes ?? [];
  const requestedRun = search.get("run");
  const requestedRecipe = requestedSweepRecipe(search, workspace.default_calibration_recipe);
  const workingPath = requestedRecipe ?? (!requestedRun
    ? preferredSweepRecipe(recipes, workspace.default_recipe, workspace.default_calibration_recipe)?.path : undefined);
  const contextKey = JSON.stringify([workspace.root, workingPath, requestedRun]);
  const boundRecipe = context?.key === contextKey ? context : undefined;
  const recipe = boundRecipe?.recipe;
  const recipePath = recipe?.path ?? workingPath;
  const runId = boundRecipe?.runId;
  const manualSource = !requestedRun && sourceChoice?.key === contextKey ? sourceChoice.path : "";
  const attached = recipe ? calibrationSourcePath(recipe.recipe) : undefined;
  const source = manualSource || attached;
  const documentKey = JSON.stringify([contextKey, source, runId]);
  const loaded = document?.key === documentKey ? document : undefined;
  const profile = loaded?.data;
  const calls = source && source === attached ? boundRecipe?.calls ?? noCalls : noCalls;

  const requestedCarrier = carrierParam(search.get("carrier"));
  const requestedPeer = carrierParam(search.get("peer"));
  useEffect(() => {
    setSelection(requestedCarrier === undefined ? [] : [requestedCarrier,
      ...(requestedPeer !== undefined && requestedPeer !== requestedCarrier ? [requestedPeer] : [])]);
    setEntry(undefined);
    setCurveStatus("");
  }, [contextKey, source, requestedCarrier, requestedPeer]);

  useEffect(() => {
    const refresh = () => setReload(version => version + 1);
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  useEffect(() => {
    let current = true;
    void Promise.allSettled([
      rpc<RecipeSummary[]>("list_recipes"),
      rpc<FileRow[]>("list_files", browserRuntime ? { paths_only: true } : undefined),
    ]).then(([recipes, files]) => {
      if (!current) return;
      const listed = files.status === "fulfilled" ? files.value : [];
      setCatalog({ root: workspace.root, recipes: recipes.status === "fulfilled" ? recipes.value : [],
        files: listed.filter(file => /\.json$/i.test(file.path) && !/\.(lab|pulse|electronics)\.json$/i.test(file.path)
          && file.path !== "pulse-lab.json"),
        errors: [recipes, files].flatMap(result => result.status === "rejected" ? [message(result.reason)] : []),
      });
    });
    return () => { current = false; };
  }, [workspace.root, reload, recipeRevision]);

  useEffect(() => {
    if (!workingPath && !requestedRun) return;
    let current = true;
    async function load() {
      const run = requestedRun ? await rpc<SweepRun>("get_run", { id: requestedRun }) : undefined;
      if (run && workingPath !== undefined && run.recipe_path !== workingPath) {
        throw new Error("The recorded run belongs to a different experiment. Choose an experiment to continue.");
      }
      if (run && (!run.recipe || run.execution?.mode === "recorded")) {
        throw new Error("This recording has no captured calibration profile.");
      }
      const recipe = run
        ? { path: run.recipe_path, revision: run.recipe_revision, recipe: run.recipe }
        : await rpc<RecipeFile>("read_recipe", { path: workingPath });
      if (!current) return;
      const routine = recipe.recipe.routine;
      const runId = run?.id;
      const resolved = { key: contextKey, recipe, runId };
      setContext(previous => {
        const sameGraph = previous?.key === contextKey && previous.recipe &&
          previous.recipe.recipe.routine.source === routine?.source &&
          calibrationSourcePath(previous.recipe.recipe) === calibrationSourcePath(recipe.recipe);
        return { ...resolved,
          calls: sameGraph ? previous.calls : noCalls, drives: sameGraph ? previous.drives : undefined };
      });
      if (routine?.kind !== "visual" || !calibrationSourcePath(recipe.recipe)) return;
      try {
        const graph = await readExperimentVisual(routine.source, runId);
        if (current) setContext({ ...resolved, calls: collectDefinitionCalls(graph.program),
          drives: parseVisualChannels(graph.program).filter(channel => channel.kind === "drive" && !channel.targetLine)
            .flatMap(channel => channel.carriers ?? []).filter((carrier): carrier is number => typeof carrier === "number") });
      } catch (reason) {
        if (current) setContext({ ...resolved, calls: noCalls, error: `Could not read recipe bindings. ${message(reason)}` });
      }
    }
    void load().catch(reason => {
      if (current) setContext({ key: contextKey, calls: noCalls, error: message(reason) });
    });
    return () => { current = false; };
  }, [workingPath, requestedRun, contextKey, reload, recipeRevision]);

  useEffect(() => {
    if (!source) return;
    let current = true;
    void readExperimentFile(source, runId).then(file => {
      if (!current) return;
      const data = parseCalibrationProfile(JSON.parse(file.text));
      setDocument(data ? { key: documentKey, file, data }
        : { key: documentKey, file, error: "Expected a CUDA-Q Pulse system or compile target file." });
    }).catch(reason => {
      if (current) setDocument({ key: documentKey, error: message(reason) });
    });
    return () => { current = false; };
  }, [source, runId, documentKey, reload, recipeRevision]);

  const { ids, fromCalls } = useMemo(() => {
    const physical = (profile?.topology.carriers ?? []).flatMap(item => typeof item.id === "number" ? [item.id] : []);
    physical.push(...(profile?.gates ?? []).flatMap(gate => gate.carriers));
    const names = new Set(profile?.definitions.map(definition => definition.name));
    const bound = calls.filter(call => names.has(call.name)).flatMap(call => call.carriers);
    return { ids: [...new Set(physical.length ? physical : bound)].sort((left, right) => left - right),
      fromCalls: !physical.length && Boolean(bound.length) };
  }, [profile, calls]);
  const qubitFields = useMemo(() => {
    if (!loaded?.file || !profile || !ids.length || fromCalls) return [];
    try { return qubitNumericFields(JSON.parse(loaded.file.text), ids); }
    catch { return []; }
  }, [loaded, profile, ids, fromCalls]);
  const [selected, peer] = selection.filter(id => ids.includes(id));
  const visibleSelection = [selected, peer].filter((id): id is number => id !== undefined);
  const carrierCounts = useMemo(() => {
    const counts = new Map<HardwareId, number>();
    const increase = (id: number) => counts.set(id, (counts.get(id) ?? 0) + 1);
    if (profile) {
      for (const gate of profile.gates) gate.carriers.forEach(increase);
      const definitions = new Set(profile.definitions.map(item => item.name));
      const matched = new Map<string, Set<number>>();
      for (const call of calls) {
        if (!definitions.has(call.name)) continue;
        const used = matched.get(call.name) ?? new Set<number>();
        call.carriers.forEach(id => used.add(id));
        matched.set(call.name, used);
      }
      for (const used of matched.values()) used.forEach(increase);
    }
    return counts;
  }, [profile, calls]);
  const graphCarriers = useMemo(() => {
    const byId = new Map(profile?.topology.carriers?.map(carrier => [carrier.id, carrier]));
    return ids.map(id => byId.get(id) ?? { id, label: undefined });
  }, [ids, profile]);
  const physicalLabels = useMemo(() => new Map(graphCarriers.map(carrier => [carrier.id, carrier.label])), [graphCarriers]);
  const graphCouplings = useMemo(() => {
    const inventory = new Set<HardwareId>(ids);
    return (profile?.topology.couplings ?? []).filter(coupling => coupling.carriers.every(id => inventory.has(id)));
  }, [ids, profile]);
  const view = profile ? calibrationForCarrier(profile, selected, calls, peer) : undefined;
  const gates = (view?.gates ?? []).map(data => ({ id: data.id, label: data.gate, context: [
    carrierList(data.carriers), data.line, data.transition?.join("→"),
  ].filter(Boolean).join(" · "), data }));
  const definitions = (view?.defined ?? []).map(({ definition: data, calls }) => ({
    id: data.id, label: data.name, context: `${calls.length} ${calls.length === 1 ? "call" : "calls"}`, data, calls,
  }));
  const templates = (view?.templates ?? []).map(data => ({ id: data.id, label: data.name, context: "Unbound template", data }));
  const entries = [...definitions, ...gates, ...templates];
  const chosen = entries.find(item => item.id === entry) ?? definitions[0] ?? gates[0] ?? (selected === undefined ? templates[0] : undefined);
  const physicalName = selected === undefined ? undefined : physicalLabels.get(selected);
  const profileValues = !chosen && selected !== undefined && peer === undefined ? qubitFields.flatMap(field => {
    const value = field.values.get(selected);
    return value === undefined ? [] : [{ ...field, value }];
  }) : [];
  function namedCarrier(id: number) {
    const name = physicalLabels.get(id);
    return name && name !== carrierLabel(id) ? `${name} (${carrierLabel(id)})` : carrierLabel(id);
  }
  const measureDrive = !runId && recipe && recipePath && selected !== undefined && peer === undefined && source === attached &&
    recipe.recipe.routine?.kind === "visual" && recipe.recipe.routine.options?.language === "mlir" &&
    boundRecipe?.drives?.includes(selected);

  async function saveMeasuredDrive(value: Record<string, unknown> | undefined) {
    if (runId || !boundRecipe?.recipe || !recipePath || selected === undefined) return;
    const { recipe, revision } = boundRecipe.recipe;
    const options = { ...recipe.routine.options };
    if (value === undefined) delete options.area_drives;
    else options.area_drives = value;
    const saved = await rpc<RecipeFile>("write_recipe", { path: recipePath, revision,
      recipe: { ...recipe, routine: { ...recipe.routine, options } } });
    setContext(current => current === boundRecipe ? { ...current, recipe: saved } : current);
    setCurveStatus(`Saved q${selected} drive calibration to ${recipe.name}.`);
    onRecipeSaved?.();
  }

  function selectRecipe(path: string) {
    setSelection([]);
    setEntry(undefined);
    setSourceChoice(undefined);
    const next = new URLSearchParams(search);
    next.set("recipe", path);
    next.delete("carrier");
    next.delete("peer");
    next.delete("run");
    next.delete("point");
    next.delete("revision");
    setSearch(next, { replace: true });
  }

  return <section id="calibration-database" className="scroll-mt-24">
    <Panel title="MLIR calibration database" actions={
      <button type="button" className={button} onClick={() => setReload(version => version + 1)}>Reload sources</button>
    }>
      <div className="min-w-0 space-y-4">
        <div className="max-w-xl">
          {!requestedRun && !!library?.files.length && <label className={`min-w-0 space-y-1 ${quiet}`}>
            <span className="block">Calibration source</span>
            <select className={`${field} w-full`} value={manualSource} onChange={event => {
              setSourceChoice({ key: contextKey, path: event.target.value }); setSelection([]); setEntry(undefined);
            }}>
              <option value="">{attached ? `Experiment profile · ${attached}` : "Choose a saved system or target file"}</option>
              {library.files.map(file => <option key={file.path} value={file.path}>{file.path}</option>)}
            </select>
          </label>}
        </div>
        {!library && <p role="status" className={quiet}>Loading workspace sources…</p>}
        {library?.errors.map(error => <p key={error} role="alert" className="text-xs text-rose-400">{error}</p>)}
        {boundRecipe?.error && <p role="alert" className="text-xs text-rose-400">{boundRecipe.error}</p>}
        {library && (requestedRun || recipePath) && !boundRecipe && <p role="status" className={quiet}>Reading experiment…</p>}
        {runId && <div className="flex flex-wrap items-center gap-2">
          <p className={quiet}>Recorded profile · {recipe?.recipe.name} · Run {runId.slice(0, 8)}</p>
          {recipePath && recipes.some(row => row.path === recipePath) &&
            <button type="button" className={button} onClick={() => selectRecipe(recipePath)}>Open working profile</button>}
        </div>}
        {runId && !source && <p className={quiet}>This run has no captured calibration profile.</p>}
        {library && !requestedRun && !source && (!recipePath || boundRecipe) && <div className="flex flex-wrap items-center gap-3">
          <p className={quiet}>Choose a saved system or target file to open its qudit calibrations.</p>
          {recipePath && <Link className={button} to={{ pathname: "/", search: new URLSearchParams({ recipe: recipePath, edit: "experiment" }).toString() }}>Attach a device profile</Link>}
        </div>}
        {source && !loaded && <p role="status" className={quiet}>Reading calibration database…</p>}
        {loaded?.error && <p role="alert" className="text-xs text-rose-400">{loaded.error}</p>}
        {loaded?.file && profile && <>
          <dl className={`grid min-w-0 gap-2 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] ${quiet}`}>
            <div><dt>Source</dt><dd className="break-all font-mono text-[var(--text)]">{loaded.file.path}</dd></div>
            <div><dt>File revision</dt><dd><ShaBadge value={loaded.file.revision} /></dd></div>
          </dl>
          {profile.warnings.map(warning => <p key={warning} role="alert" className="text-xs text-amber-400">{warning}</p>)}
          <div className="grid min-w-0 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
            <div className="min-w-0 space-y-3">
              {ids.length > 0 ? <CarrierGraph key={loaded.file.revision} carriers={graphCarriers}
                couplings={graphCouplings} sites={profile.topology.sites}
                selected={visibleSelection} countByCarrier={carrierCounts} regionLabel="Calibration qudit graph"
                title={fromCalls ? "Qudits in recipe calls" : "Physical qudits"}
                onSelect={value => {
                  setSelection(value.filter((id): id is number => typeof id === "number"));
                  setEntry(undefined);
                  setCurveStatus("");
                }} />
                : <p className={quiet}>No physical qudits are declared in this source.</p>}
              {qubitFields.length > 0 && <QubitValueChart key={`values:${loaded.file.revision}`} fields={qubitFields} ids={ids}
                labels={physicalLabels} selected={peer === undefined ? selected : undefined}
                onSelect={id => { setSelection([id]); setEntry(undefined); setCurveStatus(""); }} />}
            </div>
            <div className="min-w-0 space-y-3">
              <p className="text-xs font-semibold" aria-live="polite">{peer !== undefined && selected !== undefined ? `Coupling ${namedCarrier(selected)}–${namedCarrier(peer)}`
                : selected === undefined ? "All qudits" : `${physicalName && physicalName !== carrierLabel(selected) ? `${physicalName} · ` : ""}Qudit ${selected}`}</p>
              {measureDrive && <MeasuredDriveFields key={`${recipePath}:${selected}`} physicalCarrier={selected}
                value={recipe.recipe.routine.options?.area_drives} onChange={saveMeasuredDrive} />}
              {measureDrive && curveStatus && <p role="status" className={quiet}>{curveStatus}</p>}
              <EntryList label="Published gates" rows={gates} active={chosen?.id} select={setEntry} />
              <EntryList label="MLIR called by this experiment" rows={definitions} active={chosen?.id} select={setEntry} />
              {chosen && <Details key={`${loaded.file.revision}:${chosen.id}`} entry={chosen} />}
              {profileValues.length > 0 && <div className="space-y-2">
                <h3 className="text-xs font-semibold">Configured profile values</h3>
                <dl className="grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
                  {profileValues.map(({ field, label, unit, value }) => <div key={field} className="min-w-0">
                    <dt className={`${quiet} break-words`}>{label}</dt>
                    <dd className="break-words font-mono" title={`${value}${unit ? ` ${unit}` : ""}`}>{formatQuantity(value, unit)}</dd>
                  </div>)}
                </dl>
              </div>}
              {!chosen && <p className={quiet}>{selected === undefined ? "No gate calibrations or MLIR definitions are stored in this file." : "This selection has no stored gate calibration or called MLIR definition."}</p>}
              {templates.length > 0 && <details className="space-y-2 rounded border border-[var(--border)] p-2">
                <summary className="cursor-pointer text-xs font-medium">Unbound definitions ({templates.length})</summary>
                <EntryList label="MLIR templates" rows={templates} active={chosen?.id} select={setEntry} />
              </details>}
            </div>
          </div>
        </>}
      </div>
    </Panel>
  </section>;
}
