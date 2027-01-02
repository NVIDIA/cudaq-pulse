import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import Panel from "../common/Panel";
import SectionHeader from "../common/SectionHeader";
import { PulseRpcError, rpc } from "../../pulse/rpc";
import { waitForRunUpdate } from "../../pulse/runUpdates";
import { browserRuntime } from "../../pulse/runtimeMode";
import ToolchainReadiness, { type ToolchainAccess } from "../../pulse/ToolchainReadiness";
import { useExperimentStore } from "../../stores/experimentStore";
import SweepBuilder from "./SweepBuilder";
import SweepResults from "./SweepResults";
import SaveSweepPoint from "./SaveSweepPoint";
import ExperimentPicker from "./ExperimentPicker";
import "./sweeps.css";
import RunHistory from "../history/RunHistory";
import { activeRun, preferredSweepRecipe, requestedSweepRecipe, type Execution, type Recipe, type RecipeFile, type RecipeSummary, type SweepRun } from "./sweepData";
import { deleteSweepDraft, readSweepDraft, saveSweepDraft, subscribeSweepDrafts, sweepEditBase, type AxisDraft, type SweepEditBase } from "./sweepDrafts";

interface SweepsTabProps {
  mode?: "experiment" | "sweeps";
  calibration?: boolean;
  defaultCalibrationRecipe?: string;
  compilerBound?: boolean;
  embedded?: boolean;
  onCalibrationChange?: () => void;
  renderInspection?: (selection: ExperimentSelection) => ReactNode;
  resultActions?: ReactNode;
  beforeBuilder?: ReactNode;
  toolchain?: ToolchainAccess;
  recipeRevision?: number;
}
export interface ExperimentSelection {
  recipe: RecipeFile | null;
  run: SweepRun | null;
  errorInControls: boolean;
  runs: SweepRun[];
  loading: boolean;
  selectRun: (id: string) => void;
  refresh: () => void;
}
interface HardwarePreflight { approval: string; execution: Execution; request_preview?: Record<string, unknown> }
const part = "min-w-0 scroll-mt-24";
const messageOf = (error: unknown) => error instanceof Error ? error.message : String(error);

const SweepsTab = ({ mode = "sweeps", calibration = false, embedded = false, onCalibrationChange, renderInspection,
  resultActions, beforeBuilder, toolchain, recipeRevision, compilerBound, defaultCalibrationRecipe }: SweepsTabProps) => {
  const [params, setSearch] = useSearchParams();
  const { pathname, hash } = useLocation();
  const navigate = useNavigate();
  const chosenRun = embedded ? params.get("run") : null;
  const requestedPath = requestedSweepRecipe(params, defaultCalibrationRecipe);
  const compilerExperiment = useExperimentStore(state => state.compilerExperiment);
  const compilerPath = !compilerBound || chosenRun !== null || params.has("share") ? undefined : compilerExperiment?.path;
  const compilerCapture = requestedPath === null && compilerPath === "" ? compilerExperiment?.capture : undefined;
  const chosenRecipe = requestedPath ?? (compilerPath || null);
  const needsConfiguration = requestedPath === null && compilerPath === "" && !compilerCapture;
  const pointParameter = params.get("point");
  const chosenPoint = chosenRun && pointParameter && /^\d+$/.test(pointParameter) ? Number(pointParameter) : undefined;
  const mergedRun = Boolean(renderInspection);
  const setWorkspaceRecipe = useExperimentStore(state => state.setWorkspaceRecipe);
  const experimentMode = mode === "experiment";
  const [recipes, setRecipes] = useState<RecipeSummary[]>([]);
  const [workspaceRoot, setWorkspaceRoot] = useState("");
  const [record, setRecord] = useState<RecipeFile | null>(null);
  const [runs, setRuns] = useState<SweepRun[]>([]);
  const [run, setRun] = useState<SweepRun | null>(null);
  const [hardware, setHardware] = useState<HardwarePreflight | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [scopeError, setScopeError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const displayedRecord = useRef(record);
  displayedRecord.current = record;
  const matchesRequestedRecipe = chosenRecipe === null || record?.path === chosenRecipe;
  const draft = useSyncExternalStore(subscribeSweepDrafts, () =>
    record && workspaceRoot ? readSweepDraft(workspaceRoot, record.path) : undefined);
  const dirty = !experimentMode && Boolean(draft);
  const conflicted = dirty && draft?.revision !== record?.revision;
  useEffect(() => {
    if (!calibration && record && matchesRequestedRecipe && (chosenRun === null || chosenRecipe !== null)) {
      setWorkspaceRecipe(record.path);
    }
  }, [calibration, chosenRecipe, chosenRun, matchesRequestedRecipe, record, setWorkspaceRecipe]);

  useEffect(() => {
    let current = true;
    setBusy(true);
    async function load() {
      try {
        const capturedRecipe = compilerCapture && await rpc<{ path: string }>("import_browser_experiment", {
          payload: compilerCapture.payload, captured_sources: compilerCapture.captured_sources,
        });
        if (!current) return;
        const [workspace, registered, allRuns] = await Promise.all([
          rpc<{ root: string; default_recipe?: string }>("workspace"),
          rpc<RecipeSummary[]>("list_recipes"),
          rpc<SweepRun[]>("list_runs"),
        ]);
        const history = mergedRun ? allRuns : allRuns.filter(item => item.execution?.mode !== "recorded");
        const selected = chosenRun === null ? undefined : allRuns.find(item => item.id === chosenRun);
        const requestedRecipe = chosenRecipe ?? capturedRecipe?.path ?? selected?.recipe_path;
        const exact = registered.find(recipe => recipe.path === requestedRecipe);
        let selectionError: string | null = null;
        if (needsConfiguration) {
          selectionError = "Set up a run for the open source file in Compiler.";
        } else if (chosenRecipe !== null && !exact) {
          selectionError = `Experiment not found: ${chosenRecipe || "empty recipe link"}. Choose an experiment to continue.`;
        } else if (chosenRun !== null && !selected) {
          selectionError = "This recorded run is unavailable in the open workspace. Choose an experiment to continue.";
        } else if (!mergedRun && selected && chosenRecipe !== null && selected.recipe_path !== chosenRecipe) {
          selectionError = "The recorded run belongs to a different experiment. Choose an experiment to continue.";
        }
        const preferred = preferredSweepRecipe(registered, workspace.default_recipe, defaultCalibrationRecipe);
        const selectedRecipe = requestedRecipe === undefined ? preferred : exact;
        const path = selectionError ? undefined : selectedRecipe?.path;
        const matching = history.filter(item => item.recipe_path === path);
        const latest = matching.find(item => item.action === "run") ?? (mergedRun ? matching[0] : undefined);
        const runId = !selectionError || mergedRun ? selected?.id ?? (chosenRun === null ? latest?.id : undefined) : undefined;
        const [recipeFile, savedRun] = await Promise.all([
          path ? rpc<RecipeFile>("read_recipe", { path }) : null,
          runId ? rpc<SweepRun>("get_run", { id: runId }) : null,
        ]);
        if (!current) return;
        setWorkspaceRoot(workspace.root);
        setRecipes(registered);
        setRuns(history);
        setRecord(recipeFile);
        setRun(savedRun);
        const previousRecipe = displayedRecord.current;
        if (!mergedRun || previousRecipe?.path !== recipeFile?.path || previousRecipe?.revision !== recipeFile?.revision) {
          setHardware(null);
        }
        setError(selectionError);
        setMessage(null);
      } catch (exception) {
        if (current) {
          setRecord(null);
          setRun(null);
          setHardware(null);
          setError(messageOf(exception));
        }
      } finally {
        if (current) setBusy(false);
      }
    }
    void load();
    return () => { current = false; };
  }, [chosenRecipe, chosenRun, compilerCapture, refreshVersion, mergedRun, needsConfiguration, recipeRevision, defaultCalibrationRecipe]);

  useEffect(() => {
    const refresh = () => setRefreshVersion(version => version + 1);
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  const workingRuns = mergedRun && record ? runs.filter(item => item.recipe_path === record.path && !item.reproduced_from) : [];
  const recordedWorkingRun = run && run.recipe_path === record?.path && !run.reproduced_from ? run : null;
  const executionRun = mergedRun
    ? workingRuns.find(activeRun) ?? recordedWorkingRun ?? workingRuns.find(item => item.action === "run") ?? workingRuns[0] ?? null
    : run;
  // The selected recording can belong to a different experiment than the Run controls.
  const errorInControls = Boolean(experimentMode && run?.error && run.id === executionRun?.id);
  const runningId = activeRun(run) ? run?.id : undefined;
  const workingRunId = activeRun(executionRun) ? executionRun?.id : undefined;
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function poll(id: string) {
      if (!browserRuntime) await waitForRunUpdate(id, 300, signal);
      while (!signal.aborted) {
        let delay = 650;
        try {
          const next = await rpc<SweepRun>("get_run", { id });
          if (signal.aborted) return;
          setRun(previous => previous?.id === next.id ? next : previous);
          setRuns(previous => previous.map(item => item.id === next.id ? next : item));
          if (!activeRun(next)) return;
        } catch (exception) {
          if (signal.aborted) return;
          setError(messageOf(exception));
          delay = 1800;
        }
        await waitForRunUpdate(id, delay, signal);
      }
    }
    if (runningId) void poll(runningId);
    if (workingRunId && workingRunId !== runningId) void poll(workingRunId);
    return () => controller.abort();
  }, [runningId, workingRunId]);

  async function work(action: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError(null);
    setScopeError(null);
    setMessage(null);
    try { await action(); }
    catch (exception) {
      setError(messageOf(exception));
      if (exception instanceof PulseRpcError && exception.code === "simulation_scope") setScopeError(messageOf(exception));
    }
    finally { setBusy(false); }
  }

  function chooseRecipe(path: string, savedRun?: SweepRun) {
    if (!savedRun && path === record?.path) return;
    if (embedded) {
      if (mergedRun && chosenRun && run?.id === chosenRun) {
        const next = new URLSearchParams(params);
        next.set("recipe", path);
        setSearch(next);
      } else if (calibration) {
        const next = new URLSearchParams({ recipe: path });
        if (savedRun) next.set("run", savedRun.id);
        navigate({ pathname, search: next.toString(), hash: savedRun ? "heatmap" : "builder" });
      } else {
        setSearch(savedRun ? { recipe: path, run: savedRun.id } : { recipe: path });
      }
      return;
    }
    void work(async () => {
      const latest = savedRun ?? runs.find(run => run.recipe_path === path && run.action === "run");
      const [recipeFile, result] = await Promise.all([
        path === record?.path ? record : rpc<RecipeFile>("read_recipe", { path }),
        latest ? rpc<SweepRun>("get_run", { id: latest.id }) : null,
      ]);
      setRecord(recipeFile);
      setRun(result);
      setHardware(null);
    });
  }

  // Undo entries keep this base even after the builder remounts for a new revision.
  let editBase: SweepEditBase | undefined;
  function rememberAxes(axes: AxisDraft[]) {
    if (!record || !workspaceRoot || !matchesRequestedRecipe || experimentMode) return;
    editBase ??= sweepEditBase(workspaceRoot, record.path, record.revision);
    saveSweepDraft(workspaceRoot, record.path, { revision: editBase.revision, axes });
    if (displayedRecord.current?.path === record.path) {
      setHardware(null);
      setMessage(null);
      setError(null);
    }
  }

  function discardDraft() {
    if (!record || !workspaceRoot || !draft || !matchesRequestedRecipe || experimentMode) return;
    if (!window.confirm("Discard the unsaved axes for this experiment?")) return;
    deleteSweepDraft(workspaceRoot, record.path, draft);
    setError(null);
    setMessage(null);
  }

  async function submit(action: "compile" | "run", approval?: string) {
    if (!record || !matchesRequestedRecipe) return;
    const result = await rpc<SweepRun>("submit", { path: record.path, revision: record.revision, action, approval });
    setRun(result);
    setRuns(previous => [result, ...previous.filter(item => item.id !== result.id)]);
    if (compilerBound) navigate({
      pathname, search: new URLSearchParams({ recipe: record.path, run: result.id }).toString(), hash: "results",
    });
    else if (calibration) navigate({
      pathname, search: new URLSearchParams({ recipe: record.path, run: result.id }).toString(), hash: "builder",
    });
    else if (embedded) setSearch({ recipe: record.path, run: result.id });
  }

  const unsavedSource = Boolean(compilerBound && record && compilerExperiment?.path === record.path && compilerExperiment.dirty);
  function perform(action: "validate" | "save" | "compile" | "run", recipe: Recipe) {
    if (!record || !matchesRequestedRecipe || conflicted || unsavedSource) return;
    void work(async () => {
      if (action === "validate") {
        const result = await rpc<{ point_count: number; scope_check?: "first_point" }>("validate", { recipe });
        const count = result.point_count;
        const planned = `${count.toLocaleString()} planned point${count === 1 ? "" : "s"}`;
        const coverage = result.scope_check === "first_point" ? (count === 1 ? " · CPU scope checked" : " · CPU scope checked at the first point") : "";
        setMessage(planned + coverage);
      } else if (action === "save") {
        if (!draft || experimentMode) return;
        // Other tabs can open this recipe while a save is pending. Remove only the submitted draft.
        try {
          const base = sweepEditBase(workspaceRoot, record.path, draft.revision);
          const saved = await rpc<RecipeFile>("write_recipe", { path: record.path, revision: draft.revision, recipe });
          base.revision = saved.revision;
          const newerDraft = readSweepDraft(workspaceRoot, record.path);
          if (newerDraft && newerDraft !== draft && newerDraft.revision === draft.revision) {
            saveSweepDraft(workspaceRoot, record.path, { ...newerDraft, revision: saved.revision });
          } else {
            deleteSweepDraft(workspaceRoot, record.path, draft);
          }
          if (displayedRecord.current?.path === record.path && displayedRecord.current.revision === record.revision) {
            setRecord(saved);
            setHardware(null);
            setMessage("Recipe saved.");
          }
        } catch (exception) {
          if (exception instanceof PulseRpcError && exception.code === "conflict") {
            setRefreshVersion(version => version + 1);
          }
          throw exception;
        }
      } else if (dirty) {
        setError("Save the recipe before submitting this experiment.");
      } else if (action === "run" && recipe.backend?.startsWith("hardware:")) {
        setHardware(await rpc<HardwarePreflight>("hardware_preflight", { path: record.path, revision: record.revision }));
      } else {
        await submit(action);
      }
    });
  }

  const picker = !compilerBound && <ExperimentPicker recipes={recipes} path={chosenRecipe ?? record?.path} busy={busy || (!matchesRequestedRecipe && Boolean(record))}
    onChoose={chooseRecipe} label={calibration ? "Calibration recipe" : undefined}
    placeholder={calibration ? "Choose a calibration recipe" : undefined} />;
  const builderPicker = calibration
    ? <div id="templates" hidden={!recipes.length} className={part}>{picker}</div>
    : beforeBuilder ? null : picker;
  const selectedRuns = record ? runs.filter(item => item.recipe_path === record.path) : [];
  function selectResultPoint(point: number | null) {
    if (!run) return;
    const next = new URLSearchParams(params);
    if (record && !next.has("recipe")) next.set("recipe", record.path);
    next.set("run", run.id);
    if (point === null) next.delete("point");
    else next.set("point", String(point));
    navigate({ pathname, search: next.toString(), hash }, { replace: true });
  }

  return (
    <div className="sweep-workspace min-w-0 space-y-6">
      {!embedded && <div className="mb-4">
        <h1 className="text-lg font-black tracking-tight">{experimentMode ? "Experiment" : "Sweeps"}</h1>
        {record && <p className="mt-1 break-words text-sm text-[var(--muted)]">{record.recipe.name}</p>}
      </div>}
      {beforeBuilder && <>
        {!calibration && <div id="templates" hidden={!recipes.length} className={`${part} max-w-md`}>{picker}</div>}
        {beforeBuilder}
      </>}

      <div className={renderInspection
        ? "grid min-w-0 items-start gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] xl:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]"
        : "sweep-columns gap-4 md:gap-5 xl:gap-6"}>
        <section id={experimentMode ? "run" : "builder"} className={part}
          data-recipe={matchesRequestedRecipe ? record?.path : undefined}>
          {record ? (
            <SweepBuilder key={record.path + record.revision} record={record} run={executionRun} busy={busy || !matchesRequestedRecipe}
              compilerBound={compilerBound} unsavedSource={unsavedSource}
              draft={draft} executionOnly={experimentMode} calibration={calibration} historyScope={workspaceRoot}
              hardwareReview={hardware?.execution ?? null} hardwarePreview={hardware?.request_preview} onChange={rememberAxes}
              onRebase={() => { if (draft) rememberAxes(draft.axes); }} onDiscard={discardDraft}
              experimentPicker={builderPicker}
              readiness={toolchain && matchesRequestedRecipe && <ToolchainReadiness path={record.path}
                revision={record.revision} action="run" access={toolchain} />} onAction={perform}
              onCancel={() => { if (executionRun) void work(async () => { await rpc("cancel_run", { id: executionRun.id }); }); }}
              onConfirmHardware={() => {
                if (hardware && !dirty && !unsavedSource) void work(async () => {
                  setHardware(null);
                  await submit("run", hardware.approval);
                });
              }}
              onDismissHardware={() => setHardware(null)} message={message} error={error}
              scopeError={Boolean(error && error === scopeError)} />
          ) : <Panel title={calibration ? "Calibration setup" : compilerBound ? "Experiment setup" : recipes.length ? "Choose an experiment" : "Saved experiments"}
            actions={!busy && (compilerBound || !recipes.length) && <Link className="text-xs text-[var(--accent)]" to="/">Open Compiler</Link>}>
            <div className="space-y-2">
              {builderPicker}
              <p role={!busy && error ? "alert" : "status"} className="break-words text-xs text-[var(--muted)]">
                {busy ? "Loading experiments…" : error ?? (run ? "The recorded experiment is no longer in this workspace."
                  : calibration ? "Register a calibration routine in Compiler to run it here." : "Register an experiment in Compiler to run it here.")}
              </p>
            </div>
          </Panel>}
        </section>

        {!renderInspection && <section id={experimentMode ? "schedule" : "heatmap"} className={part}
          aria-label={calibration ? "Calibration results" : undefined}>
          {experimentMode && <SectionHeader label="Readout" title="Inspect the selected execution" />}
          <SweepResults key={`${run?.id ?? "empty"}:${chosenPoint ?? ""}`} run={run} runs={runs}
            experimentMode={experimentMode} calibration={calibration}
            initialPoint={run?.id === chosenRun ? chosenPoint : undefined}
            onCalibrationChange={onCalibrationChange} />
        </section>}

        {renderInspection && <div id={compilerBound ? "results" : undefined} className={part + " space-y-4"}>
          {resultActions && <div className="flex flex-wrap justify-end gap-2">{resultActions}</div>}
          {run && record && run.recipe_path !== record.path && <p className="break-words text-xs text-[var(--muted)]">
            Showing results from <strong>{run.recipe.name}</strong>. The Run controls use <strong>{record.recipe.name}</strong>.
          </p>}
          {compilerBound && run?.action === "run" && run.recipe.axes.length > 0 &&
            <SweepResults key={run.id} run={run} runs={runs} experimentMode
              errorHint={errorInControls ? "See the Run controls for details." : "See Recorded outputs for details."}
              initialPoint={run.id === chosenRun ? chosenPoint : undefined}
              defaultPoint={params.has("point") ? undefined : run.results?.[0]?.index}
              renderPointAction={point => <SaveSweepPoint key={point.index} run={run} point={point} recipes={recipes}
                onSaved={path => setSearch({ recipe: path })} />}
              onPointSelect={selectResultPoint} />}
          {renderInspection({ recipe: record, run, runs, errorInControls, loading: busy,
          selectRun: id => {
            const selected = runs.find(item => item.id === id);
            if (!selected) return;
            const next = new URLSearchParams({ run: id });
            const working = chosenRecipe ?? record?.path;
            if (working) next.set("recipe", working);
            setSearch(next);
          },
          refresh: () => setRefreshVersion(version => version + 1),
          })}
        </div>}
      </div>

      {!renderInspection && !calibration && <section id={experimentMode ? "diagnostics" : "program"} className={part}>
        <SectionHeader label="Program" title="What this experiment executes" />
        {record ? (
          <Panel title={<span className="break-words">{record.recipe.name}</span>} actions={(
            <Link className="rounded border border-[var(--border)] px-2 py-1 text-xs"
              to={"/?" + new URLSearchParams({ recipe: record.path })}>Open in Compiler</Link>
          )}>
            <p className="mb-2 break-words font-mono text-xs text-[var(--muted)]">{record.recipe.routine.source} · {record.recipe.routine.entry}</p>
            {run?.recipe_revision && run.recipe_revision !== record.revision && (
              <p className="mb-2 text-xs text-[var(--muted)]">The selected run used recipe revision {run.recipe_revision.slice(0, 12)}.</p>
            )}
            {run?.error && <p className="mb-2 break-words text-xs text-[var(--danger)]" role="alert">{run.error}</p>}
            <details className="text-xs">
              <summary>Inspect {run ? "recorded" : "saved"} recipe</summary>
              <pre className="mt-2 max-h-64 overflow-auto text-xs">{JSON.stringify(run?.recipe ?? record.recipe, null, 2)}</pre>
            </details>
          </Panel>
        ) : <Panel title="Experiment"><p className="text-xs text-[var(--muted)]">Select an experiment to inspect its program.</p></Panel>}
      </section>}

      {!renderInspection && (!experimentMode || runs.length > 0) && (
        <section id="queue" className={part}>
          <Panel title={experimentMode ? "Run history" : calibration ? "Calibration history" : "Sweep history"}>
            <RunHistory runs={experimentMode ? runs : selectedRuns} selectedId={run?.id} busy={busy}
              onChoose={item => chooseRecipe(item.recipe_path, item)} />
          </Panel>
        </section>
      )}
    </div>
  );
};

export default SweepsTab;
