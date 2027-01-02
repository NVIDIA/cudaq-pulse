import { useEffect, useId, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import LearnButton from "../common/LearnButton";
import Panel from "../common/Panel";
import ScrubNumber, { formatScrub } from "../../design/ScrubNumber";
import { recordChange } from "../../design/history";
import { rpc } from "../../pulse/rpc";
import AxisRuler from "./AxisRuler";
import { activeRun, type AxisKind, type AxisValue, type Execution, type Recipe, type RecipeFile, type Spacing, type SweepAxis, type SweepRun } from "./sweepData";
import type { SweepDraft, AxisDraft } from "./sweepDrafts";
import "./sweeps.css";

type SweepAction = "validate" | "save" | "compile" | "run";
type AxisField = "name" | "label" | "unit" | "type" | "spacing" | "start" | "stop" | "count" | "values" | "analysisRole";

const fieldNames: Record<AxisField, string> = {
  name: "parameter name", label: "display label", unit: "unit", type: "type", spacing: "spacing",
  start: "start", stop: "stop", count: "points", values: "points", analysisRole: "analysis role",
};

interface SweepBuilderProps {
  compilerBound?: boolean;
  unsavedSource?: boolean;
  record: RecipeFile;
  executionOnly?: boolean;
  calibration?: boolean;
  historyScope: string;
  readiness?: ReactNode;
  experimentPicker: ReactNode;
  run: SweepRun | null;
  busy: boolean;
  draft?: SweepDraft;
  hardwareReview: Execution | null;
  hardwarePreview?: Record<string, unknown>;
  onChange: (axes: AxisDraft[]) => void;
  onRebase: () => void;
  onDiscard: () => void;
  onAction: (action: SweepAction, recipe: Recipe) => void;
  onCancel: () => void;
  onConfirmHardware: () => void;
  onDismissHardware: () => void;
  message: string | null;
  error: string | null;
  scopeError?: boolean;
}

const control = "w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1";
const field = "grid min-w-0 gap-1";
const button = "pl-button";
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

function scrubStep(axis: AxisDraft) {
  if (axis.type === "integer") return 1;
  const span = Math.abs(Number(axis.stop) - Number(axis.start));
  if (!Number.isFinite(span) || span === 0) return 0.01;
  return Math.max(1e-6, 10 ** Math.floor(Math.log10(span)) / 100);
}

function rulerRange(axis: AxisDraft) {
  if (axis.spacing === "values" || axis.type === "string" || axis.type === "boolean") return null;
  if (!decimal.test(axis.start.trim()) || !decimal.test(axis.stop.trim())) return null;
  const start = Number(axis.start), stop = Number(axis.stop);
  if (!Number.isFinite(start) || !Number.isFinite(stop)) return null;
  if (axis.spacing === "log" && (start <= 0 || stop <= 0)) return null;
  const count = decimal.test(axis.count.trim()) ? Number(axis.count) : NaN;
  return { start, stop, count: Number.isInteger(count) && count > 0 ? count : null };
}

function axisDraft(axis: SweepAxis, id: number): AxisDraft {
  return {
    id,
    initial: axis,
    name: axis.name,
    label: axis.label ?? "",
    unit: axis.unit ?? "",
    analysisRole: axis.analysis_role,
    type: axis.type ?? "float",
    spacing: axis.spacing ?? "linear",
    start: String(axis.start ?? 0),
    stop: String(axis.stop ?? 1),
    count: String(axis.count ?? 2),
    values: JSON.stringify(axis.values ?? [axis.start ?? 0, axis.stop ?? 1]),
  };
}

function valuesArray(text: string): AxisValue[] {
  try {
    const values: unknown = JSON.parse(text);
    if (Array.isArray(values) && values.length && values.every(value => ["number", "boolean", "string"].includes(typeof value))) {
      return values;
    }
  } catch {
    // The caller can show a single error for malformed or non-array input.
  }
  throw new Error("Explicit points must be a nonempty array of numbers, text, or Boolean values.");
}

function pointCount(axes: AxisDraft[]): number | null {
  try {
    return axes.reduce((total, axis) => {
      const count = axis.spacing === "values" ? valuesArray(axis.values).length
        : decimal.test(axis.count.trim()) ? Number(axis.count) : NaN;
      if (!Number.isInteger(count) || count <= 0) throw new Error();
      return total * count;
    }, 1);
  } catch {
    return null;
  }
}

function toAxis(draft: AxisDraft): SweepAxis {
  const axis: SweepAxis = {
    ...draft.initial,
    name: draft.name.trim(),
    label: draft.label.trim() || draft.name.trim(),
    unit: draft.unit.trim(),
    type: draft.type,
    spacing: draft.spacing,
  };
  if (draft.analysisRole) axis.analysis_role = draft.analysisRole;
  else delete axis.analysis_role;
  if (!axis.name) throw new Error("Every sweep axis needs a parameter name.");
  if (draft.spacing === "values") {
    axis.values = valuesArray(draft.values);
    axis.start = axis.values[0];
    axis.stop = axis.values[axis.values.length - 1];
    axis.count = axis.values.length;
  } else {
    if (![draft.start, draft.stop, draft.count].every(value => decimal.test(value.trim()))) {
      throw new Error("Complete the start, stop, and point count with numbers for each sweep axis.");
    }
    axis.start = Number(draft.start);
    axis.stop = Number(draft.stop);
    axis.count = Number(draft.count);
    if (!Number.isFinite(axis.start) || !Number.isFinite(axis.stop) || !Number.isInteger(axis.count) || axis.count <= 0) {
      throw new Error("Use finite endpoints and a positive point count.");
    }
    delete axis.values;
  }
  delete axis.samples;
  return axis;
}

/** Whether the Pulse MLIR at *path* moves qudits, so it can be called a motion capture. */
function useMovesQudits(path: string | undefined) {
  const [moves, setMoves] = useState<{ path: string; moves: boolean }>();
  useEffect(() => {
    if (!path) return;
    let current = true;
    rpc<{ text: string }>("read_file", { path })
      .then(({ text }) => { if (current) setMoves({ path, moves: /\bpulse\.get_move_line\b/.test(text) }); })
      .catch(() => { if (current) setMoves({ path, moves: false }); });
    return () => { current = false; };
  }, [path]);
  return Boolean(path && moves?.path === path && moves.moves);
}

const SweepBuilder = ({
  record, historyScope, experimentPicker, run, busy, draft, hardwareReview, hardwarePreview, onChange, onRebase, onDiscard, onAction, onCancel,
  onConfirmHardware, onDismissHardware, message, error, scopeError, executionOnly = false, calibration = false, readiness,
  compilerBound = false, unsavedSource = false,
}: SweepBuilderProps) => {
  const [search] = useSearchParams();
  const recipe = record.recipe;
  const previewText = hardwarePreview ? JSON.stringify(hardwarePreview, null, 2) : "";
  const draftAxes = executionOnly ? undefined : draft?.axes;
  const axes = draftAxes ?? recipe.axes.map(axisDraft);
  const conflicted = Boolean(draftAxes && draft?.revision !== record.revision);
  const [editAxis, setEditAxis] = useState(Boolean(draftAxes));
  const [localError, setLocalError] = useState<string | null>(null);
  const fieldId = useId();
  const points = pointCount(axes);
  const running = activeRun(run);
  const hardware = recipe.backend?.startsWith("hardware:");
  const compileOnly = recipe.routine.options?.compile_only === true;
  const motion = useMovesQudits(compileOnly && recipe.routine.kind === "mlir" ? recipe.routine.source : undefined);
  const earlierRun = run?.recipe_path === record.path && Boolean(run.recipe_revision) && run.recipe_revision !== record.revision;
  const completed = run?.completed_points ?? 0;
  const percent = run?.point_count ? Math.round(100 * completed / run.point_count) : 0;

  function commit(label: string, next: AxisDraft[], mergeKey?: string) {
    setLocalError(null);
    recordChange(label, axes, next, value => onChange(value), mergeKey);
  }

  function update(index: number, fields: Partial<AxisDraft>, changed: AxisField) {
    const axis = axes[index];
    commit(`edit ${axis.label || axis.name} ${fieldNames[changed]}`,
      axes.map((item, position) => position === index ? { ...item, ...fields } : item),
      `sweep:${JSON.stringify([historyScope, record.path, record.revision, axis.id, changed])}`);
  }

  function changeType(index: number, type: AxisKind) {
    const axis = axes[index];
    const typeFields: Partial<AxisDraft> = { type };
    if (type === "string" || type === "boolean") {
      typeFields.spacing = "values";
      typeFields.unit = "";
      typeFields.analysisRole = undefined;
      if (axis.type !== type) typeFields.values = type === "boolean" ? "[false, true]" : '["first", "second"]';
    } else if (type === "integer" && axis.spacing === "log") {
      typeFields.spacing = "linear";
    }
    update(index, typeFields, "type");
  }

  function addAxis() {
    const names = new Set([...axes.map(axis => axis.name), ...Object.keys(recipe.parameters ?? {})]);
    let ordinal = axes.length + 1;
    while (names.has("parameter_" + ordinal)) ordinal += 1;
    const id = Math.max(-1, ...axes.map(axis => axis.id)) + 1;
    commit("add sweep axis", [...axes, axisDraft({ name: "parameter_" + ordinal, start: 0, stop: 1, count: 2 }, id)]);
  }

  function removeAxis(id: number) {
    const axis = axes.find(item => item.id === id);
    commit(`remove ${axis?.label || axis?.name || "sweep"} axis`, axes.filter(item => item.id !== id));
  }

  function action(next: SweepAction) {
    try {
      const draftRecipe = draftAxes ? { ...recipe, axes: draftAxes.map(toAxis) } : recipe;
      setLocalError(null);
      onAction(next, draftRecipe);
    } catch (exception) {
      setLocalError(exception instanceof Error ? exception.message : String(exception));
    }
  }

  const locked = busy || running || conflicted;
  const runLabel = hardware ? "Review hardware run" : executionOnly ? "Run experiment" : calibration ? "Run calibration" : "Run sweep";
  const compilerLink = `/?${new URLSearchParams({ recipe: record.path })}`;
  const calibrationLink = `/calibration?${new URLSearchParams({ recipe: record.path })}#builder`;
  const resultSearch = run ? new URLSearchParams({ recipe: record.path, run: run.id }) : undefined;
  const selectedPoint = search.get("point");
  if (selectedPoint !== null && search.get("run") === run?.id) resultSearch?.set("point", selectedPoint);
  const composition = recipe.routine.options?.control_composition;

  return (
    <Panel title={compilerBound ? recipe.name : executionOnly ? "Execute experiment" : calibration ? "Calibration setup" : "Sweep Builder"} actions={executionOnly
      ? <Link className={button} to={compilerLink}>{unsavedSource ? "Save in Compiler" : "Open in Compiler"}</Link>
      : <div className="flex flex-wrap items-center gap-2">
        {calibration && <Link className={button} to={compilerLink}>Open in Compiler</Link>}
        {calibration ? <LearnButton topic="pulse_lab_sweep_spacing" compact /> : <LearnButton topic="parameter_sweep" />}
      </div>}>
      <div className="sweep-form min-w-0 space-y-4 text-xs">
        {calibration && <p id="program" className="scroll-mt-24 text-[var(--muted)]">
          Choose a saved routine for an isolated calibration. Open full experiment workflows in Compiler.
        </p>}
        {experimentPicker}
        {executionOnly && run?.error && !localError && !error && (
          <div role="alert" className="space-y-1 break-words text-[var(--pl-danger-fg)]">
            <p className="font-semibold">{run.action === "compile" ? "Compilation failed" : "Run failed"}</p>
            <p>{run.error}</p>
          </div>
        )}
        {readiness}
        {compileOnly && <p className="text-[var(--muted)]">{motion
          ? "Compile this motion capture to inspect its schedule."
          : "This experiment is compile-only. Compile to inspect its schedule."}</p>}
        {unsavedSource && <p role="status" className="text-[var(--muted)]">Save your source in Compiler before running this experiment.</p>}
        {executionOnly && draft && !compileOnly && <p className="text-[var(--muted)]">
          Run uses the saved axes. <Link className="text-[var(--accent)] hover:underline" to={calibrationLink}>Review unsaved axes in Calibration</Link>.
        </p>}
        {conflicted && (
          <div className="sweep-review space-y-2">
            <p role="alert">The saved recipe changed. Review the saved axes and choose how to continue with your draft.</p>
            <details>
              <summary className="cursor-pointer">Review saved axes</summary>
              <pre className="mt-2 max-h-48 overflow-auto">{JSON.stringify(recipe.axes, null, 2)}</pre>
            </details>
            <p className="text-[var(--muted)]">Keeping the draft applies its axes to the latest recipe for review before saving.</p>
            <button type="button" className={button} disabled={busy || running} onClick={() => {
              setLocalError(null);
              onRebase();
            }}>Keep draft axes</button>
          </div>
        )}
        {!executionOnly && axes.map((axis, index) => {
          const name = axis.label || axis.name || "Sweep parameter";
          const step = scrubStep(axis);
          const integer = axis.type === "integer";
          const range = rulerRange(axis);
          return (
            <fieldset key={axis.id} disabled={locked} className="sweep-axis min-w-0">
              <legend className="max-w-full break-words px-1 font-semibold">{name}{axis.unit ? ` (${axis.unit})` : ""}</legend>
              {editAxis && (
                <div className="sweep-fields mb-3 gap-3">
                  <label className={field + " col-span-full"}>Parameter name
                    <input className={control} value={axis.name} onChange={event => update(index, { name: event.target.value }, "name")} />
                  </label>
                  <label className={field}>Display label
                    <input className={control} value={axis.label} onChange={event => update(index, { label: event.target.value }, "label")} />
                  </label>
                  <label className={field}>Unit
                    <input className={control} value={axis.unit} onChange={event => update(index, { unit: event.target.value }, "unit")} />
                  </label>
                  <label className={field}>Parameter type
                    <select className={control} value={axis.type} onChange={event => changeType(index, event.target.value as AxisKind)}>
                      <option value="float">Float</option><option value="integer">Integer</option><option value="boolean">Boolean</option><option value="string">Text</option>
                    </select>
                  </label>
                  {(axis.type === "float" || axis.type === "integer") && <label className={field}>Analysis role
                    <select className={control} value={axis.analysisRole ?? ""}
                      onChange={event => update(index, {
                        analysisRole: event.target.value === "drive_amplitude" ? "drive_amplitude" : undefined,
                      }, "analysisRole")}>
                      <option value="">Automatic</option><option value="drive_amplitude">Drive amplitude</option>
                    </select>
                  </label>}
                  <label className={field}>Spacing
                    <select className={control} value={axis.spacing} onChange={event => update(index, { spacing: event.target.value as Spacing }, "spacing")}>
                      <option value="linear" disabled={axis.type === "string" || axis.type === "boolean"}>Linear</option>
                      <option value="log" disabled={axis.type !== "float"}>Logarithmic</option>
                      <option value="values">Explicit</option>
                    </select>
                  </label>
                </div>
              )}
              {axis.spacing === "values" ? (
                <label className={field}>Points (JSON array)
                  <textarea className={control + " font-mono"} rows={2} value={axis.values} onChange={event => update(index, { values: event.target.value }, "values")} />
                </label>
              ) : (
                <div className="space-y-2">
                  <div className="sweep-fields gap-3">
                    <div className={field}>
                      <label htmlFor={`${fieldId}-${axis.id}-start`}>Start</label>
                      <ScrubNumber id={`${fieldId}-${axis.id}-start`} value={axis.start} step={step} integer={integer}
                        unit={axis.unit || undefined} disabled={locked} inputMode={integer ? "numeric" : "decimal"}
                        onValueChange={text => update(index, { start: text }, "start")} />
                    </div>
                    <div className={field}>
                      <label htmlFor={`${fieldId}-${axis.id}-stop`}>Stop</label>
                      <ScrubNumber id={`${fieldId}-${axis.id}-stop`} value={axis.stop} step={step} integer={integer}
                        unit={axis.unit || undefined} disabled={locked} inputMode={integer ? "numeric" : "decimal"}
                        onValueChange={text => update(index, { stop: text }, "stop")} />
                    </div>
                    <div className={field + " col-span-full"}>
                      <label htmlFor={`${fieldId}-${axis.id}-count`}>Points</label>
                      <ScrubNumber id={`${fieldId}-${axis.id}-count`} value={axis.count} step={1} min={1} integer disabled={locked}
                        className="max-w-[7rem]" onValueChange={text => update(index, { count: text }, "count")} />
                    </div>
                  </div>
                  {range && <AxisRuler name={name} unit={axis.unit} start={range.start} stop={range.stop} count={range.count}
                    log={axis.spacing === "log"} integer={integer} step={step} disabled={locked}
                    onChange={(changed, value) => update(index, {
                      [changed]: axis.spacing === "log" ? String(Number(value.toPrecision(4))) : formatScrub(value, step, integer),
                    }, changed)} />}
                </div>
              )}
              {editAxis && <button type="button" className={button + " mt-2"} onClick={() => removeAxis(axis.id)}>Remove axis</button>}
            </fieldset>
          );
        })}
        {!executionOnly && <div className="flex flex-wrap gap-2">
          <button type="button" className={button} aria-expanded={editAxis} onClick={() => setEditAxis(!editAxis)}>{editAxis ? "Done editing axes" : "Edit axes"}</button>
          {editAxis && <button type="button" className={button} disabled={busy || running || conflicted || axes.length >= 12} onClick={addAxis}>Add axis</button>}
        </div>}
        <div className="sweep-summary space-y-2">
          {executionOnly && <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <span>Program</span><span className="min-w-0 break-all font-mono text-[var(--text)]">{recipe.routine.source}</span>
          </div>}
          {executionOnly && typeof composition === "string" && <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <span>Control composition</span><span className="min-w-0 break-all font-mono text-[var(--text)]">{composition}</span>
          </div>}
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1"><span>Total points</span><span className="min-w-0 break-words font-mono text-[var(--text)]">{points?.toLocaleString() ?? "—"}</span></div>
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
            <span>Backend</span>
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <span className="min-w-0 break-words text-[var(--text)]">{recipe.backend ?? "simulator"}</span>
              {executionOnly && <LearnButton topic="pulse_lab_run_backend" compact />}
            </div>
          </div>
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1"><span>Shots per point</span><span className="min-w-0 break-words font-mono text-[var(--text)]">{recipe.shots ?? 1}</span></div>
          {run && (
            <div className="mt-2 space-y-2 border-t border-[var(--border)] pt-2">
              {earlierRun && <p className="text-[var(--muted)]" role="status">The recorded run used an earlier saved recipe.</p>}
              <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                <span>{executionOnly && (run.action === "compile" ? "Compile · " : "Run · ")}{run.status}</span>
                <span className="min-w-0 break-words font-mono text-[var(--text)]">{completed} / {run.point_count} ({percent}%)</span>
              </div>
              <progress aria-label={calibration ? "Calibration progress" : "Sweep progress"}
                max={Math.max(1, run.point_count)} value={completed} className="block w-full" />
              {executionOnly && resultSearch && (run.status === "succeeded" || completed > 0) && <Link className="inline-block text-[var(--accent)] hover:underline"
                to={{ pathname: "/run", search: resultSearch.toString(), hash: "results" }}>
                {run.action === "compile" ? "Inspect compile output" : "Inspect results"}
              </Link>}
              {calibration && resultSearch && run.action === "run" && (run.status === "succeeded" || completed > 0) &&
                <Link className="inline-block text-[var(--accent)] hover:underline"
                  to={{ pathname: "/calibration", search: resultSearch.toString(), hash: "heatmap" }}>View calibration results</Link>}
            </div>
          )}
        </div>
        {hardwareReview && (
          <div className="sweep-review space-y-2" role="group" aria-label="Review hardware run">
            <p className="font-semibold">Review hardware run</p>
            <p className="break-words text-[var(--muted)]">{hardwareReview.backend} · {hardwareReview.target}</p>
            <p>{hardwareReview.point_count.toLocaleString()} points × {hardwareReview.shots.toLocaleString()} shots · {hardwareReview.total_shots.toLocaleString()} total shots</p>
            {!!hardwareReview.host_environment?.length && <p className="break-words text-[var(--muted)]">
              Host environment <code>{hardwareReview.host_environment.join(", ")}</code>
            </p>}
            {previewText && <details className="min-w-0 rounded border border-[var(--border)] p-2">
              <summary className="cursor-pointer font-medium">Adapter request preview</summary>
              <p className="my-2 text-[var(--muted)]">Includes up to three points in the adapter’s input units. Run supplies the snapshot paths and toolchain environment.</p>
              <pre aria-label="Preview of adapter input" className="max-h-48 overflow-auto rounded bg-[var(--bg)] p-2 text-xs">
                {previewText}
              </pre>
              <a className={button + " mt-2 inline-flex items-center"} download="pulse-lab-adapter-preview.json"
                href={`data:application/json;charset=utf-8,${encodeURIComponent(previewText)}`}>Download preview</a>
            </details>}
            <div className="flex flex-wrap gap-2">
              <button type="button" className={button} onClick={onDismissHardware}>Cancel</button>
              <button type="button" className="pl-button sweep-confirm" disabled={busy || unsavedSource}
                onClick={onConfirmHardware}>Confirm hardware run</button>
            </div>
          </div>
        )}
        {running ? (
          <button type="button" onClick={onCancel} disabled={busy} className="pl-button sweep-cancel" data-command="cancel-run">Cancel run</button>
        ) : (
          <button type="button" onClick={() => action("run")} disabled={compileOnly || busy || unsavedSource || Boolean(draftAxes) || Boolean(hardwareReview)}
            className="pl-button pl-button--primary sweep-run" data-command="run" data-command-label={runLabel}>
            {runLabel}
          </button>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className={button} disabled={busy || conflicted || unsavedSource} onClick={() => action("validate")} data-command="validate">Validate</button>
          {!executionOnly && <button type="button" className={button} disabled={busy || !draftAxes || conflicted} onClick={() => action("save")}
            data-command="save-recipe">Save recipe</button>}
          <button type="button" className={button} disabled={busy || unsavedSource || Boolean(draftAxes) || running} onClick={() => action("compile")}
            data-command="compile-recipe" data-command-label="Compile recipe">Compile</button>
          {draftAxes && <>
            <span className="text-[var(--muted)]">Unsaved sweep draft{!conflicted && ". Save recipe before running."}</span>
            <button type="button" className={button} disabled={busy} onClick={() => {
              setLocalError(null);
              onDiscard();
            }}>Discard draft</button>
          </>}
        </div>
        {(localError || error) && <p className="break-words text-[var(--danger)]" role="alert">{localError || error}</p>}
        {scopeError && !localError && <Link className={button + " inline-block"} to={{
          pathname: "/device", search: new URLSearchParams({ recipe: record.path, category: "quantum" }).toString(), hash: "target",
        }}>Edit CPU simulation scope</Link>}
        {message && !localError && !error && <p className="break-words text-[var(--muted)]" role="status">{message}</p>}
      </div>
    </Panel>
  );
};

export default SweepBuilder;
