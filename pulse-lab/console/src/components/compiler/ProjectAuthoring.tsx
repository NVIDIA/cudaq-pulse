// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from "react";
import { rpc } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import SimulationTerms from "../../pulse/SimulationTerms";
import MeasuredDriveFields from "./MeasuredDriveFields";
import { describeError, type ProjectFile, type Recipe, type RecipeItem } from "./pulseCompiler";
import {
  fixedParameterKind, fixedParameterText, fixedParametersJSON, fixedParameterValue, fixedParameterValues,
  inferredEntry, nextRecipePath, routineKind, routineKinds, sourceTemplates,
  type FixedParameterKind, type FixedParameterRow, type GeneratedRoutine, type RecipeDocument, type RoutineKind,
} from "./authoring";

const control = "w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2 text-xs text-[var(--text)]";
const secondary = "rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-2 text-xs font-medium disabled:opacity-50";
const primary = "rounded-md bg-[var(--accent)] px-3 py-2 text-xs font-bold text-black disabled:opacity-50";

function Modal({ title, children, busy, close }: { title: string; children: ReactNode; busy: boolean; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const heading = useId();
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog ref={ref} aria-labelledby={heading}
      onCancel={(event) => { event.preventDefault(); if (!busy) close(); }}
      className="fixed max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-2xl overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--panel)] text-[var(--text)] backdrop:bg-black/60">
      <div className="flex items-center justify-between gap-3 border-b border-[var(--border)] px-4 py-3">
        <h2 id={heading} className="text-sm font-bold">{title}</h2>
        <button type="button" className={secondary} onClick={close} disabled={busy}>Close</button>
      </div>
      {children}
    </dialog>
  );
}

function Field({ label, children, className = "" }: { label: string; children: ReactNode; className?: string }) {
  return <label className={`flex min-w-0 flex-col gap-1 text-xs text-[var(--muted)] ${className}`}>
    <span>{label}</span>
    {children}
  </label>;
}

export function NewSourceDialog({ close, onCreated, recorded, imported }: {
  close: () => void;
  onCreated: (file: ProjectFile) => void;
  recorded?: { path: string; text: string };
  imported?: { file: File; folder: string };
}) {
  const defaultSource = browserRuntime ? "mlir" : "python";
  const initialDirectory = imported?.folder ?? "routines";
  const [template, setTemplate] = useState<keyof typeof sourceTemplates | "import">(imported ? "import" : defaultSource);
  const [path, setPath] = useState(recorded?.path ?? (imported ? `${initialDirectory}/${imported.file.name}` : sourceTemplates[defaultSource].path));
  const [localFile, setLocalFile] = useState<File | undefined>(imported?.file);
  const chooser = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !path.trim() || (template === "import" && !localFile)) return;
    setBusy(true);
    setError("");
    try {
      let text: string;
      if (recorded) {
        if (!path.trim().endsWith(".mlir")) throw new Error("Scheduled Pulse MLIR source paths must end with .mlir.");
        text = recorded.text;
      } else if (template === "import") {
        if (!localFile) return;
        if (localFile.size > 2 * 1024 * 1024) throw new Error("Source files must be 2 MiB or smaller.");
        const bytes = await localFile.arrayBuffer();
        try {
          text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
        } catch {
          throw new Error("Choose a UTF-8 text source file.");
        }
      } else text = sourceTemplates[template].text;
      const file = await rpc<ProjectFile>("create_file", { path: path.trim(), text });
      onCreated(file);
    } catch (reason) {
      setError(reason !== null && typeof reason === "object" && "code" in reason && reason.code === "conflict"
        ? "A file already exists at this path. Choose a different path."
        : describeError(reason));
    } finally {
      setBusy(false);
    }
  }

  return <Modal title={recorded ? "Save scheduled MLIR" : "New source"} busy={busy} close={close}>
    <form onSubmit={create} className="space-y-3 p-4">
      <div className={`grid grid-cols-1 gap-3 ${recorded ? "" : "sm:grid-cols-[1fr_2fr]"}`}>
        {!recorded && <Field label="Create from">
          <select className={control} value={template} disabled={busy} onChange={(event) => {
            const selected = event.target.value as keyof typeof sourceTemplates | "import";
            const suggested = template === "import" ? (localFile ? `${initialDirectory}/${localFile.name}` : "") : sourceTemplates[template].path;
            setTemplate(selected);
            if (!path || path === suggested) {
              setPath(selected === "import" ? (localFile ? `${initialDirectory}/${localFile.name}` : "") : sourceTemplates[selected].path);
            }
          }}>
            {Object.entries(sourceTemplates).map(([id, entry]) => <option key={id} value={id}>{entry.label}</option>)}
            <option value="import">Import a local file</option>
          </select>
        </Field>}
        <Field label="Project-relative source path">
          <input className={control} required value={path} disabled={busy} onChange={(event) => setPath(event.target.value)}
            placeholder="routines/my_pulse.py" autoFocus />
        </Field>
      </div>
      {recorded && <p className="text-xs text-[var(--muted)]">Use this file in a Pulse MLIR experiment with concrete input enabled.</p>}
      {!recorded && template === "import" && <Field label="Local source file">
        <input ref={chooser} type="file" className="sr-only" tabIndex={-1} disabled={busy} onChange={event => {
          const file = event.target.files?.[0];
          const previous = localFile ? `${initialDirectory}/${localFile.name}` : "";
          setLocalFile(file);
          if (!path || path === previous) setPath(file ? `${initialDirectory}/${file.name}` : "");
          setError("");
        }} />
        <span className="flex min-w-0 flex-wrap items-center gap-2">
          <button className={secondary} type="button" disabled={busy}
            onClick={event => { event.preventDefault(); chooser.current?.click(); }}>
            {localFile ? "Change file" : "Choose file"}
          </button>
          {localFile && <span className="min-w-0 break-all font-mono text-[var(--text)]">{localFile.name}</span>}
        </span>
      </Field>}
      {error && <p role="alert" className="text-xs text-[var(--danger)]">{error}</p>}
      <button type="submit" className={primary} disabled={busy || (template === "import" && !localFile)}>
        {busy ? "Saving…" : recorded ? "Save MLIR source" : template === "import" ? "Import file" : "Create file"}
      </button>
    </form>
  </Modal>;
}

function parseJSON(text: string, label: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(label + " must contain valid JSON.");
  }
}

function jsonObject(text: string, label: string): Record<string, unknown> {
  const value = parseJSON(text, label);
  if (!value || Array.isArray(value) || typeof value !== "object") throw new Error(label + " must be a JSON object.");
  return value as Record<string, unknown>;
}

function parsedOptions(text: string) {
  try {
    return jsonObject(text, "Routine options");
  } catch {
    return undefined;
  }
}

function objectValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

const visualCompiler = (value: unknown) => value === "python" || value === "rust" || value === "mlir" ? value : undefined;

function SimulationFields({ options, onChange, busy, sdk }: {
  options: Record<string, unknown>;
  onChange: (options: Record<string, unknown>) => void;
  busy: boolean;
  sdk?: "python" | "rust";
}) {
  const simulation = objectValue(options.simulation);
  const advanced = browserRuntime || sdk !== undefined;
  const seed = browserRuntime ? options.seed : sdk === "rust" ? options.seed ?? simulation.seed : simulation.seed;
  const step = sdk === "rust" ? options.dt_ns ?? simulation.dt_ns : simulation.dt_ns;
  function setSetting(key: string, value: unknown) {
    const next = { ...options };
    if (browserRuntime && key === "seed") {
      if (value === undefined) delete next.seed;
      else next.seed = value;
    } else {
      const settings = { ...simulation };
      // Older Rust recipes stored the integration step and seed at the routine level.
      if (sdk === "rust" && (key === "seed" || key === "dt_ns")) delete next[key];
      if (value === undefined) delete settings[key];
      else settings[key] = value;
      if (Object.keys(settings).length) next.simulation = settings;
      else delete next.simulation;
    }
    onChange(next);
  }
  return <fieldset disabled={busy} className="min-w-0 space-y-3 rounded-md border border-[var(--border)] p-3">
    <legend className="px-1 text-xs font-semibold">{browserRuntime ? "Browser simulation" : sdk ? "SDK simulation" : "CPU simulation"}</legend>
    {advanced && <div className="grid gap-3 sm:grid-cols-2">
      <Field label="Readout branch coverage">
        <select className={control} value={simulation.branches === "sampled" ? "sampled" : "all"}
          onChange={event => setSetting("branches", event.target.value)}>
          <option value="all">All branches · exact probabilities</option>
          <option value="sampled">Sampled branches · from shots</option>
        </select>
      </Field>
      <Field label="Shot seed">
        <input className={control} type="number" min={0} max={Number.MAX_SAFE_INTEGER} step={1}
          value={typeof seed === "number" ? seed : ""} placeholder="Default"
          onChange={event => {
            const input = event.target;
            if (input.value === "") setSetting("seed", undefined);
            else if (input.validity.valid && Number.isSafeInteger(input.valueAsNumber)) setSetting("seed", input.valueAsNumber);
          }} />
      </Field>
      {sdk && <Field label="Maximum integration step (ns)">
        <input className={control} type="number" step="any" value={typeof step === "number" ? step : ""}
          placeholder={sdk === "rust" ? "0.025" : "SDK default"} onChange={event => {
            const input = event.target;
            const value = input.valueAsNumber;
            if (input.value === "") setSetting("dt_ns", undefined);
            else if (Number.isFinite(value)) setSetting("dt_ns", value);
          }} />
      </Field>}
    </div>}
    <label className="flex items-center gap-2 text-xs text-[var(--muted)]">
      <input type="checkbox" checked={simulation.record_density_matrix === true}
        onChange={event => setSetting("record_density_matrix", event.target.checked || undefined)} />
      Record final density matrix
    </label>
    {sdk && <p className="text-xs text-[var(--muted)]">Density capture needs a dense simulation result with at most 81 basis states.</p>}
  </fieldset>;
}

function lookupRows(value: unknown): [number | null, number | null][] {
  if (!Array.isArray(value)) return [];
  return value.map(pair => {
    if (!Array.isArray(pair) || pair.length !== 2) return [null, null];
    return [typeof pair[0] === "number" && Number.isFinite(pair[0]) ? pair[0] : null,
      typeof pair[1] === "number" && Number.isFinite(pair[1]) ? pair[1] : null];
  });
}

function validateClassicalLookups(value: unknown) {
  for (const [name, raw] of Object.entries(objectValue(value))) {
    const spec = objectValue(raw);
    if (spec.kind !== "lookup") continue;
    const pairs = lookupRows(spec.values);
    if (!pairs.length || pairs.length > 256 || pairs.some(([input, output]) => input === null || output === null) ||
        new Set(pairs.map(([input]) => input)).size !== pairs.length) {
      throw new Error(`The ${name} lookup needs 1 to 256 finite replies with distinct inputs.`);
    }
  }
}

function ClassicalHandlerFields({ options, change, busy }: {
  options: Record<string, unknown>;
  change: (key: string, value: unknown) => void;
  busy: boolean;
}) {
  const handlers = objectValue(options.classical_handlers);
  const [newHandler, setNewHandler] = useState("");
  const name = newHandler.trim();
  const alreadyConfigured = Object.prototype.hasOwnProperty.call(handlers, name);
  const updateHandler = (name: string, patch: Record<string, unknown>) => change("classical_handlers", {
    ...handlers, [name]: { ...objectValue(handlers[name]), ...patch },
  });
  const removeHandler = (name: string) => {
    const next = { ...handlers };
    delete next[name];
    change("classical_handlers", Object.keys(next).length ? next : undefined);
  };
  function addHandler() {
    if (!name || alreadyConfigured) return;
    updateHandler(name, { kind: "identity" });
    setNewHandler("");
  }

  return <details open={Object.keys(handlers).length > 0 || undefined} className="rounded-md border border-[var(--border)]">
    <summary className="cursor-pointer px-3 py-2 text-xs font-semibold">Classical handlers</summary>
    <fieldset disabled={busy} className="min-w-0 space-y-3 border-t border-[var(--border)] p-3">
      {Object.entries(handlers).map(([name, raw]) => {
        const spec = objectValue(raw);
        const rows = lookupRows(spec.values).slice(0, 256);
        return <div key={name} className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]">
        <code className="col-span-full min-w-0 self-center break-all text-xs sm:col-span-1">{name}</code>
        <Field label={`Response for ${name}`}>
          <select className={control} value={String(spec.kind ?? "")} onChange={event => {
            const kind = event.target.value;
            updateHandler(name, { kind, ...(kind === "lookup" && !rows.length ? { values: [[0, 0]] } : {}) });
          }}>
            <option value="" disabled>Choose a response</option>
            <option value="identity">Return the inputs</option>
            <option value="not_bit">Invert the bit</option>
            <option value="lookup">Look up a reply</option>
          </select>
        </Field>
        <button type="button" className={secondary} aria-label={`Remove handler ${name}`} onClick={() => removeHandler(name)}>Remove</button>
        {spec.kind === "lookup" && <div className="col-span-full min-w-0 space-y-2 border-b border-[var(--border)] pb-2">
          {rows.map(([input, reply], index) => <div key={index} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-end gap-2">
            {([["Input", input], ["Reply", reply]] as const).map(([label, value], column) => <Field key={label} label={`${label} ${index + 1}`}>
              <input type="number" step="any" required className={control} value={value ?? ""}
                aria-label={`${label} ${index + 1} for ${name}`} onChange={({ target }) => {
                  const next = rows.map(pair => [...pair]);
                  next[index][column] = Number.isFinite(target.valueAsNumber) ? target.valueAsNumber : null;
                  updateHandler(name, { values: next });
                }} />
            </Field>)}
            <button type="button" className={secondary} aria-label={`Remove reply ${index + 1} for ${name}`} disabled={rows.length === 1}
              onClick={() => updateHandler(name, { values: rows.filter((_pair, row) => row !== index) })}>Remove</button>
          </div>)}
          <button type="button" className={secondary} disabled={rows.length === 256} onClick={() => {
            const occupied = new Set(rows.map(([input]) => input));
            const input = Array.from({ length: rows.length + 1 }, (_item, index) => index).find(value => !occupied.has(value));
            updateHandler(name, { values: [...rows, [input, 0]] });
          }}>Add reply for {name}</button>
          <p className="text-xs text-[var(--muted)]">Each input has one reply in the callable’s declared scalar types.</p>
        </div>}
      </div>;
      })}
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-2">
        <Field label="MLIR callable name">
          <input className={control} value={newHandler} onChange={event => setNewHandler(event.target.value)}
            placeholder="decode_bit" maxLength={120} spellCheck={false} />
        </Field>
        <button type="button" className={secondary} disabled={!name || alreadyConfigured} onClick={addHandler}>Add handler</button>
      </div>
    </fieldset>
  </details>;
}

function jsonArray(text: string, label: string): unknown[] {
  const value = parseJSON(text, label);
  if (!Array.isArray(value)) throw new Error(label + " must be a JSON array.");
  return value;
}

function strings(text: string, label: string): string[] {
  const value = jsonArray(text, label);
  if (!value.every((item) => typeof item === "string" && item.trim())) throw new Error(label + " must contain strings.");
  return value as string[];
}

type ParameterDraft = {
  rows: FixedParameterRow[];
  text: string;
  invalid?: { view: "form" | "json"; message: string };
};

const parameterKinds: [FixedParameterKind, string][] = [
  ["number", "Number"], ["integer", "Integer"], ["boolean", "Boolean"], ["text", "Text"], ["json", "JSON"],
];

function ParameterFields({ draft, busy, update, add, remove }: {
  draft: ParameterDraft;
  busy: boolean;
  update: (row: FixedParameterRow) => void;
  add: () => void;
  remove: (id: number) => void;
}) {
  return <fieldset disabled={busy || draft.invalid?.view === "json"} className="min-w-0 space-y-2 rounded-md border border-[var(--border)] p-3">
    <legend className="px-1 text-xs font-semibold">Fixed parameters</legend>
    {draft.rows.map((row, index) => <div key={row.id} role="group" aria-label={`Fixed parameter ${index + 1}`}
      className="grid min-w-0 grid-cols-1 gap-2 border-b border-[var(--border)] pb-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,8rem)_auto]">
      <Field label="Parameter name">
        <input className={control} value={row.name} onChange={event => update({ ...row, name: event.target.value })} />
      </Field>
      <Field label="Value type">
        <select className={control} value={row.kind} onChange={event => {
          const kind = event.target.value as FixedParameterKind;
          let value: unknown;
          try { value = fixedParameterValue(row); }
          catch { value = row.text; }
          update({ ...row, kind, text: fixedParameterText(value, kind) });
        }}>
          {parameterKinds.map(([kind, label]) => <option key={kind} value={kind}>{label}</option>)}
        </select>
      </Field>
      <button type="button" aria-label={`Remove fixed parameter ${index + 1}`} className={`${secondary} self-end justify-self-start`}
        onClick={() => remove(row.id)}>Remove</button>
      <Field label={row.kind === "json" ? "JSON value" : "Value"} className="sm:col-span-full">
        {row.kind === "boolean" ? <select className={control} value={row.text} onChange={event => update({ ...row, text: event.target.value })}>
          <option value="true">True</option><option value="false">False</option>
        </select> : row.kind === "json" ? <textarea className={`${control} font-mono`} value={row.text} rows={2}
          onChange={event => update({ ...row, text: event.target.value })} />
        : <input className={`${control} font-mono`} value={row.text}
          inputMode={row.kind === "integer" ? "numeric" : row.kind === "number" ? "decimal" : undefined}
          onChange={event => update({ ...row, text: event.target.value })} />}
      </Field>
    </div>)}
    {draft.invalid && <p role="status" className="break-words text-xs text-[var(--danger)]">{draft.invalid.message}</p>}
    <button className={secondary} type="button" onClick={add}>Add parameter</button>
  </fieldset>;
}

type ExperimentProps = {
  sourcePath: string;
  sourceText: string;
  paths: string[];
  recipes: RecipeItem[];
  hardware: string[];
  existing?: Recipe;
  generated?: GeneratedRoutine;
  close: () => void;
  onSaved: (recipe: Recipe) => void;
};

export function ExperimentDialog({ sourcePath, sourceText, paths, recipes, hardware, existing, generated, close, onSaved }: ExperimentProps) {
  const original = existing?.recipe;
  const initialKind = original?.routine.kind ?? routineKind(sourcePath);
  const [source, setSource] = useState(original?.routine.source ?? sourcePath);
  const [kind, setKind] = useState<RoutineKind>(initialKind);
  const [entry, setEntry] = useState(original?.routine.entry ?? generated?.entry ?? (inferredEntry(initialKind, sourceText) || (initialKind === "rust" ? "lab_kernel" : "main")));
  const adapterEdited = useRef(false);
  const entryEdited = useRef(false);
  const [discoveringEntry, setDiscoveringEntry] = useState(false);
  const [entryNotice, setEntryNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [validation, setValidation] = useState("");
  const [advanced, setAdvanced] = useState(Boolean(original?.axes?.length || original?.routine.dependencies?.length));
  const [optionsText, setOptionsText] = useState(() => {
    const options = { ...generated?.routine_options, ...original?.routine.options };
    const language = visualCompiler(generated?.language);
    if (initialKind === "visual" && options.language === undefined && language) options.language = language;
    return JSON.stringify(options, null, 2);
  });
  const [curvePending, setCurvePending] = useState(false);
  const [commandText, setCommandText] = useState(() => JSON.stringify(original?.routine.command ?? []));
  const [dependenciesText, setDependenciesText] = useState(() => JSON.stringify(original?.routine.dependencies ?? [], null, 2));
  const [dependencyPath, setDependencyPath] = useState("");
  const nextParameterId = useRef(0);
  const initialParameters = original?.parameters ?? Object.fromEntries(
    (initialKind === "visual" ? [] : generated?.parameters ?? []).filter(parameter => parameter.default !== undefined)
      .map(parameter => [parameter.name, parameter.default]),
  );
  const [parameters, setParameters] = useState<ParameterDraft>(() => ({
    rows: Object.entries(initialParameters).map(([name, value], id) => {
      const kind = fixedParameterKind(value);
      return { id, name, kind, text: fixedParameterText(value, kind) };
    }),
    text: fixedParametersJSON(initialParameters),
  }));
  const options = parsedOptions(optionsText);
  const visualLanguage = visualCompiler(options?.language) ?? "";
  const adapter = kind === "visual" ? visualLanguage : kind;
  const canSetSystem = adapter !== "mlir" && (kind === "visual" || adapter === "rust" || adapter === "python");
  const canSetProfile = adapter === "mlir";
  const sdkSimulation = !browserRuntime && (adapter === "rust" || adapter === "python" && options?.mode !== "protocol")
    ? adapter : undefined;
  const canCaptureDensity = adapter === "mlir" || (!browserRuntime && (adapter === "native" || adapter === "packed" || sdkSimulation));
  const systemFile = typeof options?.system_file === "string" ? options.system_file : "";
  const targetJSON = typeof options?.target_json === "string" ? options.target_json : "";
  const targetProfile = typeof options?.target_profile === "string" ? options.target_profile : "";
  const pulseClock = typeof options?.clock_ghz === "number" ? options.clock_ghz : "";
  const controller = options?.controller;
  const controllerOptions = controller == null ? {} :
    typeof controller === "object" && !Array.isArray(controller) ? controller as Record<string, unknown> : undefined;
  const controllerPartition = controllerOptions?.controller;
  const controllerVersion = controllerOptions?.version === 2 ? 2 : 1;
  const controllerDisabled = !options || !controllerOptions || options.controller_export === false;
  const profileList = useId();
  const controllerHelp = useId();
  const dependencyFiles = useId();

  useEffect(() => {
    if (existing || entryEdited.current) return;
    setEntryNotice("");
    const fallback = kind === "rust" ? "lab_kernel" : "main";
    const preset = source === generated?.path && kind === initialKind ? generated.entry : undefined;
    if (preset || source === sourcePath && sourceText) {
      setEntry(preset ?? (inferredEntry(kind, sourceText) || fallback));
      setDiscoveringEntry(false);
      return;
    }
    setEntry(fallback);
    if (!source || !["python", "rust", "mlir"].includes(kind) || /\.mlirbc$/i.test(source)) {
      setDiscoveringEntry(false);
      return;
    }
    let active = true;
    setDiscoveringEntry(true);
    rpc<ProjectFile>("read_file", { path: source }).then(file => {
      if (active && !entryEdited.current) setEntry(inferredEntry(kind, file.text) || fallback);
    }).catch(() => {
      if (active && !entryEdited.current) setEntryNotice("Could not read this source to infer an entry point. Enter the entry point to use.");
    }).finally(() => {
      if (active) setDiscoveringEntry(false);
    });
    return () => { active = false; };
  }, [existing, generated, initialKind, kind, source, sourcePath, sourceText]);

  function updateParameterRows(rows: FixedParameterRow[]) {
    setValidation("");
    try {
      setParameters({ rows, text: fixedParametersJSON(fixedParameterValues(rows)) });
    } catch (reason) {
      setParameters({ ...parameters, rows, invalid: { view: "form", message: describeError(reason) } });
    }
  }

  function updateParameterJSON(text: string) {
    try {
      const values = jsonObject(text, "Fixed parameters");
      fixedParametersJSON(values);
      nextParameterId.current = Math.max(nextParameterId.current, ...parameters.rows.map(row => row.id));
      const rows = Object.entries(values).map(([name, value]) => {
        const existing = parameters.rows.find(row => row.name === name);
        const kind = typeof value === "number" && existing?.kind === "number" ? "number" : fixedParameterKind(value);
        return { id: existing?.id ?? ++nextParameterId.current, name, kind, text: fixedParameterText(value, kind) };
      });
      setParameters({ rows, text });
    } catch (reason) {
      setParameters({ ...parameters, text, invalid: { view: "json", message: describeError(reason) } });
    }
  }

  function addParameter() {
    const names = new Set(parameters.rows.map(row => row.name));
    let name = "parameter";
    for (let suffix = 2; names.has(name); suffix++) name = `parameter_${suffix}`;
    const id = Math.max(nextParameterId.current, ...parameters.rows.map(row => row.id)) + 1;
    nextParameterId.current = id;
    updateParameterRows([...parameters.rows, { id, name, kind: "number", text: "0" }]);
  }

  let dependencies: string[] | undefined;
  try { dependencies = strings(dependenciesText, "Dependencies"); }
  catch { /* The advanced field stays editable until it is valid again. */ }

  function updateDependencies(next: string[]) {
    setValidation("");
    setDependenciesText(JSON.stringify(next, null, 2));
  }

  function addDependency() {
    const path = dependencyPath;
    if (!path.trim() || !dependencies) return;
    if (!dependencies.includes(path)) updateDependencies([...dependencies, path]);
    setDependencyPath("");
  }

  function setOption(key: string, value: unknown) {
    setOptionsText((current) => {
      const next = parsedOptions(current);
      if (!next) return current;
      if (value === "" || value === undefined) delete next[key];
      else next[key] = value;
      return JSON.stringify(next, null, 2);
    });
  }

  function setControllerPartition(value: string) {
    const partition = value === "" ? undefined : Number(value);
    if (partition !== undefined && (!Number.isInteger(partition) || partition < 0 || partition > 2147483647)) return;
    if (!options || !controllerOptions) return;
    const next = { ...options };
    const controller = { ...controllerOptions };
    if (partition === undefined) delete controller.controller;
    else controller.controller = partition;
    if (Object.keys(controller).length) next.controller = controller;
    else delete next.controller;
    setOptionsText(JSON.stringify(next, null, 2));
  }

  function setControllerVersion(version: number) {
    if (!options || !controllerOptions || (version !== 1 && version !== 2)) return;
    const next: Record<string, unknown> = { ...controllerOptions, version };
    if (version === 2) delete next.controller;
    setOption("controller", next);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || discoveringEntry) return;
    const values = new FormData(event.currentTarget);
    const field = (key: string) => String(values.get(key) ?? "").trim();
    const validating = (event.nativeEvent as SubmitEvent).submitter?.getAttribute("value") === "validate";
    const path = field("path");
    setBusy(true);
    setError("");
    setValidation("");
    try {
      if (parameters.invalid) throw new Error(parameters.invalid.message);
      if (kind === "visual" && adapter === "mlir" && curvePending) {
        throw new Error("Apply or discard the measured Rabi response edits before submitting.");
      }
      if (dependencyPath.trim()) throw new Error("Add the pending dependency or clear its path before submitting.");
      const routine = {
        ...original?.routine,
        kind,
        source: field("source"),
        entry: field("entry"),
        options: jsonObject(optionsText, "Routine options"),
        dependencies: strings(dependenciesText, "Dependencies"),
      };
      if (adapter === "mlir") validateClassicalLookups(routine.options.classical_handlers);
      if (sdkSimulation) {
        const nestedStep = objectValue(routine.options.simulation).dt_ns;
        const step = sdkSimulation === "rust" ? routine.options.dt_ns ?? nestedStep : nestedStep;
        if (step != null && (typeof step !== "number" || !Number.isFinite(step) || step <= 0)) {
          throw new Error("The maximum integration step must be finite and positive.");
        }
      }
      if (kind === "visual" && !visualCompiler(routine.options.language)) throw new Error("Select a Pulse graph compiler adapter.");
      if (kind === "command") routine.command = strings(commandText, "Worker command");
      else delete routine.command;
      const recipe: RecipeDocument = {
        ...original,
        version: 1,
        name: field("name"),
        target: field("target"),
        backend: field("backend"),
        shots: Number(field("shots")),
        routine,
        parameters: jsonObject(parameters.text, "Fixed parameters"),
        axes: jsonArray(field("axes"), "Sweep axes") as RecipeDocument["axes"],
      };
      if (!routine.entry) delete recipe.routine.entry;
      if (field("calibration")) recipe.calibration = field("calibration");
      else delete recipe.calibration;
      if (validating) {
        const checked = await rpc<{ point_count: number }>("validate", { recipe });
        setValidation(`${checked.point_count} planned ${checked.point_count === 1 ? "point" : "points"}.`);
      } else {
        const saved = existing
          ? await rpc<Recipe>("write_recipe", { path, recipe, revision: existing.revision })
          : await rpc<Recipe>("create_recipe", { path, recipe });
        onSaved(saved);
      }
    } catch (reason) {
      setError(describeError(reason));
    } finally {
      setBusy(false);
    }
  }

  const sourceOptions = [...new Set([sourcePath, original?.routine.source, ...paths].filter((path): path is string => Boolean(path)))];
  const profilePaths = [...new Set(paths.filter(path => /\.json$/i.test(path) &&
    !/\.(?:lab|pulse|pulsemap)\.json$/i.test(path) && path !== "pulse-lab.json"))];
  const backendOptions = [...new Set(["simulator", ...hardware.map(name => "hardware:" + name), original?.backend].filter(Boolean))] as string[];
  const exampleAxis = '[{"name":"delay","unit":"ns","type":"integer","spacing":"values","values":[10,20]}]';
  return <Modal title={existing ? "Edit experiment" : "New experiment"} busy={busy} close={close}>
    <form className="space-y-3 p-4" onSubmit={submit} onChange={() => setValidation("")}>
      <fieldset className="grid grid-cols-1 gap-3 sm:grid-cols-2" disabled={busy}>
        <Field label="Experiment name">
          <input className={control} name="name" required defaultValue={original?.name ?? sourcePath.split("/").pop()?.replace(/\.[^./]+$/, "")} autoFocus />
        </Field>
        <Field label="Recipe path">
          <input className={control} name="path" required readOnly={Boolean(existing)} defaultValue={existing?.path ?? nextRecipePath(sourcePath, recipes)} />
        </Field>
        <Field label="Routine source">
          <select className={control} name="source" required value={source} onChange={event => {
            const path = event.target.value;
            setSource(path);
            if (!existing && !adapterEdited.current) setKind(routineKind(path));
          }}>
            <option value="" disabled>Choose a source file</option>
            {sourceOptions.map(path => <option key={path} value={path}>{path}</option>)}
          </select>
        </Field>
        <Field label="Routine adapter">
          <select className={control} name="kind" value={kind} onChange={event => {
            adapterEdited.current = true;
            setCurvePending(false);
            setKind(event.target.value as RoutineKind);
          }}>
            {routineKinds.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
          </select>
        </Field>
        {kind === "visual" ? (
          <Field label="Pulse graph compiler adapter">
            <select className={control} name="visualLanguage" required value={visualLanguage} disabled={!options}
              onChange={event => { setCurvePending(false); setOption("language", event.target.value); }}>
              <option value="" disabled>Choose an adapter</option>
              <option value="mlir">Pulse MLIR · C ABI</option>
              <option value="rust">Rust</option>
              <option value="python">Python</option>
            </select>
          </Field>
        ) : (
          <Field label="Entry point">
            <input className={control} name="entry" required value={entry} onChange={event => {
              entryEdited.current = true;
              setEntry(event.target.value);
              setDiscoveringEntry(false);
              setEntryNotice("");
            }} />
            {(discoveringEntry || entryNotice) && <span role="status" className="text-[11px]">
              {discoveringEntry ? "Looking for the source entry point…" : entryNotice}
            </span>}
          </Field>
        )}
        <Field label="Target">
          <input className={control} name="target" required defaultValue={original?.target ?? ""} placeholder="Project target identifier" />
        </Field>
        {canSetSystem && <Field label="System file">
          <input className={control} list={profileList} value={systemFile} disabled={!options}
            onChange={event => setOption("system_file", event.target.value)}
            placeholder="targets/device.system.json" autoComplete="off" spellCheck={false} />
        </Field>}
        {adapter === "rust" && <Field label="Rust target JSON">
          <input className={control} list={profileList} value={targetJSON} disabled={!options}
            onChange={event => setOption("target_json", event.target.value)}
            placeholder="targets/device.target.json" autoComplete="off" spellCheck={false} />
        </Field>}
        {canSetProfile && <Field label="Target profile">
          <input className={control} list={profileList} value={targetProfile} disabled={!options}
            onChange={event => setOption("target_profile", event.target.value)}
            placeholder="targets/device.system.json" autoComplete="off" spellCheck={false} />
        </Field>}
        {canSetProfile && kind === "visual" && <Field label="Pulse clock (GHz)">
          <input className={control} type="number" step="any" min="0.000001" max="1000" value={pulseClock} disabled={!options}
            onChange={event => setOption("clock_ghz", event.target.value === "" ? "" : event.target.valueAsNumber)} placeholder="2" />
        </Field>}
        {canSetProfile && options?.concrete !== true && <Field label="Scheduling policy">
          <select className={control} value={typeof options?.schedule === "string" ? options.schedule : "asap"} disabled={!options}
            onChange={event => setOption("schedule", event.target.value)}>
            <option value="asap">Earliest start (ASAP)</option>
            <option value="alap">Latest start (ALAP)</option>
            <option value="rcp">Critical path</option>
            <option value="alap_rcp">Latest start, critical path</option>
          </select>
        </Field>}
        {(canSetSystem || canSetProfile) && <datalist id={profileList}>
          {profilePaths.map(path => <option key={path} value={path} />)}
        </datalist>}
        {adapter === "rust" && systemFile && targetJSON && <p className="text-xs text-[var(--muted)] sm:col-span-2">Rust uses the system file when both paths are set.</p>}
        {adapter === "python" && systemFile && Boolean(options?.system_factory) && <p className="text-xs text-[var(--muted)] sm:col-span-2">Remove the system factory from Routine options to use a system file with Python.</p>}
        {canSetSystem && !options && <p className="text-xs text-[var(--muted)] sm:col-span-2">Fix the Routine options JSON to edit the profile paths.</p>}
        <Field label="Backend">
          <select className={control} name="backend" defaultValue={original?.backend ?? "simulator"}>
            {backendOptions.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </Field>
        <Field label="Shots per point">
          <input className={control} name="shots" type="number" min={browserRuntime && adapter === "mlir" ? 0 : 1}
            max={1000000} required defaultValue={original?.shots ?? 1} />
        </Field>
        {kind === "command" && <Field label="Worker command (JSON array)" className="sm:col-span-2">
          <textarea className={control + " font-mono"} name="command" rows={2} required
            value={commandText} onChange={event => setCommandText(event.target.value)} placeholder='["./worker","{source}"]' />
        </Field>}
      </fieldset>
      {kind === "visual" && adapter === "mlir" &&
        <MeasuredDriveFields value={options?.area_drives} sourceText={source === sourcePath ? sourceText : ""}
          disabled={busy || !options} onChange={value => setOption("area_drives", value)} onPending={setCurvePending} />}
      {canCaptureDensity && options && <SimulationFields options={options} busy={busy} sdk={sdkSimulation}
        onChange={next => setOptionsText(JSON.stringify(next, null, 2))} />}
      {adapter === "mlir" && options && <ClassicalHandlerFields options={options} change={setOption} busy={busy} />}
      {sdkSimulation && options &&
        <fieldset disabled={busy} className="min-w-0 space-y-1.5 rounded-md border border-[var(--border)] p-3">
          <legend className="px-1 text-xs font-semibold">Simulator readout</legend>
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={objectValue(options.simulation).iq === true} onChange={event => {
              const simulation = { ...objectValue(options.simulation) };
              if (event.target.checked) simulation.iq = true;
              else delete simulation.iq;
              setOption("simulation", Object.keys(simulation).length ? simulation : undefined);
            }} />
            Record simulated I/Q samples
          </label>
          <p className="text-xs text-[var(--muted)]">{adapter === "rust"
            ? "Use a captured quantum system with a calibrated dispersive readout and ideal level assignment."
            : "The Python SDK uses the selected system’s calibrated readout model."}</p>
        </fieldset>}
      {adapter === "mlir" && options && <SimulationTerms options={options} change={setOption} disabled={busy} />}
      <ParameterFields draft={parameters} busy={busy} add={addParameter}
        update={replacement => updateParameterRows(parameters.rows.map(row => row.id === replacement.id ? replacement : row))}
        remove={id => updateParameterRows(parameters.rows.filter(row => row.id !== id))} />
      <fieldset disabled={busy || !dependencies} className="min-w-0 space-y-2 rounded-md border border-[var(--border)] p-3">
        <legend className="px-1 text-xs font-semibold">Dependencies</legend>
        {dependencies && dependencies.length > 0 && <ul className="space-y-1 text-xs">
          {dependencies.map((path, index) => <li className="flex min-w-0 flex-wrap items-center justify-between gap-2" key={`${index}:${path}`}>
            <code className="min-w-0 break-all">{path}</code>
            <button type="button" aria-label={`Remove dependency ${path}`} className={secondary}
              onClick={() => updateDependencies(dependencies.filter((_, item) => item !== index))}>Remove</button>
          </li>)}
        </ul>}
        {!dependencies && <p role="status" className="text-xs text-[var(--danger)]">Fix the Dependencies JSON array to edit the file list.</p>}
        <div className="grid grid-cols-1 items-end gap-2 sm:grid-cols-[minmax(0,1fr)_auto]">
          <Field label="Dependency path">
            <input className={control} list={dependencyFiles} value={dependencyPath} placeholder="Choose a file or enter a project-relative path"
              autoComplete="off" spellCheck={false} onChange={event => setDependencyPath(event.target.value)}
              onKeyDown={event => { if (event.key === "Enter") { event.preventDefault(); addDependency(); } }} />
            <datalist id={dependencyFiles}>
              {sourceOptions.filter(path => path !== source && !dependencies?.includes(path)).map(path => <option key={path} value={path} />)}
            </datalist>
          </Field>
          <button type="button" className={secondary} disabled={!dependencyPath.trim()} onClick={addDependency}>Add dependency</button>
        </div>
      </fieldset>
      <details open={advanced} onToggle={event => setAdvanced(event.currentTarget.open)} className="rounded-md border border-[var(--border)]">
        <summary className="cursor-pointer px-3 py-2 text-xs font-semibold">Bindings, sweep axes, and adapter options</summary>
        <fieldset disabled={busy} className="grid grid-cols-1 gap-3 border-t border-[var(--border)] p-3 sm:grid-cols-2">
          <Field label="Fixed parameters (JSON object)">
            <textarea className={control + " font-mono"} name="parameters" rows={3}
              value={parameters.text} onChange={event => updateParameterJSON(event.target.value)} disabled={parameters.invalid?.view === "form"} />
          </Field>
          <Field label="Routine options (JSON object)">
            <textarea className={control + " font-mono"} name="options" rows={3}
              value={optionsText} onChange={event => setOptionsText(event.target.value)}
              placeholder='{"target_json":"targets/device.json"}' />
          </Field>
          {(kind === "mlir" || (kind === "native" && !source.endsWith(".json"))) && (
            <label className="flex min-w-0 items-center gap-2 self-start text-xs text-[var(--muted)]">
              <input type="checkbox" checked={options?.concrete === true} disabled={!options}
                onChange={event => setOption("concrete", event.target.checked || undefined)} />
              Concrete scheduled input
            </label>
          )}
          {kind === "mlir" && options?.concrete !== true && <label className="flex min-w-0 items-center gap-2 self-start text-xs text-[var(--muted)]">
            <input type="checkbox" checked={options?.place_qudits === false} disabled={!options}
              onChange={event => setOption("place_qudits", event.target.checked ? false : undefined)} />
            Use carrier IDs already allocated in MLIR
          </label>}
          {kind !== "command" && <label className="flex min-w-0 items-center gap-2 self-start text-xs text-[var(--muted)]">
            <input type="checkbox" checked={options?.controller_export !== false} disabled={!options}
              onChange={event => setOption("controller_export", event.target.checked ? undefined : false)} />
            Export controller program
          </label>}
          {kind !== "command" && <Field label="Controller format">
            <select className={control} value={controllerVersion} disabled={controllerDisabled}
              onChange={event => setControllerVersion(Number(event.target.value))}>
              <option value={1}>v1 · Expanded events</option>
              <option value={2}>v2 · Compact loops</option>
            </select>
          </Field>}
          {kind !== "command" && <div className="min-w-0">
            <Field label="Controller partition">
              <input className={control} type="number" min={0} max={2147483647} step={1}
                aria-describedby={controllerHelp} value={typeof controllerPartition === "number" ? controllerPartition : ""}
                placeholder="Automatic" disabled={controllerDisabled || controllerVersion === 2}
                onChange={event => setControllerPartition(event.target.value)} />
            </Field>
            <p id={controllerHelp} className="mt-1 text-[11px] text-[var(--muted)]">{controllerVersion === 2
              ? "Format v2 requires one controller on the program clock without line delays."
              : "Zero-based ID for the controller v1 export."}</p>
          </div>}
          <Field label="Dependencies (JSON array)">
            <textarea className={control + " font-mono"} name="dependencies" rows={2}
              value={dependenciesText} onChange={event => setDependenciesText(event.target.value)} />
          </Field>
          <Field label="Calibration revision">
            <input className={control} name="calibration" defaultValue={original?.calibration ?? ""} />
          </Field>
          <Field label="Sweep axes (JSON array)" className="sm:col-span-2">
            <textarea className={control + " font-mono"} name="axes" rows={4} defaultValue={JSON.stringify(original?.axes ?? [], null, 2)} />
            <span className="text-[11px] leading-relaxed">Example typed axis: <code className="break-all">{exampleAxis}</code></span>
          </Field>
        </fieldset>
      </details>
      {error && <p role="alert" className="text-xs text-[var(--danger)]">{error}</p>}
      <p role="status" className="text-xs text-[var(--accent)]">{validation}</p>
      <div className="flex flex-wrap gap-2">
        <button type="submit" value="save" className={primary} disabled={busy || discoveringEntry}>{existing ? "Save experiment" : "Create experiment"}</button>
        <button type="submit" value="validate" className={secondary} disabled={busy || discoveringEntry}>Validate recipe</button>
      </div>
    </form>
  </Modal>;
}
