// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { history, recordChange } from "../../design/history";
import { rpc } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import type { Workspace } from "../../pulse/Workspace";
import LearnButton from "../common/LearnButton";
import Panel from "../common/Panel";
import { formatValue, record, requestedControllerPartition, scalar, sharedOutput } from "../controller/recordedTypes";
import type { RecipeFile } from "../sweeps/sweepData";
import ControlWiringCanvas from "./ControlWiringCanvas";
import { useControlDraft, type ControlDraft } from "./ControlDraft";
import type { WiringSelection } from "./controlWiring";
import { dacBadge, dacGridNs, formatDelayNs } from "./partCatalog";
import {
  Field, LinesEditor, MeasurementsEditor, PartsEditor, WiresEditor,
  controlButton, controlInput, controlMuted, controlPrimary,
} from "./ControlCompositionFields";
import {
  blankComposition, compositionExtension, createPart, defaultCompositionPath, disconnectPart, exampleComposition,
  lineLabels, nextId, parseComposition, renamePart, sharedReadoutExample, starterCompositionPath,
  type Composition, type CompositionPreview, type PartKind,
} from "./controlComposition";

type TextFile = { path: string; text: string; revision: string };
type Sheet = "parts" | "lines" | "wires" | "measurements";
type PreviewState = { scope: string; attachedScope?: string; contents: string; value: CompositionPreview };
type DiscardPrompt = { message: string; run: () => void };

const sheets: [Sheet, string][] = [
  ["parts", "Parts"], ["lines", "Analog lines"], ["wires", "Feedback wires"], ["measurements", "Measured delays"],
];
const blankContents = JSON.stringify(blankComposition());
const simulatedStarters = new Set(["transmons", "neutral-atoms", "cat-qubits"]);

let historySerial = 0;

function isCompositionPath(path: string) {
  return path.endsWith(compositionExtension) && !path.startsWith("/");
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

function recipeScope(experiment: RecipeFile | null) {
  return experiment ? JSON.stringify([experiment.path, experiment.revision]) : "";
}

async function readComposition(path: string): Promise<ControlDraft> {
  const opened = await rpc<TextFile>("read_file", { path });
  const document = parseComposition(opened.text);
  return { document, path: opened.path, saved: {
    path: opened.path, revision: opened.revision, contents: JSON.stringify(document),
  } };
}

function ConnectionRow({ label, chain }: { label: string; chain: string[] }) {
  return <li className="grid min-w-0 gap-1 rounded-md border border-[var(--pl-line)] p-2 sm:grid-cols-[minmax(0,8rem)_minmax(0,1fr)]">
    <span className="break-words text-xs font-semibold">{label}</span>
    <ol className="flex min-w-0 flex-wrap items-center gap-1.5" aria-label={label}>
      {chain.map((node, index) => <li key={`${node}:${index}`} className="flex min-w-0 items-center gap-1.5 text-xs">
        {index > 0 && <span aria-hidden="true" className="text-[var(--pl-accent-fg)]">→</span>}
        <span className="min-w-0 break-all rounded border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2 py-1 font-mono">{node}</span>
      </li>)}
    </ol>
  </li>;
}

function Connections({ document, quditLabels }: { document: Composition; quditLabels?: Record<number, string> }) {
  if (!document.lines.length && !document.wires.length) return null;
  return <ul aria-label="Signal paths" className="grid min-w-0 gap-2">
    {document.lines.map(line => {
      const endpoint = line.carrier === null ? "Choose qudit" : quditLabels?.[line.carrier] ?? `Qudit ${line.carrier}`;
      const terminal = line.terminal || (line.kind === "return" ? "Choose input" : "Choose output");
      const chain = line.kind === "return" ? [endpoint, ...line.stages, terminal] : [terminal, ...line.stages, endpoint];
      return <ConnectionRow key={`line:${line.id}`} label={`${lineLabels[line.kind]} · ${line.id}`} chain={chain} />;
    })}
    {document.wires.map(wire => <ConnectionRow key={`wire:${wire.id}`} label={`Feedback · ${wire.id}`}
      chain={[wire.source || "Choose source", ...(wire.via ? [wire.via] : []), wire.target || "Choose target"]} />)}
  </ul>;
}

function RackControllers({ controllers, experiment }: { controllers: unknown[]; experiment: RecipeFile | null }) {
  const options = experiment?.recipe.routine.options;
  const requested = requestedControllerPartition(options);
  let selection = requested === undefined ? "Automatic" : `Controller ${requested}`;
  if (options?.controller_export === false) selection = "Disabled";
  else if (record(options?.controller).version === 2) selection = "v2 · Single controller required";
  return <div className="space-y-2 border-y border-[var(--pl-line)] py-2">
    <ul aria-label="Controller sample rates" className="grid max-w-2xl gap-x-4 gap-y-1 sm:grid-cols-2">
      {controllers.map((value, index) => {
        const controller = record(value);
        const model = typeof controller.model === "string" ? controller.model.trim() : "";
        const rate = scalar(controller.sample_rate_ghz ?? controller.clock_ghz);
        return <li className="flex min-w-0 flex-wrap items-baseline gap-x-2 text-xs" key={index}>
          <span className="min-w-0 break-words">Controller {index}{model && ` · ${model}`}</span>
          <span className="shrink-0 font-mono text-[var(--pl-fg-muted)]">
            {rate === undefined ? "Unreported" : `${formatValue(rate)} GSa/s`}
          </span>
        </li>;
      })}
    </ul>
    {experiment && <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-xs">
      <dl className="flex flex-wrap gap-x-2">
        <dt className="text-[var(--pl-fg-muted)]">Controller export</dt>
        <dd>{selection}</dd>
      </dl>
      <Link className="text-[var(--pl-accent-fg)] underline underline-offset-2" to={{
        pathname: "/", search: new URLSearchParams({ recipe: experiment.path, edit: "experiment" }).toString(),
      }}>Edit in Compiler</Link>
    </div>}
  </div>;
}

function DerivedOutputs({ controllers, role }: { controllers: unknown[]; role: "drive" | "readout" }) {
  const outputs = controllers.flatMap((value, controller) => {
    const lines = record(value)[`${role}_lines`];
    if (!Array.isArray(lines)) return [];
    return lines.flatMap((value, index) => {
      const line = record(value);
      const output = sharedOutput(line);
      if (!output) return [];
      const fallback = role === "drive" ? "Drive line" : "Readout line";
      const name = typeof line.name === "string" && line.name.trim() ? line.name.trim() : `${fallback} ${index}`;
      const returned = line.return_delay_ns;
      const delays = role === "readout" ? output.qudits.flatMap(qudit => {
        const ns = scalar(returned) ?? scalar(record(returned)[qudit]);
        return ns === undefined ? [] : [`q${qudit} · ${ns} ns`];
      }) : [];
      return [{ ...output, controller, index, name, delays }];
    });
  });
  if (!outputs.length) return null;
  return <div className="space-y-1 border-y border-[var(--pl-line)] py-2 text-xs">
    <h4 className="font-semibold">Shared {role} outputs</h4>
    <ul aria-label={`Derived shared ${role} outputs`} className="space-y-1">
      {outputs.map(output => <li className="flex min-w-0 flex-wrap items-baseline gap-x-3" key={`${output.controller}:${output.index}`}>
        <span className="min-w-0 break-words">Controller {output.controller} · {output.name}</span>
        <span className="min-w-0 break-words font-mono">{output.qudits.map(qudit => `q${qudit}`).join(", ")}</span>
        <span className="text-[var(--pl-fg-muted)]">Up to {output.toneCapacity} {output.toneCapacity === 1 ? "tone" : "tones"} at once</span>
        {output.delays.length > 0 && <span className="basis-full text-[var(--pl-fg-muted)]">Return delays · {output.delays.join(", ")}</span>}
      </li>)}
    </ul>
  </div>;
}

type SummaryCard = { label: string; value: string; detail?: string };

function plural(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

function summaryCards(preview: CompositionPreview, document: Composition): SummaryCard[] {
  const controllers = preview.control_system.controllers?.length;
  const reference = preview.control_system.reference_clock_ghz;
  const lineKinds = (Object.keys(lineLabels) as Array<keyof typeof lineLabels>).flatMap(kind => {
    const count = document.lines.filter(line => line.kind === kind).length;
    return count ? [`${count} ${lineLabels[kind].toLowerCase()}`] : [];
  });
  const dacs = document.parts.filter(part => part.kind === "DAC");
  const grids = [...new Set(dacs.map(part => dacBadge(part.fields)))];
  const steps = [...new Set(dacs.flatMap(part => dacGridNs(part.fields) ?? []))];
  const measured = document.measurements.flatMap(item => typeof item.ns === "number" && Number.isFinite(item.ns) ? [item.ns] : []);
  return [
    { label: "Controllers", value: controllers === undefined ? "—" : String(controllers) },
    { label: "Analog lines", value: String(document.lines.length), detail: lineKinds.join(" · ") || undefined },
    { label: "Reference clock", value: reference === undefined ? "—" : `${reference} GHz`,
      detail: preview.device ? `Device clock ${preview.device.clock_ghz} GHz` : undefined },
    { label: "Sample rate / grid", value: grids.length === 1 ? grids[0] : grids.length ? plural(grids.length, "DAC setting") : "—",
      detail: steps.length ? `Grid step ${steps.map(step => `${step} ns`).join(", ")}` : undefined },
    { label: "Measured delays", value: measured.length ? measured.map(formatDelayNs).join(", ") : "None",
      detail: document.measurements.length ? `${measured.length} of ${document.measurements.length} recorded` : undefined },
  ];
}

function DerivedSystem({ preview, document, experiment }: {
  preview: CompositionPreview; document: Composition; experiment: RecipeFile | null;
}) {
  const [copyStatus, setCopyStatus] = useState("");
  const controllers = preview.control_system.controllers;
  const device = preview.device;
  return <div className="min-w-0 space-y-3 rounded-md border border-[var(--pl-line)] bg-[var(--pl-surface-2)] p-3">
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <h3 className="text-xs font-semibold">Derived control system</h3>
      <div className="flex flex-wrap items-center gap-2">
        {device && <p className={controlMuted}>{device.name} · {device.clock_ghz} GHz</p>}
        <LearnButton topic="pulse_lab_control_clock_grid" compact />
      </div>
    </div>
    <dl className="control-summary" aria-label="Derived system summary">
      {summaryCards(preview, document).map(card => <div key={card.label} className="control-summary__card">
        <dt>{card.label}</dt>
        <dd>{card.value}{card.detail && <span className="control-summary__detail">{card.detail}</span>}</dd>
      </div>)}
    </dl>
    {!document.wires.length && <p className={controlMuted}>
      Feedback wires: 0. The timing derivation includes local readout and classification delays.
    </p>}
    {controllers && controllers.length > 1 && <RackControllers controllers={controllers} experiment={experiment} />}
    {controllers && <>
      <DerivedOutputs controllers={controllers} role="drive" />
      <DerivedOutputs controllers={controllers} role="readout" />
    </>}
    <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs" aria-label="Timing derivation">{preview.explanation}</pre>
    <details className="space-y-2">
      <summary className="cursor-pointer text-xs font-medium">Wiring graph and control system JSON</summary>
      <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words text-xs" aria-label="Wiring graph">{preview.graph}</pre>
      <pre className="max-h-72 overflow-auto text-xs" aria-label="Control system JSON">{JSON.stringify(preview.control_system, null, 2)}</pre>
    </details>
    {preview.mlir && <details className="space-y-2">
      <summary className="cursor-pointer text-xs font-medium">{browserRuntime ? "Checked Pulse MLIR" : "Pulse MLIR"}</summary>
      {navigator.clipboard && <div className="flex items-center gap-2">
        <button type="button" className={controlButton} onClick={() => {
          void navigator.clipboard.writeText(preview.mlir ?? "").then(() => setCopyStatus("Copied Pulse MLIR."),
            cause => setCopyStatus(errorText(cause)));
        }}>Copy Pulse MLIR</button>
        {copyStatus && <p className={controlMuted} role="status">{copyStatus}</p>}
      </div>}
      <pre tabIndex={0} className="max-h-80 overflow-auto text-xs" aria-label="Pulse MLIR">{preview.mlir}</pre>
    </details>}
  </div>;
}

export default function ControlComposer({ workspace, experiment, experimentPending = false, onAttached, deviceCarriers, quditLabels, starter, attachmentHint }: {
  workspace: Workspace; experiment: RecipeFile | null; experimentPending?: boolean; onAttached?: () => void;
  deviceCarriers?: number[]; quditLabels?: Record<number, string>; starter?: string; attachmentHint?: ReactNode;
}) {
  const [{ document, path, preset, saved, starterDismissed }, setDraft] = useControlDraft();
  const historyPrefix = `electronics:${JSON.stringify(workspace.root)}:`;
  const [sheet, setSheet] = useState<Sheet>("parts");
  const [selection, setSelection] = useState<WiringSelection>();
  const [focusToken, setFocusToken] = useState(0);
  const editors = useRef<HTMLDivElement>(null);
  const derivedSystem = useRef<HTMLElement>(null);
  const [files, setFiles] = useState<string[]>();
  const [chosen, setChosen] = useState(saved?.path ?? "");
  const [pending, setPending] = useState<"load" | "import" | "save" | "preview" | "attach">();
  const working = useRef(false);
  const mounted = useRef(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [filesError, setFilesError] = useState("");
  const [starterError, setStarterError] = useState("");
  const starterInteracted = useRef(false);
  const [preview, setPreview] = useState<PreviewState>();
  const [documentVersion, setDocumentVersion] = useState(0);
  const [discard, setDiscard] = useState<DiscardPrompt>();
  const discardReturn = useRef<HTMLElement | null>(null);
  const keepEditing = useRef<HTMLButtonElement>(null);
  const discardTitle = useId();
  const attachmentHelp = useId();
  const options = experiment?.recipe.routine.options;
  const attached = typeof options?.control_composition === "string" ? options.control_composition : "";
  const kind = experiment?.recipe.routine.kind;
  const adapter = kind === "visual" ? options?.language : kind;
  const browserBackend = experiment?.recipe.backend ?? "simulator";
  const eligible = browserRuntime
    ? browserBackend === "simulator" && !options?.concrete &&
      (kind === "mlir" || (kind === "visual" && adapter === "mlir" && options?.place_qudits !== false))
    : adapter === "python" && options?.mode !== "protocol";
  const contents = JSON.stringify(document);
  const destination = path.trim();
  const isSaved = saved?.path === destination && saved.contents === contents;
  const canAttach = eligible && attached !== destination;
  const editsAttached = Boolean(attached) && destination === attached;
  const dirty = saved ? !isSaved :
    path !== (preset?.path ?? defaultCompositionPath) || contents !== (preset?.contents ?? blankContents);
  const canPreload = Boolean(starter && simulatedStarters.has(starter)) &&
    !dirty && !starterDismissed && !saved && !preset && !chosen && !attached;
  const hasStarterFile = files?.includes(starterCompositionPath);
  const preloadReady = canPreload && !experimentPending && hasStarterFile;
  const scope = recipeScope(eligible ? experiment : null);
  const previewForDevice = preview?.scope === scope || preview?.attachedScope === scope ? preview : undefined;
  const result = previewForDevice?.contents === contents ? previewForDevice.value : undefined;
  const carriers = previewForDevice?.value.device?.carriers ?? deviceCarriers ?? [];

  useEffect(() => {
    mounted.current = true;
    let active = true;
    rpc<Array<{ path: string }>>("list_files").then(entries => {
      if (active) setFiles(entries.map(entry => entry.path).filter(isCompositionPath).sort());
    }).catch(cause => {
      if (active) setFilesError(errorText(cause));
    });
    return () => {
      active = false;
      mounted.current = false;
    };
  }, [workspace.root]);

  useEffect(() => {
    if (!preloadReady || starterInteracted.current) return;
    let active = true;
    void readComposition(starterCompositionPath).then(next => {
      if (!active || starterInteracted.current || working.current) return;
      setDraft(next);
      setChosen(next.path);
      setDocumentVersion(version => version + 1);
    }).catch(cause => {
      if (active && !starterInteracted.current) setStarterError(errorText(cause));
    });
    return () => { active = false; };
  }, [preloadReady, setDraft]);

  useEffect(() => {
    if (focusToken) editors.current?.focus({ preventScroll: true });
  }, [focusToken]);

  useEffect(() => {
    if (discard) keepEditing.current?.focus({ preventScroll: true });
  }, [discard]);

  function clearFeedback() {
    setDiscard(undefined);
    setError("");
    setNotice("");
  }

  function change(label: string, next: Composition, key = `${historyPrefix}${++historySerial}`) {
    starterInteracted.current = true;
    recordChange(label, document, next, value => {
      setDraft(current => ({ ...current, document: value, starterDismissed: true }));
      clearFeedback();
    }, key);
  }

  function replaceDraft(next: ControlDraft) {
    starterInteracted.current = true;
    history.clear(historyPrefix);
    setDraft({ ...next, starterDismissed: true });
    clearFeedback();
  }

  async function work(action: NonNullable<typeof pending>, operation: () => Promise<void>) {
    if (working.current) return;
    working.current = true;
    setPending(action);
    setError("");
    setNotice("");
    try {
      await operation();
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      working.current = false;
      setPending(undefined);
    }
  }

  function confirmDiscard(message: string, run: () => void) {
    if (!dirty) {
      run();
      return;
    }
    const active = window.document.activeElement;
    discardReturn.current = active instanceof HTMLElement && active !== window.document.body ? active : null;
    setDiscard({ message, run });
  }

  function closeDiscard(proceed: boolean) {
    const prompt = discard;
    setDiscard(undefined);
    if (proceed) prompt?.run();
    const target = discardReturn.current;
    discardReturn.current = null;
    if (target?.isConnected) target.focus({ preventScroll: true });
  }

  function discardKey(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    closeDiscard(false);
  }

  function open(file: string) {
    if (file) confirmDiscard(`Open ${file}? Unsaved changes to this draft will be lost.`, () => load(file));
  }

  function load(file: string) {
    dismissStarter();
    void work("load", async () => {
      const next = await readComposition(file);
      if (!mounted.current) return;
      replaceDraft(next);
      setChosen(next.path);
      setPreview(undefined);
      setSheet("parts");
      setSelection(undefined);
      setDocumentVersion(version => version + 1);
      setNotice(`Opened ${next.path}.`);
    });
  }

  function dismissStarter() {
    starterInteracted.current = true;
    setDraft(current => current.starterDismissed ? current : { ...current, starterDismissed: true });
  }

  function importComposition(file: File) {
    confirmDiscard(`Import ${file.name}? Unsaved changes to this draft will be lost.`, () => readImport(file));
  }

  function readImport(file: File) {
    dismissStarter();
    void work("import", async () => {
      if (file.size > 2 * 1024 * 1024) throw new Error("Choose an electronics file of at most 2 MiB.");
      const next = parseComposition(new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()));
      if (!mounted.current) return;
      replaceDraft({ document: next,
        path: file.name.endsWith(compositionExtension) ? "devices/" + file.name : defaultCompositionPath,
      });
      setChosen("");
      setPreview(undefined);
      setSheet("parts");
      setSelection(undefined);
      setDocumentVersion(version => version + 1);
      setNotice("Imported as a draft.");
    });
  }

  function askToLoadExample(shared = false) {
    const name = shared ? "shared readout" : "single-qudit feedback";
    confirmDiscard(`Load the ${name} example? Unsaved changes to this draft will be lost.`, () => loadExample(shared));
  }

  function loadExample(shared: boolean) {
    const first = carriers[0] ?? 0;
    const second = carriers[1] ?? (first === 0 ? 1 : 0);
    const sample = shared ? sharedReadoutExample(first, second) : exampleComposition();
    if (!shared && first !== 0) sample.lines = sample.lines.map(line => ({ ...line, carrier: first }));
    const stem = shared ? "devices/shared-readout" : "devices/one-carrier-feedback";
    let samplePath = stem + compositionExtension;
    for (let suffix = 2; listed.includes(samplePath); suffix += 1) samplePath = `${stem}-${suffix}${compositionExtension}`;
    replaceDraft({ document: sample, path: samplePath, preset: { path: samplePath, contents: JSON.stringify(sample) } });
    setChosen("");
    setPreview(undefined);
    setSheet("parts");
    setSelection(undefined);
    setDocumentVersion(version => version + 1);
  }

  function startBlank() {
    confirmDiscard("Start a blank composition? Unsaved changes to this draft will be lost.", resetBlank);
  }

  function resetBlank() {
    replaceDraft({ document: blankComposition(), path: defaultCompositionPath });
    setChosen("");
    setPreview(undefined);
    setSheet("parts");
    setSelection(undefined);
    setDocumentVersion(version => version + 1);
  }

  function save() {
    dismissStarter();
    void work("save", async () => {
      if (!isCompositionPath(destination)) throw new Error("Save to a project-relative path ending in .electronics.json.");
      if (eligible && experiment && editsAttached) {
        try {
          await rpc<CompositionPreview>("preview_control_composition", { document, recipe_path: experiment.path });
        } catch (cause) {
          throw new Error(`The attached composition could not be updated. ${errorText(cause)} Use a new composition path to save this draft.`);
        }
      }
      const text = JSON.stringify(document, null, 2) + "\n";
      const existing = saved?.path === destination ? saved.revision : undefined;
      const written = await rpc<TextFile>(existing ? "write_file" : "create_file", {
        path: destination, text, ...(existing ? { revision: existing } : {}),
      });
      setDraft(current => current.path === path && current.saved === saved ? {
        ...current, path: written.path, preset: undefined, saved: { path: written.path, revision: written.revision, contents },
      } : current);
      setChosen(written.path);
      setFiles(current => [...new Set([...(current ?? []), written.path])].sort());
      setNotice(`Saved ${written.path}.`);
    });
  }

  function validate() {
    void work("preview", async () => {
      setPreview(undefined);
      const value = await rpc<CompositionPreview>("preview_control_composition", {
        document, ...(eligible && experiment ? { recipe_path: experiment.path } : {}),
      });
      setPreview({ scope, contents, value });
      setNotice("Derived the control system for this composition.");
    });
  }

  function attach() {
    if (!eligible || !experiment || !isSaved) return;
    void work("attach", async () => {
      const updated = await rpc<RecipeFile>("attach_control_composition", {
        path: experiment.path, revision: experiment.revision, composition: destination, composition_revision: saved?.revision,
      });
      setPreview(current => current?.scope === scope && current.contents === contents
        ? { ...current, attachedScope: recipeScope(updated) } : current);
      setNotice(`Attached to ${experiment.recipe.name}.`);
      onAttached?.();
    });
  }

  function checkId(value: string, entries: Array<{ id: string }>) {
    if (!value || /[\p{C}]/u.test(value)) {
      setError("Enter a nonempty ID using printable characters.");
      return false;
    }
    if (entries.some(item => item.id === value)) {
      setError(`The ID ${value} is already in use.`);
      return false;
    }
    return true;
  }

  function addPart(kind: PartKind) {
    const id = nextId(kind.replace(/([a-z])([A-Z])/g, "$1-$2").toLowerCase(), document);
    change(`add ${kind} ${id}`, { ...document, parts: [...document.parts, createPart(kind, id)] });
    choose({ kind: "parts", id });
    return id;
  }

  function removePart(id: string) {
    change(`remove ${id}`, disconnectPart(document, id));
    if (selection?.kind === "parts" && selection.id === id) setSelection(undefined);
  }

  function connected(next: Composition, selected: WiringSelection) {
    const line = selected.kind === "lines" ? next.lines.find(item => item.id === selected.id) : undefined;
    change(line ? `connect ${line.kind} line` : selected.kind === "parts" ? "connect component reference" : "connect feedback wire", next);
    choose(selected);
  }

  function choose(next: WiringSelection, focus = false) {
    setSheet(next.kind);
    setSelection(next.id ? next : undefined);
    if (focus) setFocusToken(token => token + 1);
  }

  const listed = [...new Set([...(files ?? []), ...(attached ? [attached] : [])])].sort();
  return <Panel title="Control electronics" actions={<div className="flex flex-wrap gap-2">
    <LearnButton topic="pulse_lab_control" compact />
    <LearnButton topic="pulse_lab_wire_ports" compact />
  </div>}>
    <fieldset className="min-w-0 space-y-4" disabled={Boolean(pending)}>
      {!experimentPending && experiment && <p className={`${controlMuted} break-words`}>
        {attached ? <>Experiment wiring · <code>{attached}</code></> : "This experiment uses its target profile’s wiring."}
        {document.parts.length > 0 && destination !== attached && <> Editing a separate composition · <code>{destination}</code></>}
      </p>}
      {canPreload && !filesError && (starterError
        ? <p role="alert" className={controlMuted}>Could not load starter wiring. {starterError}</p>
        : hasStarterFile === false
          ? <p className={controlMuted}>No saved starter wiring is available in this workspace.</p>
          : <p role="status" className={controlMuted}>Loading starter wiring…</p>)}
      <div className="grid min-w-0 items-end gap-2 sm:grid-cols-[minmax(0,1fr)_auto]">
        <Field label="Saved composition">
          <select className={controlInput} value={chosen} onChange={event => {
            dismissStarter();
            setChosen(event.target.value);
          }}>
            <option value="">Choose an electronics file</option>
            {listed.map(file => <option value={file} key={file}>{file}{attached === file ? " (attached)" : ""}</option>)}
          </select>
        </Field>
        <button type="button" className={controlButton} disabled={!chosen} onClick={() => open(chosen)}>Open composition</button>
      </div>
      {filesError && <p className="text-xs text-[var(--pl-danger-fg)]" role="alert">{filesError}</p>}
      <div className="flex flex-wrap gap-2">
        <button type="button" className={controlButton} onClick={startBlank}>New blank composition</button>
        <button type="button" className={controlButton} disabled={experimentPending} onClick={() => askToLoadExample()}>Load single-qudit feedback example</button>
        <button type="button" className={controlButton} disabled={experimentPending} onClick={() => askToLoadExample(true)}>Load shared readout example</button>
        <label className={`${controlButton} cursor-pointer focus-within:outline`}>
          Import electronics file
          <input type="file" accept=".json,application/json" className="sr-only" onChange={event => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = "";
            if (file) importComposition(file);
          }} />
        </label>
        {attached && attached !== saved?.path && <button type="button" className={controlButton}
          onClick={() => open(attached)}>Open attached composition</button>}
      </div>
      {discard && <div role="alertdialog" aria-modal="false" aria-labelledby={`${discardTitle}-title`} aria-describedby={`${discardTitle}-body`}
        className="control-confirm" onKeyDown={discardKey}>
        <div className="grid min-w-0 gap-0.5">
          <p id={`${discardTitle}-title`} className="control-confirm__title">Discard unsaved draft?</p>
          <p id={`${discardTitle}-body`} className="break-words text-[var(--pl-fg-muted)]">{discard.message}</p>
        </div>
        <div className="control-confirm__actions">
          <button type="button" ref={keepEditing} className={controlButton} onClick={() => closeDiscard(false)}>Keep editing</button>
          <button type="button" className={`${controlButton} control-confirm__discard`} onClick={() => closeDiscard(true)}>Discard draft</button>
        </div>
      </div>}

      <div id="control-actions" role="group" aria-label="Composition actions"
        className="flex scroll-mt-24 flex-wrap items-end gap-2 rounded-md border border-[var(--pl-line)] p-3">
        {canAttach && <p id={attachmentHelp} className="basis-full break-words text-sm text-[var(--pl-fg)]">
          {isSaved ? `Attach the saved composition to ${experiment?.recipe.name}.`
            : <><strong>Save the composition</strong> before attaching it to {experiment?.recipe.name}.</>}
        </p>}
        <Field label="Composition path" className="flex-1 basis-64">
          <input className={`${controlInput} font-mono`} value={path} placeholder={defaultCompositionPath}
            spellCheck={false} onChange={event => {
              const next = event.target.value;
              starterInteracted.current = true;
              setDraft(current => ({ ...current, path: next, starterDismissed: true }));
              setNotice("");
            }} />
        </Field>
        <button type="button" className={canAttach && !isSaved ? controlPrimary : controlButton}
          aria-describedby={canAttach && !isSaved ? attachmentHelp : undefined}
          disabled={isSaved || !destination} onClick={save}>Save composition</button>
        {browserRuntime && <a className={controlButton}
          href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(document, null, 2) + "\n")}`}
          download={destination.split("/").pop() || "control.electronics.json"}>Download composition</a>}
        <button type="button" className={canAttach ? controlButton : controlPrimary}
          disabled={experimentPending || !document.lines.length} onClick={validate}>Derive control system</button>
        {result && <button type="button" className={controlButton} onClick={() => derivedSystem.current?.focus()}>
          View derived system
        </button>}
        {canAttach && <button type="button" className={isSaved ? controlPrimary : controlButton}
          aria-describedby={attachmentHelp} disabled={!isSaved} onClick={attach}>Attach to experiment</button>}
        {eligible && editsAttached && !isSaved && <p className={`${controlMuted} basis-full`}>
          Saving here validates the wiring and updates the working experiment. Choose a new composition path to keep a separate draft.
        </p>}
        {attachmentHint ? <div className="basis-full">{attachmentHint}</div> : browserRuntime && experiment && !eligible &&
          <p className={`${controlMuted} basis-full`}>To attach this wiring, open an editable simulator experiment.</p>}
        {browserRuntime && <div className="flex basis-full flex-wrap items-center gap-x-3 gap-y-1">
          <p className={controlMuted}>Browser runs use the CPU simulator. Hardware adapters run in the local Pulse Lab.</p>
          <LearnButton topic="pulse_lab_hardware_adapter" />
        </div>}
        {isSaved && editsAttached && !notice && <p className={`${controlMuted} basis-full`}>Attached to {experiment?.recipe.name}.</p>}
        {pending && <p className={`${controlMuted} basis-full`} role="status">{
          { load: "Opening composition…", import: "Reading composition…", save: "Saving composition…", preview: "Deriving with CUDA-Q Pulse…", attach: "Validating and attaching…" }[pending]
        }</p>}
        {notice && <p role="status" className="basis-full break-words text-xs text-[var(--pl-accent-fg)]">{notice}</p>}
        {error && <p role="alert" className="basis-full whitespace-pre-wrap break-words text-xs text-[var(--pl-danger-fg)]">{error}</p>}
      </div>
      <ControlWiringCanvas key={documentVersion} document={document} knownCarriers={carriers} quditLabels={quditLabels} busy={Boolean(pending)}
        selection={selection} onAddPart={addPart} onRemovePart={removePart} onSelect={next => choose(next, true)}
        onCarrier={carrier => choose({ kind: "lines", id: document.lines.find(line => line.carrier === carrier)?.id ?? "" }, true)}
        onConnect={connected} />
      {result && <section ref={derivedSystem} tabIndex={-1} aria-label="Derived control system"
        className="scroll-mt-24 rounded-md focus:outline focus:outline-1 focus:outline-offset-4 focus:outline-[var(--pl-accent)]">
        <DerivedSystem preview={result} document={document} experiment={eligible ? experiment : null} />
      </section>}

      <div className="pl-segmented flex-wrap" role="group" aria-label="Electronics editors">
        {sheets.map(([name, title]) => <button type="button" key={name} aria-pressed={sheet === name} onClick={() => {
          setSheet(name);
          setSelection(undefined);
        }}>
          {title} <span className="tabular-nums">({document[name].length})</span>
        </button>)}
      </div>
      <div key={`${documentVersion}:${sheet}`} ref={editors} tabIndex={-1} role="region" aria-label="Selected electronics editor"
        className="min-w-0 rounded-md focus:outline focus:outline-1 focus:outline-offset-4 focus:outline-[var(--pl-accent)]">
        {sheet === "parts" && <PartsEditor parts={document.parts} selected={selection?.id} select={id => choose({ kind: "parts", id })}
          change={(part, field) => change(`edit ${field.label}`,
            { ...document, parts: document.parts.map(item => item.id === part.id ? part : item) }, `${historyPrefix}${part.id}:${field.name}`)}
          rename={(current, value) => {
            if (!checkId(value, document.parts)) return false;
            change(`rename ${current} to ${value}`, renamePart(document, current, value));
            return true;
          }} remove={removePart} />}
        {sheet === "lines" && <LinesEditor document={document} carriers={carriers} selected={selection?.id} select={id => choose({ kind: "lines", id })}
          add={kind => {
            const id = nextId(kind, document);
            change(`add ${kind} line`, { ...document, lines: [...document.lines, { id, kind, carrier: carriers[0] ?? 0, terminal: "", stages: [] }] });
            choose({ kind: "lines", id });
          }}
          replace={(line, field, label) => change(label ?? `edit line ${line.id}`,
            { ...document, lines: document.lines.map(item => item.id === line.id ? line : item) },
            field ? `${historyPrefix}${line.id}:${field}` : undefined)}
          rename={(current, value) => {
            if (checkId(value, document.lines)) {
              change(`rename ${current} to ${value}`, { ...document, lines: document.lines.map(line => line.id === current ? { ...line, id: value } : line) });
              if (selection?.id === current) choose({ kind: "lines", id: value });
            }
          }} remove={id => change(`remove ${id} line`, { ...document, lines: document.lines.filter(line => line.id !== id) })} />}
        {sheet === "wires" && <WiresEditor document={document} selected={selection?.id} select={id => choose({ kind: "wires", id })}
          add={() => {
            const id = nextId("feedback", document);
            change("add feedback wire", { ...document, wires: [...document.wires, { id, source: "", target: "" }] });
            choose({ kind: "wires", id });
          }}
          replace={wire => change(`edit wire ${wire.id}`, { ...document, wires: document.wires.map(item => item.id === wire.id ? wire : item) })}
          rename={(current, value) => {
            if (!checkId(value, document.wires)) return;
            change(`rename ${current} to ${value}`, { ...document,
              wires: document.wires.map(wire => wire.id === current ? { ...wire, id: value } : wire),
              measurements: document.measurements.map(measurement => measurement.kind === "wire" && measurement.wire === current
                ? { ...measurement, wire: value } : measurement),
            });
            if (selection?.id === current) choose({ kind: "wires", id: value });
          }} remove={id => change(`remove ${id} wire`, { ...document,
            wires: document.wires.filter(wire => wire.id !== id),
            measurements: document.measurements.filter(delay => delay.kind !== "wire" || delay.wire !== id),
          })} />}
        {sheet === "measurements" && <MeasurementsEditor document={document} carriers={carriers}
          add={() => change("add measured delay", { ...document, measurements: [...document.measurements,
            { kind: "wire", wire: document.wires[0]?.id ?? "", ns: null }] })}
          replace={(index, measurement, field) => change(field === "ns" ? "edit Measured time (ns)" : "edit measured delay",
            { ...document, measurements: document.measurements.map((item, i) => i === index ? measurement : item) },
            field ? `${historyPrefix}delay-${index + 1}:${field}` : undefined)}
          remove={index => change("remove measured delay", { ...document, measurements: document.measurements.filter((_, i) => i !== index) })} />}
      </div>

      {(document.lines.length > 0 || document.wires.length > 0) && <details className="space-y-2">
        <summary className="cursor-pointer text-xs font-medium">Signal paths as text</summary>
        <Connections document={document} quditLabels={quditLabels} />
      </details>}
    </fieldset>
  </Panel>;
}
