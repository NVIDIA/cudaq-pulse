// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState, type FormEvent } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import { PulseRpcError, rpc } from "../../pulse/rpc";
import { captureRustRecorder } from "../../pulse/browser/rustRecorder";
import { cargoManifestPath, planRustBuild } from "../../pulse/browser/rustCargoProject";
import { maxRustInputBytes, maxRustSourceBytes, type RustSourceBuild, type RustSourceInput,
  validateRustInputPath } from "../../pulse/browser/rustSourceInputs";
import { adaptRustStarter, rustRecorderExample, rustRecorderExampleDirectory, rustStarterRecipe, rustStarters } from "../../pulse/browser/rustStarters";
import { describeError, type ProjectFile } from "./pulseCompiler";

const button = "rounded-md border border-[var(--border)] px-3 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const field = "min-h-8 min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 text-xs";
const { source: exampleSource, target: exampleTarget } = rustRecorderExample;
const runtimeRoot = () => new URL("rust-runtime/", new URL(import.meta.env.BASE_URL, location.href));
type Phase = "opening" | "building" | "capturing" | "saving";

type BuildMessage = { id: number; wasm: ArrayBuffer } | { id: number; error: string } | { id: number; progress: string };

function buildSource(worker: Worker, input: RustSourceBuild, signal: AbortSignal, progress: (text: string) => void, reset: () => void) {
  return new Promise<ArrayBuffer>((resolve, reject) => {
    const timeout = setTimeout(() => fatal("The browser Rust compiler did not finish within eight minutes."), 480_000);
    const clean = () => {
      clearTimeout(timeout);
      signal.removeEventListener("abort", abort);
      worker.removeEventListener("message", message);
      worker.removeEventListener("error", failed);
    };
    const abort = () => { clean(); reject(signal.reason); };
    const fatal = (message: string) => {
      clean();
      reset();
      reject(new Error(message));
    };
    const failed = (event: ErrorEvent) => fatal(event.message || "The browser Rust compiler stopped.");
    const message = ({ data }: MessageEvent<BuildMessage>) => {
      if (data.id !== input.id) return;
      if ("progress" in data) {
        progress(data.progress);
        return;
      }
      clean();
      if ("error" in data) reject(new Error(data.error));
      else resolve(data.wasm);
    };
    signal.addEventListener("abort", abort, { once: true });
    worker.addEventListener("message", message);
    worker.addEventListener("error", failed);
    worker.postMessage(input, [...input.files.map(file => file.bytes.buffer), input.target.buffer]);
  });
}

async function openExample(path: string, asset: string) {
  try {
    return await rpc<ProjectFile>("read_file", { path });
  } catch (error) {
    if (!(error instanceof PulseRpcError) || error.code !== "not_found") throw error;
  }
  const response = await fetch(new URL(rustRecorderExampleDirectory + asset, new URL(import.meta.env.BASE_URL, location.href)));
  if (!response.ok) throw new Error("The Rust recorder example is unavailable.");
  return rpc<ProjectFile>("create_file", { path, text: await response.text() });
}

async function sourceDigest(bytes: Uint8Array<ArrayBuffer>) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
}

async function readRustFiles(plan: Awaited<ReturnType<typeof planRustBuild>>, known: Map<string, string>, signal: AbortSignal) {
  const encoder = new TextEncoder();
  const files: RustSourceInput[] = [];
  const entries = new Set(plan.crates.map(crate => crate.entry));
  let total = 0;
  for (const { path, guestPath } of plan.files) {
    signal.throwIfAborted();
    const text = known.get(path) ?? (await rpc<ProjectFile>("read_file", { path })).text;
    const bytes = encoder.encode(text);
    if (bytes.length > maxRustInputBytes || (entries.has(guestPath) && !bytes.length)) {
      throw new Error(`Choose nonempty Rust libraries and files up to 1 MiB each. Check ${path}.`);
    }
    total += bytes.length;
    if (total > maxRustSourceBytes) throw new Error("The Rust project exceeds the 4 MiB browser build limit.");
    files.push({ path: guestPath, bytes });
  }
  return files;
}

export default function BrowserRustSourceBuild({ path, paths, drafts, visible, editorSource, loading, onCreated, toolsHost }: {
  path: string;
  paths: string[];
  drafts: string[];
  visible: boolean;
  editorSource: string;
  loading: boolean;
  onCreated: (file: ProjectFile) => void;
  toolsHost: HTMLElement | null;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const worker = useRef<Worker>();
  const active = useRef<AbortController>();
  const operation = useRef(0);
  const navigate = useNavigate();
  const [source, setSource] = useState("");
  const [target, setTarget] = useState("");
  const [cycles, setCycles] = useState("20");
  const [phase, setPhase] = useState<Phase>();
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const sourcePaths = [...new Set([...paths, path])].filter(name => /\.rs$/i.test(name));
  const sourceDirectory = source.slice(0, source.lastIndexOf("/") + 1);
  const manifestPath = source ? cargoManifestPath(source, paths) : undefined;
  const starter = !manifestPath ? rustStarters.get(source) : undefined;
  const stock = starter?.routine.options.target_json === target ? starter : undefined;
  const targetPaths = paths.filter(name => /\.json$/i.test(name) && !/\.lab\.json$/i.test(name) && name !== "pulse-lab.json");
  const useEditorSource = source === path;
  const waitingForEditor = useEditorSource && loading;
  const usingEditorDraft = useEditorSource && drafts.includes(source);
  const usingSavedRevision = manifestPath || (!useEditorSource && drafts.includes(source)) || drafts.includes(target) ||
    (stock && drafts.includes(stock.routine.options.device_profile)) ||
    (source && drafts.some(name => name !== source && name.startsWith(sourceDirectory) && /\.rs$/i.test(name)));

  useEffect(() => () => {
    active.current?.abort();
    worker.current?.terminate();
  }, []);

  useEffect(() => {
    if (!visible && active.current) {
      active.current.abort();
      worker.current?.terminate();
      worker.current = undefined;
    }
  }, [visible]);

  function selectSource(next: string) {
    setSource(next);
    const preset = cargoManifestPath(next, paths) ? undefined : rustStarters.get(next);
    if (preset) {
      const preferred = preset.routine.options.target_json;
      setTarget(targetPaths.includes(preferred) ? preferred : "");
    }
  }

  function open() {
    setTarget(targetPaths.includes(exampleTarget.path) ? exampleTarget.path : "");
    selectSource(sourcePaths.includes(path) ? path : sourcePaths.includes(exampleSource.path) ? exampleSource.path : "");
    setError("");
    dialog.current?.showModal();
  }

  async function addExample() {
    setPhase("opening");
    setError("");
    try {
      const [example] = await Promise.all([
        openExample(exampleSource.path, exampleSource.asset), openExample(exampleTarget.path, exampleTarget.asset),
      ]);
      dialog.current?.close();
      onCreated(example);
    } catch (error) { setError(describeError(error)); }
    finally { setPhase(undefined); }
  }

  function cancel() {
    if (!active.current) {
      dialog.current?.close();
      return;
    }
    active.current.abort();
    worker.current?.terminate();
    worker.current = undefined;
  }

  async function build(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (active.current || phase || waitingForEditor || !source || !target) return;
    const controller = new AbortController();
    active.current = controller;
    setError("");
    setPhase("building");
    setStatus("Preparing the recorder source and target…");
    try {
      validateRustInputPath(target);
      const [latest, device, inventory] = await Promise.all([
        rpc<Array<{ path: string }>>("list_files"),
        rpc<ProjectFile>("read_file", { path: target }),
        stock ? rpc<ProjectFile>("read_file", { path: stock.routine.options.device_profile }) : undefined,
      ]);
      controller.signal.throwIfAborted();
      const projectPaths = latest.map(file => file.path);
      const known = new Map([[target, device.text]]);
      if (useEditorSource) known.set(source, editorSource);
      const plan = await planRustBuild(source, projectPaths, async path => {
        controller.signal.throwIfAborted();
        const manifest = await rpc<ProjectFile>("read_file", { path });
        if (new TextEncoder().encode(manifest.text).length > maxRustInputBytes) throw new Error("Choose a Cargo.toml file up to 1 MiB.");
        known.set(path, manifest.text);
        return manifest.text;
      });
      const files = await readRustFiles(plan, known, controller.signal);
      const targetBytes = new TextEncoder().encode(device.text);
      if (!targetBytes.length || targetBytes.length > maxRustInputBytes) {
        throw new Error("Choose a nonempty Rust target JSON file up to 1 MiB.");
      }
      const [targetSha256, ...digests] = await Promise.all([
        sourceDigest(targetBytes), ...files.map(file => sourceDigest(file.bytes)),
      ]);
      const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
      const captured = new Map(plan.files.map(({ path }, index) => [path, decoder.decode(files[index].bytes)]));
      captured.set(target, decoder.decode(targetBytes));
      if (inventory) captured.set(inventory.path, inventory.text);
      const capturedSources = Array.from(captured, ([path, text]) => ({ path, text }));
      const primary = plan.files.findIndex(file => file.path === source);
      if (stock) {
        if (plan.crates[0].manifest) throw new Error("A Cargo project needs to export its own Rust recorder.");
        const glue = adaptRustStarter(decoder.decode(files[primary].bytes), stock);
        files[primary].bytes = new TextEncoder().encode(glue);
      }
      controller.signal.throwIfAborted();
      const compiler = worker.current ?? (worker.current =
        new Worker(new URL("../../pulse/browser/rustSourceBuild.worker.ts", import.meta.url), { type: "module" }));
      const input = { id: ++operation.current, runtime: runtimeRoot().href, files, target: targetBytes,
        crates: plan.crates, targetPath: plan.targetPath };
      const wasm = await buildSource(compiler, input, controller.signal, setStatus, () => {
        compiler.terminate();
        worker.current = undefined;
      });
      setPhase("capturing");
      setStatus("Capturing the pulse program…");
      const settings = plan.crates[plan.crates.length - 1].settings;
      const name = settings.packageName || source.split("/").pop()?.replace(/\.rs$/i, "").slice(0, 120) || "Rust recorder";
      const recording = await captureRustRecorder(new File([wasm], name + ".wasm"), stock ? 1 : Number(cycles), controller.signal);
      controller.signal.throwIfAborted();
      setPhase("saving");
      setStatus("Saving the recorded experiment…");
      const sourceNotes = plan.files.map(({ path }, index) => {
        if (index === primary) return "";
        const kind = /(^|\/)Cargo\.toml$/.test(path) ? "Cargo manifest" : /\.rs$/i.test(path) ? "workspace source" : "workspace data";
        return `// Rust ${kind} SHA-256 ${digests[index]} ${JSON.stringify(path)}\n`;
      }).join("");
      const document = {
        format: "cudaq-pulse.lab.experiment/1",
        source: `// Rust source SHA-256 ${digests[primary]}\n// Rust target JSON SHA-256 ${targetSha256}\n${sourceNotes}${recording.source}`,
        target: stock ? device.text : undefined,
        inventory: inventory?.text,
        recipe: { version: 1, ...(stock ? rustStarterRecipe(stock, recording) : {
          name, target: recording.target, backend: "simulator", shots: 0, axes: [],
          parameters: recording.parameters,
          routine: { kind: "mlir", source: "recorded-rust.mlir", entry: "main", options: recording.options },
        }) },
      };
      const imported = await rpc<{ path: string }>("import_browser_experiment", {
        payload: JSON.stringify(document), captured_sources: capturedSources,
      });
      controller.signal.throwIfAborted();
      dialog.current?.close();
      navigate({ pathname: "/run", search: new URLSearchParams({ recipe: imported.path }).toString() });
    } catch (error) {
      if (!controller.signal.aborted) setError(describeError(error));
    } finally {
      active.current = undefined;
      setPhase(undefined);
    }
  }

  if (!visible || !toolsHost) return null;

  return createPortal(<>
    <button type="button" className={button} aria-haspopup="dialog" data-command="rust-source" onClick={open}>Rust source</button>
    <dialog ref={dialog} aria-label="Build Rust source"
      onCancel={event => { event.preventDefault(); if (phase !== "opening" && phase !== "saving") cancel(); }}
      className="m-auto w-[calc(100%-2rem)] max-w-lg space-y-4 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4 text-[var(--text)] backdrop:bg-black/60">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Build Rust source</h2>
        <button type="button" className={button} disabled={phase === "opening" || phase === "saving"} onClick={cancel}>
          {phase ? "Cancel" : "Close"}
        </button>
      </div>
      <p className="text-xs text-[var(--muted)]">
        Compile a starter kernel or recorder with the bundled CUDA-Q Pulse Rust SDK. The first build loads the local Rust toolchain and may take a few minutes.
      </p>
      {(!paths.includes(exampleSource.path) || !paths.includes(exampleTarget.path)) &&
        <button type="button" className={button} disabled={!!phase} onClick={() => void addExample()}>Open editable recorder example</button>}
      <form className="space-y-3 text-xs" onSubmit={event => void build(event)}>
        <label className="grid gap-1">Rust source
          <select className={field} required value={source} disabled={!!phase} onChange={event => selectSource(event.target.value)}>
            <option value="">Choose a Rust file</option>
            {sourcePaths.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="grid gap-1">Target JSON
          <select className={field} required value={target} disabled={!!phase} onChange={event => setTarget(event.target.value)}>
            <option value="">Choose a target file</option>
            {targetPaths.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        {stock ? <p className="text-[var(--muted)]">Imports {stock.name} with its calibration sweep and a single-carrier simulation.</p> :
          <label className="grid gap-1">Recording duration in cycles
          <input className={field} type="number" min={1} max={1024} step={1} required value={cycles}
            disabled={!!phase} onChange={event => setCycles(event.target.value)} />
        </label>}
        {usingEditorDraft && <p className="text-[var(--muted)]">Using the current editor draft.</p>}
        {manifestPath && <p className="break-all text-[var(--muted)]">Cargo library from {manifestPath}</p>}
        {usingSavedRevision && <p className="text-[var(--muted)]">Other workspace files use their saved revisions.</p>}
        <button type="submit" className={button} disabled={!!phase || waitingForEditor || !source || !target}>Build and import</button>
      </form>
      {phase && <p role="status" className="text-xs">{phase === "opening" ? "Opening the editable example…" : status}</p>}
      {error && <pre role="alert" className="max-h-40 overflow-auto whitespace-pre-wrap break-words text-xs text-[var(--danger)]">{error}</pre>}
    </dialog>
  </>, toolsHost);
}
