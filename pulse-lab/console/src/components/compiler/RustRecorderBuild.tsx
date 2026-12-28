// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useRef, useState, type FormEvent } from "react";
import { rpc } from "../../pulse/rpc";
import { describeError, type ProjectFile } from "./pulseCompiler";

const button = "rounded-md border border-[var(--border)] px-3 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const field = "min-h-8 min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 text-xs";

interface Readiness {
  ready: boolean;
  message?: string;
  example_source: string;
  example_target: string;
}
interface BuildResult {
  wasm: string;
  archive: string;
  manifest: { wasm_sha256: string };
}

function download(data: string, name: string, type: string) {
  const bytes = Uint8Array.from(atob(data), value => value.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function RustRecorderBuild({ path, paths, drafts, onCreated, onOpen }: {
  path: string;
  paths: string[];
  drafts: string[];
  onCreated: (file: ProjectFile) => void;
  onOpen: (path: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [status, setStatus] = useState<Readiness>();
  const [source, setSource] = useState("");
  const [target, setTarget] = useState("");
  const [busy, setBusy] = useState<"example" | "build">();
  const [error, setError] = useState("");
  const [result, setResult] = useState<BuildResult>();
  const sourcePaths = paths.filter(name => name.endsWith(".rs"));
  const targetPaths = paths.filter(name => name.endsWith(".json") && !name.endsWith(".lab.json") && name !== "pulse-lab.json");
  const unsaved = drafts.includes(source) || drafts.includes(target);

  async function open() {
    setError("");
    setResult(undefined);
    setStatus(undefined);
    dialog.current?.showModal();
    try {
      const readiness = await rpc<Readiness>("rust_recorder_status");
      setStatus(readiness);
      setSource(sourcePaths.includes(path) ? path : sourcePaths.includes(readiness.example_source) ? readiness.example_source : "");
      setTarget(targetPaths.includes(readiness.example_target) ? readiness.example_target : "");
    } catch (reason) { setError(describeError(reason)); }
  }

  async function example() {
    setBusy("example");
    setError("");
    try {
      const added = await rpc<{ source: ProjectFile }>("install_rust_recorder_example");
      dialog.current?.close();
      onCreated(added.source);
    } catch (reason) { setError(describeError(reason)); }
    finally { setBusy(undefined); }
  }

  async function build(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!status?.ready || busy || unsaved || !source || !target) return;
    setError("");
    setResult(undefined);
    setBusy("build");
    try {
      const [rust, device] = await Promise.all([
        rpc<ProjectFile>("read_file", { path: source }), rpc<ProjectFile>("read_file", { path: target }),
      ]);
      setResult(await rpc<BuildResult>("build_rust_recorder", {
        source, source_revision: rust.revision, target, target_revision: device.revision,
      }));
    } catch (reason) { setError(describeError(reason)); }
    finally { setBusy(undefined); }
  }

  function openProfile() {
    dialog.current?.close();
    onOpen("pulse-lab.json");
  }

  return <>
    <button type="button" className={button} onClick={() => void open()} aria-haspopup="dialog">Rust recorder</button>
    <dialog ref={dialog} aria-label="Build Rust recorder" onCancel={event => { if (busy) event.preventDefault(); }}
      className="m-auto w-[calc(100%-2rem)] max-w-lg space-y-4 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4 text-[var(--text)] backdrop:bg-black/60">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Build Rust recorder</h2>
        <button type="button" className={button} disabled={!!busy} onClick={() => dialog.current?.close()}>Close</button>
      </div>
      <div className="flex flex-wrap gap-2">
        <button type="button" className={button} disabled={!!busy} onClick={() => void example()}>Open editable recorder example</button>
        <button type="button" className={button} disabled={!!busy} onClick={openProfile}>Open workspace profile</button>
      </div>
      <p className="text-xs text-[var(--muted)]">Build saved Rust source offline with the registered workspace toolchain. Import the Wasm file in the browser Lab.</p>
      {status && !status.ready && <p className="text-xs text-[var(--muted)]">{status.message}</p>}
      <form onSubmit={event => void build(event)} className="space-y-3">
        <label className="grid gap-1 text-xs">Recorder source
          <select className={field} required value={source} disabled={!!busy} onChange={event => { setSource(event.target.value); setResult(undefined); }}>
            <option value="">Choose a Rust file</option>
            {sourcePaths.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="grid gap-1 text-xs">Target JSON
          <select className={field} required value={target} disabled={!!busy} onChange={event => { setTarget(event.target.value); setResult(undefined); }}>
            <option value="">Choose a target file</option>
            {targetPaths.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        {unsaved && <p className="text-xs text-[var(--muted)]">Save the source and target files before building.</p>}
        <button type="submit" className={button} disabled={!!busy || !status?.ready || !source || !target || unsaved}>Build recorder</button>
      </form>
      {busy && <p role="status" className="text-xs">{busy === "build" ? "Building the recorder with local Cargo…" : "Opening the editable example…"}</p>}
      {error && <pre role="alert" className="max-h-40 overflow-auto whitespace-pre-wrap text-xs text-[var(--danger)]">{error}</pre>}
      {result && <div className="space-y-2">
        <p role="status" className="text-xs">Recorder built from the saved source and target.</p>
        <p className="break-all font-mono text-xs text-[var(--muted)]">SHA-256 {result.manifest.wasm_sha256}</p>
        <div className="flex flex-wrap gap-2">
          <button type="button" className={button} onClick={() => download(result.wasm, "pulse-recorder.wasm", "application/wasm")}>Download Wasm recorder</button>
          <button type="button" className={button} onClick={() => download(result.archive, "pulse-recorder.zip", "application/zip")}>Download build archive</button>
        </div>
      </div>}
    </dialog>
  </>;
}
