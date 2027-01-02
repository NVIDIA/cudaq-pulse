// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState, type FormEvent } from "react";
import { rpc } from "./rpc";
import { type WorkspaceEntry, type WorkspacePage, workspaceUrl } from "./Workspace";
import { nativeWorkspaceTransferLimit, workspaceBundleFromFile, type WorkspaceBundle } from "./workspaceTransfer";

const input = "w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 py-2 text-xs text-[var(--text)]";
const action = "w-fit rounded-md bg-[var(--accent)] px-3 py-2 text-xs font-bold text-black disabled:opacity-50";
const message = (error: unknown) => error instanceof Error ? error.message : String(error);

function checkLocalPaths(files: WorkspaceBundle["files"]) {
  // The trailing slash sorts a file next to its descendants without matching partial names.
  // The service handles full Unicode case folding.
  const paths = files.map(({ path }) => ({ path, key: path.normalize("NFC").toLowerCase() + "/" }));
  paths.sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  for (let i = 1; i < paths.length; i++) {
    const previous = paths[i - 1];
    const current = paths[i];
    if (current.key.startsWith(previous.key)) {
      throw new Error(`“${previous.path}” and “${current.path}” conflict locally. Rename one before importing.`);
    }
  }
}

export default function LocalWorkspaceImport({ entries, currentRoot, currentPage, disabled }: {
  entries: WorkspaceEntry[];
  currentRoot?: string;
  currentPage?: WorkspacePage;
  disabled: boolean;
}) {
  const [bundle, setBundle] = useState<WorkspaceBundle>();
  const [parent, setParent] = useState("");
  const [toolchain, setToolchain] = useState(entries.find(entry => entry.root === currentRoot)?.id ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const blocked = disabled || busy;

  async function choose(file?: File) {
    setError("");
    setBundle(undefined);
    if (!file) return;
    setBusy(true);
    try {
      const selected = await workspaceBundleFromFile(file);
      checkLocalPaths(selected.files);
      setBundle(selected);
    } catch (cause) { setError(message(cause)); }
    finally { setBusy(false); }
  }

  async function importWorkspace(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!bundle || blocked) return;
    setError("");
    setBusy(true);
    try {
      const { files, default_recipe, name, format } = bundle;
      const editable = { files, default_recipe, name, format };
      if (new TextEncoder().encode(JSON.stringify(editable)).byteLength > nativeWorkspaceTransferLimit) {
        throw new Error("Local Lab workspace imports accept up to 4 MiB of editable files.");
      }
      const project = await rpc<WorkspaceEntry>("import_workspace_bundle", {
        bundle: editable,
        ...(parent.trim() ? { parent: parent.trim() } : {}),
        ...(toolchain ? { toolchain_workspace: toolchain } : {}),
      });
      window.location.assign(workspaceUrl(project, currentPage));
    } catch (cause) { setError(message(cause)); }
    finally { setBusy(false); }
  }

  return <details className="min-w-0 rounded-lg border border-[var(--border)] bg-[var(--panel)] px-4">
    <summary className="cursor-pointer py-4 text-sm font-semibold">Import a workspace bundle</summary>
    <form aria-label="Import local workspace" className="grid gap-3 pb-4 text-xs" onSubmit={importWorkspace}>
      <label className="grid min-w-0 gap-1">Workspace bundle
        <input className={input} type="file" accept=".json,application/json" disabled={blocked}
          onChange={event => { void choose(event.currentTarget.files?.[0]); }} />
      </label>
      {bundle && <p role="status" className="break-words text-[var(--muted)]">
        {bundle.name} · {bundle.files.length.toLocaleString()} saved files
      </p>}
      {!!bundle?.history?.length && <p className="text-[var(--muted)]">
        Import this bundle in the browser Lab to restore its browser run history and calibrations.
      </p>}
      <label className="grid min-w-0 gap-1">Parent folder (optional)
        <input className={input} value={parent} placeholder="Pulse Lab imports folder" disabled={blocked}
          onChange={event => setParent(event.target.value)} autoComplete="off" spellCheck={false} />
      </label>
      <label className="grid min-w-0 gap-1">Local toolchain
        <select className={input} value={toolchain} disabled={blocked} onChange={event => setToolchain(event.target.value)}>
          <option value="">Host default</option>
          {entries.map(entry => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
        </select>
      </label>
      {error && <p role="alert" className="break-words text-[var(--danger)]">{error}</p>}
      <button type="submit" className={action} disabled={blocked || !bundle}>{busy ? "Working…" : "Import workspace"}</button>
      <p className="text-[var(--muted)]">Import creates a new project folder with the selected local toolchain.</p>
    </form>
  </details>;
}
