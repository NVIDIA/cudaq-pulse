// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import CopyButton from "../../design/CopyButton";
import { rpc } from "../rpc";
import { labRoot } from "../runtimeMode";
import { workspaceRecordingUrl, type WorkspaceEntry } from "../Workspace";
import { readWorkspaceBundle, recordedRunTransferLimit, workspaceFormat } from "../workspaceTransfer";
import { encodeShare, shareLinkLimit, shareRoute, starterExampleShare, type PortableExperiment } from "./portable";

const button = "min-h-8 rounded border border-[var(--border)] px-3 text-xs hover:border-[var(--accent)]";

export default function ShareExperiment({ path }: { path?: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const navigate = useNavigate();
  const [bundle, setBundle] = useState("");
  const [starterWorkspace, setStarterWorkspace] = useState<string>();
  const [download, setDownload] = useState("");
  const [error, setError] = useState("");
  const link = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!bundle) return;
    const url = URL.createObjectURL(new Blob([bundle], { type: "application/json" }));
    setDownload(url);
    return () => URL.revokeObjectURL(url);
  }, [bundle]);

  // undefined while compressing; null when the bundle is too large for a link.
  const [encoded, setEncoded] = useState<string | null>();

  useEffect(() => {
    setEncoded(undefined);
    if (starterWorkspace) { setEncoded(starterExampleShare); return; }
    if (!bundle) return;
    let active = true;
    encodeShare(bundle).then(link => { if (active) setEncoded(link ?? null); },
      reason => { if (active) { setEncoded(null); setError(reason instanceof Error ? reason.message : String(reason)); } });
    return () => { active = false; };
  }, [bundle, starterWorkspace]);

  const url = useMemo(() => {
    if (!encoded) return "";
    const base = new URL(labRoot(), location.origin);
    const workspace = starterWorkspace ?? new URLSearchParams(location.search).get("workspace");
    if (workspace && !workspace.startsWith("project-")) base.searchParams.set("workspace", workspace);
    base.hash = shareRoute(encoded);
    return base.href;
  }, [encoded, starterWorkspace]);

  async function open() {
    setBundle("");
    setStarterWorkspace(undefined);
    setDownload("");
    setError("");
    dialog.current?.showModal();
    if (!path) return;
    setPending(true);
    try {
      const { starter_workspace, ...exported } = await rpc<PortableExperiment & { starter_workspace?: string }>(
        "export_browser_experiment", { path, include_starter: true });
      setStarterWorkspace(starter_workspace);
      setBundle(JSON.stringify(exported));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally { setPending(false); }
  }

  async function load(input: File | undefined) {
    if (!input) return;
    setError("");
    setPending(true);
    try {
      if (input.size > recordedRunTransferLimit) throw new Error("Choose a Pulse Lab bundle under 32 MiB.");
      const payload = new TextDecoder("utf-8", { fatal: true }).decode(await input.arrayBuffer());
      const document = JSON.parse(payload);
      if (document?.format === workspaceFormat) {
        const snapshot = readWorkspaceBundle(document);
        if (!snapshot.opening_run) throw new Error("Use the workspace picker to import a full workspace.");
        const project = await rpc<WorkspaceEntry>("create_browser_workspace", { mode: "workspace", name: snapshot.name, bundle: snapshot });
        const destination = workspaceRecordingUrl(project, snapshot);
        if (destination) window.location.assign(destination);
        return;
      }
      if (input.size > 5 * 1024 * 1024) throw new Error("Choose an experiment or I/Q bundle under 5 MiB.");
      const imported = await rpc<{ path: string } | { id: string; point: number }>("import_browser_experiment", { payload });
      dialog.current?.close();
      if ("id" in imported) {
        navigate({ pathname: "/run", search: new URLSearchParams({ run: imported.id, point: String(imported.point), view: "measurements" }).toString(),
          hash: "measurements" });
      } else {
        navigate(`/run?${new URLSearchParams({ recipe: imported.path })}`);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally { setPending(false); if (file.current) file.current.value = ""; }
  }

  return <>
    <button type="button" className={button} aria-haspopup="dialog" onClick={() => void open()}>Share</button>
    <dialog ref={dialog} aria-label="Share experiment"
      className="m-auto w-[calc(100%-2rem)] max-w-lg space-y-4 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4 text-[var(--text)] backdrop:bg-black/60">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Share experiment</h2>
        <button type="button" className={button} onClick={() => dialog.current?.close()}>Close</button>
      </div>
      {bundle && <p className="text-xs text-[var(--muted)]">The bundle includes the saved pulse program, recipe, and any attached device profile or control composition.</p>}
      {starterWorkspace && <p className="text-xs text-[var(--muted)]">
        The short link opens the published starter experiment. The bundle pins these saved inputs for later.
      </p>}
      {bundle && encoded === null && <p className="text-xs text-[var(--muted)]">
        This experiment is too large for a share link of {shareLinkLimit.toLocaleString()} characters, even compressed.
        Download the bundle to share it.
      </p>}
      {url && <label className="grid gap-1 text-xs">
        Link
        <input ref={link} readOnly value={url} onFocus={event => event.currentTarget.select()}
          className="min-h-8 min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2" />
      </label>}
      <div className="flex flex-wrap gap-2">
        {url && <CopyButton className={button} label="Copy link" text={url} target={link} />}
        {download && <a href={download} download="pulse-experiment.json" className={`${button} inline-flex items-center`}>Download bundle</a>}
        <button type="button" className={button} disabled={pending} onClick={() => file.current?.click()}>Open bundle</button>
        <input ref={file} type="file" accept=".json,application/json" hidden onChange={event => void load(event.target.files?.[0])} />
      </div>
      <p className="text-xs text-[var(--muted)]">Open an experiment bundle, a recorded simulation run, or a recorded I/Q point.</p>
      {pending && <p role="status" className="text-xs">Reading saved experiment…</p>}
      {error && <p role="alert" className="text-xs text-danger">{error}</p>}
    </dialog>
  </>;
}
