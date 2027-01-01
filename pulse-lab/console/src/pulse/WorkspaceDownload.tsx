// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { rpc } from "./rpc";
import type { WorkspaceEntry } from "./Workspace";
import type { WorkspaceExport } from "./workspaceTransfer";

export default function WorkspaceDownload({ project, className, disabled }: {
  project: WorkspaceEntry;
  className: string;
  disabled?: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function download() {
    if (busy || disabled) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const { bundle, omitted } = await rpc<WorkspaceExport>("export_workspace_bundle", { id: project.id });
      const url = URL.createObjectURL(new Blob([JSON.stringify(bundle)], { type: "application/json" }));
      const anchor = document.createElement("a");
      anchor.href = url;
      const slug = bundle.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 48);
      anchor.download = `${slug || "pulse-project"}.pulse-workspace.json`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      if (omitted.length) setNotice(`Skipped ${omitted.length} binary or unsupported files.`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }

  return <div className="min-w-0">
    <button type="button" className={className} aria-label={`Download workspace ${project.name}`}
      disabled={disabled || busy} onClick={() => void download()}>{busy ? "Preparing…" : "Download workspace"}</button>
    {notice && <p role="status" className="mt-1 text-xs text-[var(--muted)]">{notice}</p>}
    {error && <p role="alert" className="mt-1 break-words text-xs text-[var(--danger)]">{error}</p>}
  </div>;
}
