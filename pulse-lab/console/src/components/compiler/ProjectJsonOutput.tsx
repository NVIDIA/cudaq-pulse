// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useRef, useState } from "react";
import { compilerWrapColumn } from "./editorOptions";

export interface ProjectJsonOutputProps {
  path: string;
  text: string;
  snapshot: string;
  loading: boolean;
  error: string;
  notice: string;
  dirty: boolean;
  line?: number;
  fontSize: number;
  onSave?: () => void;
  onReload?: () => void;
  onWorkingFile?: () => void;
}

function splitHighlightedLine(text: string, line?: number) {
  if (line === undefined || !Number.isInteger(line) || line < 1) return undefined;
  const lines = text.split("\n");
  if (line > lines.length) return undefined;
  return {
    before: lines.slice(0, line - 1).map(value => value + "\n").join(""),
    active: lines[line - 1],
    after: line < lines.length ? "\n" + lines.slice(line).join("\n") : "",
  };
}

export default function ProjectJsonOutput({
  path, text, snapshot, loading, error, notice, dirty, line, fontSize, onSave, onReload, onWorkingFile,
}: ProjectJsonOutputProps) {
  const [copyStatus, setCopyStatus] = useState<{ path: string; snapshot: string; text: string; message: string }>();
  const highlighted = useMemo(() => splitHighlightedLine(text, line), [text, line]);
  const highlight = useRef<HTMLElement>(null);
  const message = copyStatus?.path === path && copyStatus.snapshot === snapshot && copyStatus.text === text
    ? copyStatus.message : "";

  useEffect(() => {
    highlight.current?.scrollIntoView?.({ block: "nearest" });
  }, [path, snapshot, highlighted, loading]);

  async function copy() {
    let message = "Copied JSON.";
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      message = "Copy unavailable. Select the JSON text to copy it.";
    }
    setCopyStatus({ path, snapshot, text, message });
  }

  return <section aria-label="Project JSON" className="flex h-full min-h-0 min-w-0 flex-col">
    <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[var(--pl-line)] bg-[var(--pl-surface-1)] px-3 py-2">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-1">
        <span className="min-w-0 break-all font-mono text-xs" title={path}>{path.split("/").pop() || "Project JSON"}</span>
        {snapshot ? <span className="text-xs text-[var(--pl-fg-muted)]">Recorded {snapshot.slice(0, 8)}</span>
          : dirty && <span className="text-xs text-[var(--pl-fg-muted)]">Draft</span>}
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <button type="button" className="pl-button" disabled={loading || !text} onClick={() => void copy()}>Copy</button>
        {snapshot && onWorkingFile && <button type="button" className="pl-button" disabled={loading} onClick={onWorkingFile}>Working file</button>}
        {!snapshot && onReload && <button type="button" className="pl-button" disabled={loading} onClick={onReload}>Reload</button>}
        {!snapshot && onSave && <button type="button" className="pl-button" disabled={loading || !dirty} onClick={onSave}>Save draft</button>}
      </div>
    </div>
    {error && <p role="alert" className="shrink-0 break-words px-3 pt-2 text-xs text-[var(--pl-danger-fg)]">{error}</p>}
    {(loading || notice || message) && <p role="status" className="shrink-0 break-words px-3 pt-2 text-xs text-[var(--pl-fg-muted)]">
      {loading ? "Loading JSON…" : [notice, message].filter(Boolean).join(" ")}
    </p>}
    {!loading && <pre aria-label="JSON content" tabIndex={0}
      className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap p-3 font-mono leading-relaxed text-[var(--pl-fg)]"
      style={{ fontSize }}>
      <code className="block" style={{ maxInlineSize: `${compilerWrapColumn}ch`, overflowWrap: "anywhere" }}>{highlighted ? <>
        {highlighted.before}<mark ref={highlight} className="bg-[var(--pl-accent-soft)] text-[var(--pl-fg)]">{highlighted.active}</mark>{highlighted.after}
      </> : text}</code>
    </pre>}
  </section>;
}
