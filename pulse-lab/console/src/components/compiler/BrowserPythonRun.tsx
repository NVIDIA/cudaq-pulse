// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import { runPythonScript } from "../../pulse/browser/pythonRun";
import { describeError } from "./pulseCompiler";

const button = "rounded-md border border-[var(--border)] px-3 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const trace = "max-h-40 overflow-auto whitespace-pre-wrap break-words text-xs";
type ScriptReport = Awaited<ReturnType<typeof runPythonScript>>;

function scriptDiagnostic(error: string, path: string) {
  let line: number | undefined;
  let diagnostic: { line: number; message: string } | undefined;
  for (const row of error.split(/\r?\n/)) {
    if (row.startsWith("Traceback (")) line = undefined;
    const location = /^  File "(.+)", line ([1-9]\d*)(?:, in .+)?$/.exec(row);
    if (line === undefined && location?.[1] === path && Number.isSafeInteger(Number(location[2]))) {
      line = Number(location[2]);
    }
    if (line !== undefined && /^[\w.]+(?::|$)/.test(row)) {
      diagnostic = { line, message: row.length > 240 ? row.slice(0, 237) + "…" : row };
      line = undefined;
    }
  }
  return diagnostic;
}

export default function BrowserPythonRun({ path, source, loading, reportHost, onRunning, onJump }: {
  path: string;
  source: string;
  loading: boolean;
  reportHost: HTMLElement | null;
  onRunning: (running: boolean) => void;
  onJump?: (line: number) => void;
}) {
  const navigate = useNavigate();
  const active = useRef<AbortController>();
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState<{ path: string; source: string; report: ScriptReport }>();
  const report = state?.path === path ? state.report : undefined;
  const diagnostic = report?.error ? scriptDiagnostic(report.error, path) : undefined;
  useEffect(() => () => active.current?.abort(), [path]);

  async function run() {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setState(undefined);
    setBusy(true);
    onRunning(true);
    try {
      const report = await runPythonScript(source, path, controller.signal);
      if (!controller.signal.aborted) setState({ path, source, report });
    } catch (error) {
      if (!controller.signal.aborted) setState({ path, source, report: { output: "", runs: [], error: describeError(error) } });
    } finally {
      active.current = undefined;
      setBusy(false);
      onRunning(false);
    }
  }

  return <>
    <button type="button" className={button} disabled={loading || !source.trim() || busy}
      title="Run this editor draft as Python" onClick={() => void run()}>Run Python script</button>
    {reportHost && (busy || report) && createPortal(<section className="space-y-2 border-b border-[var(--pl-line)] p-2"
      aria-label="Python script results">
      {busy && <div className="flex flex-wrap items-center gap-2">
        <span role="status" className="text-xs text-[var(--pl-fg-muted)]">Running Python script…</span>
        <button type="button" className={button} onClick={() => active.current?.abort()}>Cancel Python script</button>
      </div>}
      {report?.output && <pre className="max-h-40 overflow-auto text-xs">{report.output}</pre>}
      {report?.error && (diagnostic ? <>
        <div className="flex flex-wrap items-center gap-2">
          <p role="alert" className="min-w-0 grow break-words text-xs text-[var(--pl-danger-fg)]">
            <span className="block font-medium">{diagnostic.message}</span>
            <span className="font-mono">{path}:{diagnostic.line}</span>
            {state?.source !== source && <span className="block text-[var(--pl-fg-muted)]">From an earlier draft.</span>}
          </p>
          {state?.source === source && onJump && <button type="button" className={button} onClick={() => onJump(diagnostic.line)}>
            Jump to line {diagnostic.line}
          </button>}
        </div>
        <details className="text-xs text-[var(--pl-fg-muted)]">
          <summary className="cursor-pointer">Full traceback</summary>
          <pre className={trace}>{report.error}</pre>
        </details>
      </> : <pre role="alert" className={`${trace} text-[var(--pl-danger-fg)]`}>{report.error}</pre>)}
      {report?.runs.map(run => <button key={run.id} type="button" className={button}
        onClick={() => navigate(`/run?${new URLSearchParams({ run: run.id, point: String(run.point) })}#recorded-run`)}>
        {run.action === "compile" ? "Inspect Python compile" : "Inspect Python simulation"}
      </button>)}
    </section>, reportHost)}
  </>;
}
