// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import { runPythonScript } from "../../pulse/browser/pythonRun";
import { describeError } from "./pulseCompiler";

const button = "rounded-md border border-[var(--border)] px-3 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
type ScriptReport = Awaited<ReturnType<typeof runPythonScript>>;

export default function BrowserPythonRun({ path, source, loading, reportHost, onRunning }: {
  path: string;
  source: string;
  loading: boolean;
  reportHost: HTMLElement | null;
  onRunning: (running: boolean) => void;
}) {
  const navigate = useNavigate();
  const active = useRef<AbortController>();
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState<{ path: string; report: ScriptReport }>();
  const report = state?.path === path ? state.report : undefined;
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
      if (!controller.signal.aborted) setState({ path, report });
    } catch (error) {
      if (!controller.signal.aborted) setState({ path, report: { output: "", runs: [], error: describeError(error) } });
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
      {report?.error && <pre role="alert" className="max-h-40 overflow-auto whitespace-pre-wrap text-xs text-[var(--pl-danger-fg)]">{report.error}</pre>}
      {report?.runs.map(run => <button key={run.id} type="button" className={button}
        onClick={() => navigate(`/run?${new URLSearchParams({ run: run.id, point: String(run.point) })}#recorded-run`)}>
        {run.action === "compile" ? "Inspect Python compile" : "Inspect Python simulation"}
      </button>)}
    </section>, reportHost)}
  </>;
}
