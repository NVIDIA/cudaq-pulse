// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { rpc } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import type { PortableExperiment } from "../../pulse/browser/portable";
import { record, type RecordedPoint, type RecordedRun } from "./recordedTypes";

const finished = new Set(["succeeded", "failed", "cancelled", "interrupted"]);
type Action = "reproduce" | "cancel" | "download" | "archive";

export default function RecordedSimulationRun({ run, point, disabled, refresh }: {
  run: RecordedRun;
  point?: RecordedPoint;
  disabled: boolean;
  refresh: () => void;
}) {
  const [search] = useSearchParams();
  const [pending, setPending] = useState<Action>();
  const [submitted, setSubmitted] = useState<string>();
  const [error, setError] = useState<string>();
  const note = useId();
  const inputRevision = run.input_revision;
  const canReproduce = run.action === "run" && run.execution?.mode === "simulator"
    && finished.has(run.status) && Boolean(inputRevision);
  const canCancel = Boolean(run.reproduced_from) && (run.status === "queued" || run.status === "running");
  const routine = run.recipe?.routine;
  const language = routine?.kind === "visual" ? routine.options?.language : routine?.kind;
  const portable = (language === "mlir" || language === "native") &&
    (routine?.kind === "visual" || /\.mlir$/i.test(routine?.source ?? ""));
  const portablePoint = point && language === "python" && record(point.artifacts).scheduled_mlir
    ? point.index : undefined;
  const capturedSchedule = record(point?.schedule);
  const motion = capturedSchedule.motion_events;
  const motionPoint = run.action === "compile" && run.execution?.mode === "simulator" && inputRevision &&
    point && !capturedSchedule.truncated && Array.isArray(motion) && motion.length > 0 && record(point.artifacts).scheduled_mlir
    ? point.index : undefined;
  const downloadPoint = motionPoint ?? portablePoint;
  const canExport = !browserRuntime && run.status === "succeeded" &&
    (motionPoint !== undefined || (canReproduce && (portable || portablePoint !== undefined)));
  const canArchive = browserRuntime && run.status === "succeeded" && canReproduce;

  function openRun(id: string) {
    const params = new URLSearchParams({ run: id });
    const workingRecipe = search.get("recipe");
    if (workingRecipe !== null) params.set("recipe", workingRecipe);
    return { pathname: "/run", search: params.toString(), hash: "recorded-run" };
  }

  async function updateRun(action: Action) {
    if (disabled || pending) return;
    setError(undefined);
    setPending(action);
    try {
      if (action === "download" || action === "archive") {
        const payload = action === "archive"
          ? await rpc<string>("export_browser_recording", { id: run.id, index: point?.index })
          : JSON.stringify(await rpc<PortableExperiment>("export_browser_run", {
            id: run.id, input_revision: inputRevision, ...(downloadPoint !== undefined && { index: downloadPoint }),
          }));
        const url = URL.createObjectURL(new Blob([payload], { type: "application/json" }));
        const link = document.createElement("a");
        link.href = url;
        const pointSuffix = action === "archive" || downloadPoint === undefined ? "" : `-point-${downloadPoint + 1}`;
        const kind = action === "archive" ? "recorded-run" : motionPoint === undefined ? "experiment" : "motion";
        link.download = `pulse-${kind}-${run.id.slice(0, 12)}${pointSuffix}.json`;
        link.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        return;
      } else if (action === "reproduce") {
        const result = await rpc<{ id: string }>("reproduce_run", { id: run.id, input_revision: inputRevision });
        setSubmitted(result.id);
      } else {
        await rpc("cancel_run", { id: run.id });
      }
      refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setPending(undefined);
    }
  }

  if (!canReproduce && !canExport && !run.reproduced_from) return null;

  return <div className="space-y-2 border-t border-[var(--border)] pt-3 text-xs">
    {run.reproduced_from && <p className="break-words">
      Reproduced from <Link to={openRun(run.reproduced_from)} title={run.reproduced_from}
        aria-label={`Inspect source run ${run.reproduced_from.slice(0, 12)}`}
        className="font-mono text-[var(--accent)] underline underline-offset-2">{run.reproduced_from.slice(0, 12)}</Link>
    </p>}
    {canReproduce && <p id={note} className="text-[var(--muted)]">
      Reproduce this simulation with its captured recipe, source, profiles, and point bindings. It uses the available toolchain and dependencies.
    </p>}
    {canExport && motionPoint !== undefined && <p id={note} className="text-[var(--muted)]">
      Open this compile-only capture in the browser to inspect the recorded motion schedule.
    </p>}
    <div className="flex flex-wrap gap-2">
      {(canReproduce || canCancel) && <button type="button" disabled={disabled || Boolean(pending)} aria-describedby={canReproduce ? note : undefined}
        className="pl-button"
        onClick={() => void updateRun(canReproduce ? "reproduce" : "cancel")}>
        {canReproduce ? pending === "reproduce" ? "Starting simulation…" : "Reproduce simulation"
          : pending === "cancel" ? "Cancelling simulation…" : "Cancel reproduced simulation"}
      </button>}
      {canExport && <button type="button" disabled={disabled || Boolean(pending)} aria-describedby={motionPoint === undefined ? undefined : note}
        className="pl-button"
        onClick={() => void updateRun("download")}>{pending === "download" ? "Preparing download…"
          : motionPoint !== undefined ? "Download browser motion capture"
            : portablePoint === undefined ? "Download browser experiment" : `Download browser point ${portablePoint + 1}`}</button>}
      {canArchive && <button type="button" disabled={disabled || Boolean(pending)} className="pl-button"
        onClick={() => void updateRun("archive")}>
        {pending === "archive" ? "Preparing download…" : "Download recorded run"}
      </button>}
    </div>
    {canArchive && <p className="text-[var(--muted)]">The recording includes this run’s captured inputs and outputs. Reopen it with Share → Open bundle.</p>}
    {submitted && <p role="status">Reproduction submitted. <Link to={openRun(submitted)}
      className="text-[var(--accent)] underline underline-offset-2">Inspect new run</Link></p>}
    {error && <p role="alert" className="break-words text-[var(--danger)]">{error}</p>}
  </div>;
}
