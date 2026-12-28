// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { rpc } from "../rpc";
import { captureRustRecorder } from "./rustRecorder";

const button = "min-h-8 rounded border border-[var(--border)] px-3 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const field = "min-h-8 min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2";

export default function RustRecorderImport({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const active = useRef<AbortController>();
  const navigate = useNavigate();
  const [file, setFile] = useState<File>();
  const [cycles, setCycles] = useState("8");
  const [phase, setPhase] = useState<"recording" | "importing">();
  const [error, setError] = useState("");

  useLayoutEffect(() => {
    const panel = dialog.current;
    if (!panel) return;
    panel.showModal();
    return () => {
      active.current?.abort();
      panel.close();
    };
  }, []);

  function close() {
    active.current?.abort();
    dialog.current?.close();
    onClose();
  }

  async function importRecorder(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setPhase("recording");
    setError("");
    try {
      const captured = await captureRustRecorder(file, Number(cycles), controller.signal);
      controller.signal.throwIfAborted();
      setPhase("importing");
      const name = file.name.replace(/\.wasm$/i, "").trim().slice(0, 120) || "Rust recorder";
      const document = {
        format: "cudaq-pulse.lab.experiment/1",
        source: captured.source,
        recipe: {
          version: 1, name, target: captured.target, backend: "simulator",
          shots: 0, axes: [], parameters: captured.parameters,
          routine: { kind: "mlir", source: "recorded-rust.mlir", entry: "main", options: captured.options },
        },
      };
      const imported = await rpc<{ path: string }>("import_browser_experiment", { payload: JSON.stringify(document) });
      dialog.current?.close();
      onClose();
      navigate(`/run?${new URLSearchParams({ recipe: imported.path })}`);
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      active.current = undefined;
      setPhase(undefined);
    }
  }

  return (
    <dialog ref={dialog} aria-label="Import precompiled Rust recorder"
      onCancel={event => {
        event.preventDefault();
        if (phase !== "importing") close();
      }}
      className="m-auto w-[calc(100%-2rem)] max-w-lg space-y-4 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4 text-[var(--text)] backdrop:bg-black/60">
      <h2 className="text-sm font-semibold">Import precompiled Rust recorder</h2>
      <p className="text-xs text-[var(--muted)]">
        Choose a local Wasm recorder built with the Pulse Lab Rust recorder contract. Its captured Pulse MLIR can be compiled and simulated in this workspace.
      </p>
      <form className="space-y-3 text-xs" onSubmit={event => void importRecorder(event)}>
        <label className="grid gap-1">Precompiled Rust Wasm
          <input type="file" className={field} accept=".wasm,application/wasm" required disabled={!!phase}
            onChange={event => setFile(event.currentTarget.files?.[0])} />
        </label>
        <label className="grid gap-1">Recording duration in cycles
          <input type="number" className={field} min={1} max={1024} step={1} required disabled={!!phase}
            value={cycles} onChange={event => setCycles(event.target.value)} />
        </label>
        {phase && <p role="status">{phase === "recording" ? "Capturing the recording…" : "Saving the Pulse MLIR experiment…"}</p>}
        {error && <p role="alert" className="break-words text-[var(--danger)]">{error}</p>}
        <div className="flex flex-wrap gap-2">
          <button type="submit" className={button} disabled={!file || !!phase}>Import recorder</button>
          <button type="button" className={button} disabled={phase === "importing"} onClick={close}>
            {phase === "recording" ? "Cancel capture" : "Close"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
