// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import RecordedIqScatter from "../components/controller/RecordedIqScatter";
import type { RecordedArtifact, RecordedRun } from "../components/controller/recordedTypes";
import { rpc } from "./rpc";

const StarterIqRecordingContext = createContext<(() => void) | undefined>(undefined);

export function StarterIqRecordingProvider({ open, children }: { open?: () => void; children: ReactNode }) {
  return <StarterIqRecordingContext.Provider value={open}>{children}</StarterIqRecordingContext.Provider>;
}

export function StarterIqRecordingButton({ children, className }: { children: ReactNode; className: string }) {
  const open = useContext(StarterIqRecordingContext);
  return open ? <button type="button" className={className} aria-haspopup="dialog" onClick={open}>{children}</button> : null;
}

export default function StarterIqRecording({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [recording, setRecording] = useState<{
    artifact: RecordedArtifact; download: string; origin?: RecordedRun["recorded_iq"];
  }>();
  const [error, setError] = useState("");

  useEffect(() => {
    const panel = dialog.current;
    if (!panel) return;
    const opener = document.activeElement;
    panel.showModal();
    return () => {
      panel.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    let active = true;
    let download: string | undefined;
    async function load() {
      const { id, point } = await rpc<{ id: string; point: number }>("open_starter_iq_recording");
      const [run, artifact] = await Promise.all([
        rpc<RecordedRun>("get_run", { id }),
        rpc<RecordedArtifact>("read_artifact", { id, index: point, name: "iq_samples" }),
      ]);
      if (!active) return;
      download = URL.createObjectURL(new Blob([artifact.text], { type: "application/json" }));
      setRecording({ artifact, download, origin: run.recorded_iq });
    }
    void load().catch(cause => {
      if (active) setError(cause instanceof Error ? cause.message : "The simulated recording could not be opened.");
    });
    return () => {
      active = false;
      if (download) URL.revokeObjectURL(download);
    };
  }, []);

  return <dialog ref={dialog} aria-labelledby="starter-iq-recording-title"
    className="fixed m-auto max-h-[90dvh] w-[calc(100%_-_2rem)] max-w-4xl overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4 text-[var(--text)] shadow-2xl backdrop:bg-black/60 sm:p-6"
    onCancel={event => { event.preventDefault(); onClose(); }}>
    <header className="mb-4 flex items-center justify-between gap-2">
      <h2 id="starter-iq-recording-title" className="text-lg font-semibold">Simulated I/Q recording</h2>
      <button type="button" className="pl-button pl-button--sm" onClick={onClose}>Close</button>
    </header>
    <RecordedIqScatter artifact={recording?.artifact} origin={recording?.origin} download={recording?.download}
      downloadName="simulated-transmon-iq-samples.json" loading={!recording && !error} error={error || undefined} />
  </dialog>;
}
