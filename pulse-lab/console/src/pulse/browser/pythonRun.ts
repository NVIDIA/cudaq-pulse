// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RecipeFile, SweepRun } from "../../components/sweeps/sweepData";
import { rpc, workspaceId } from "../rpc";
import { waitForRunUpdate } from "../runUpdates";
import { portableExperiment } from "./portable";

type Action = "compile" | "run";
interface RecordedPythonRun {
  id: string;
  action: Action;
  point: number;
}

interface HostMessage {
  id: number;
  method: string;
  payload: string;
}

type ScriptOutput = { output: string; error?: string };
type ScriptReport = ScriptOutput & { runs: RecordedPythonRun[] };

async function waitForRun(id: string, checkOpen: () => void, signal: AbortSignal) {
  while (true) {
    checkOpen();
    const run = await rpc<SweepRun>("get_run", { id });
    checkOpen();
    if (run.status === "succeeded") return run;
    if (run.status !== "queued" && run.status !== "running") {
      throw new Error(run.error ?? `Pulse run ${run.status}.`);
    }
    await waitForRunUpdate(id, 75, signal);
  }
}

export function runPythonScript(source: string, path: string, signal: AbortSignal): Promise<ScriptReport> {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./pythonRun.worker.ts", import.meta.url), { type: "module" });
    const pending = new Set<string>();
    const runs: RecordedPythonRun[] = [];
    let closed = false;
    let hostCalls = 0;
    let timeout: ReturnType<typeof setTimeout>;

    function close() {
      if (closed) return;
      closed = true;
      clearTimeout(timeout);
      signal.removeEventListener("abort", abort);
      window.removeEventListener("pagehide", leavePage);
      worker.terminate();
      for (const id of pending) void rpc("cancel_run", { id }).catch(() => undefined);
    }

    function abort() { close(); reject(signal.reason); }
    function leavePage() { close(); reject(new DOMException("The workspace closed.", "AbortError")); }

    function armTimeout() {
      if (!closed && !hostCalls) {
        timeout = setTimeout(() => {
          close();
          resolve({ output: "", error: "Python did not finish within 45 seconds outside a Pulse Lab request.", runs });
        }, 45_000);
      }
    }

    function checkOpen() {
      signal.throwIfAborted();
      if (closed) throw new DOMException("The Python script ended.", "AbortError");
      if (new URLSearchParams(location.search).get("workspace") !== workspaceId) {
        throw new Error("The Python script's workspace changed.");
      }
    }

    signal.addEventListener("abort", abort, { once: true });
    window.addEventListener("pagehide", leavePage, { once: true });

    async function execute(action: Action, experiment: unknown) {
      const document = portableExperiment(experiment);
      if (document.recipe.routine.kind !== "mlir") throw new Error("The Python API takes Pulse MLIR source.");
      const { path: recipePath } = await rpc<{ path: string }>("import_browser_experiment", { payload: JSON.stringify(document) });
      checkOpen();
      return executeRecipe(action, recipePath);
    }

    async function executeRecipe(action: Action, recipePath: unknown, revision?: unknown, pointIndex?: unknown) {
      const file = await rpc<RecipeFile>("read_recipe", { path: recipePath });
      checkOpen();
      const { id } = await rpc<SweepRun>("submit", {
        path: file.path, revision: revision ?? file.revision, action, point_index: pointIndex,
        python_script: { path, text: source },
      });
      pending.add(id);
      try {
        checkOpen();
        const recorded = await waitForRun(id, checkOpen, signal);
        runs.push({ id, action, point: recorded.point_index ?? 0 });
        return recorded;
      } catch (error) {
        if (closed || new URLSearchParams(location.search).get("workspace") !== workspaceId) {
          void rpc("cancel_run", { id }).catch(() => undefined);
        }
        throw error;
      } finally {
        pending.delete(id);
      }
    }

    function isSimulation(id: unknown) {
      return runs.some(run => run.action === "run" && run.id === id);
    }

    async function reply({ id, method, payload }: HostMessage) {
      clearTimeout(timeout);
      hostCalls++;
      try {
        checkOpen();
        const args = JSON.parse(payload) as Record<string, unknown>;
        let result: unknown;
        if (method === "read") {
          const file = await rpc<{ text: string }>("read_file", { path: args.path });
          result = file.text;
        } else if (method === "execute" && (args.action === "compile" || args.action === "run")) {
          result = await execute(args.action, args.experiment);
        } else if (method === "execute_recipe" && (args.action === "compile" || args.action === "run")) {
          if (typeof args.path !== "string" || !args.path.endsWith(".lab.json")) {
            throw new Error("Choose a saved .lab.json experiment in this workspace.");
          }
          result = await executeRecipe(args.action, args.path, args.revision, args.index);
        } else if (method === "point" && runs.some(run => run.id === args.id)) {
          result = await rpc("get_point", { id: args.id, index: args.index });
        } else if (method === "compare" && isSimulation(args.first) && isSimulation(args.second)) {
          result = await rpc("compare_runs", { first: args.first, second: args.second });
        } else if (method === "artifact" && runs.some(run => run.id === args.id)) {
          const artifact = await rpc<{ text: string }>("read_artifact", { id: args.id, name: args.name, index: args.index });
          result = artifact.text;
        } else {
          throw new Error("This operation is unavailable from a Pulse Lab Python script.");
        }
        checkOpen();
        worker.postMessage({ id, result: JSON.stringify(result) });
      } catch (error) {
        if (!closed) worker.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
      } finally {
        hostCalls--;
        armTimeout();
      }
    }

    worker.onmessage = ({ data }: MessageEvent<HostMessage | ScriptOutput>) => {
      if ("method" in data) { void reply(data); return; }
      try {
        checkOpen();
        resolve({ ...data, runs });
      } catch (error) {
        reject(error);
      } finally {
        close();
      }
    };
    worker.onerror = event => { close(); reject(new Error(event.message || "Could not start browser Python.")); };
    armTimeout();
    worker.postMessage({ source, path, base: new URL(import.meta.env.BASE_URL, location.href).href });
  });
}
