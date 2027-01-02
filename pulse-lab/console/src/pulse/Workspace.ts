// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from "react";
import type { Location } from "react-router-dom";
import { NAV_TABS, resolveDeviceCategory } from "../config/navigation";
import { PulseRpcError, rpc, workspaceId } from "./rpc";
import { browserRuntime, labRoot } from "./runtimeMode";
import type { WorkspaceBundle } from "./workspaceTransfer";

export interface Workspace {
  name: string;
  root: string;
  default_recipe?: string;
  default_calibration_recipe?: string;
  share_error?: string;
  /** The sender's failed compile or run of the shared experiment, reproduced for the reader. */
  shared_failure?: { stage: "compile" | "run"; message: string };
  environment: Record<string, unknown>;
  hardware_backends?: Record<string, {
    host_environment?: string[];
    targets: string[];
    max_points: number;
    max_shots: number;
    max_total_shots?: number;
    source?: string;
  }>;
}

export interface WorkspaceEntry {
  id: string;
  name: string;
  root: string;
  starter?: string;
}

export interface WorkspaceIndex {
  default?: string | null;
  workspaces: WorkspaceEntry[];
}

export type WorkspacePage = Pick<Location, "pathname" | "search" | "hash">;

const recordedPointKey = (id: string) => `pulse-lab:${labRoot()}:recorded-point:${id}`;

export function rememberWorkspaceRunPoint(id: string, search: URLSearchParams) {
  if (!browserRuntime || !search.has("run") || search.has("share")) return;
  const point = search.get("point");
  const key = recordedPointKey(id);
  try {
    if (point === null || !/^\d+$/.test(point)) {
      sessionStorage.removeItem(key);
      return;
    }
    const saved = new URLSearchParams();
    for (const field of ["recipe", "run", "point", "view"]) {
      const value = search.get(field);
      if (value) saved.set(field, value);
    }
    sessionStorage.setItem(key, saved.toString());
  } catch {
    // Workspace switching is available when the browser blocks storage.
  }
}

export function workspaceUrl(project: Pick<WorkspaceEntry, "id" | "starter">, from?: WorkspacePage) {
  const route = NAV_TABS.find(tab => tab.to === from?.pathname)?.to ?? "/";
  const params = new URLSearchParams();
  const destination = `${labRoot()}?${new URLSearchParams({ workspace: project.id })}#${route}`;
  if (route === "/device" && from) {
    const category = resolveDeviceCategory(from.search, from.hash);
    if (category !== "all") params.set("category", category);
  }
  if (route === "/run" && browserRuntime) {
    try {
      const recordedPoint = sessionStorage.getItem(recordedPointKey(project.id));
      if (recordedPoint) return `${destination}?${recordedPoint}#recorded-run`;
    } catch {
      // Use the destination's default Run view without session storage.
    }
    if (project.starter) params.set("preview", "starter");
  }
  const query = params.size ? `?${params}` : "";
  return destination + query;
}

export function workspaceRecordingUrl(project: Pick<WorkspaceEntry, "id">, bundle: WorkspaceBundle) {
  if (!bundle.opening_run) return;
  const { id, point } = bundle.opening_run;
  const params = new URLSearchParams({ run: id });
  if (bundle.default_recipe) params.set("recipe", bundle.default_recipe);
  if (point !== undefined) params.set("point", String(point));
  return `${labRoot()}?${new URLSearchParams({ workspace: project.id })}#/run?${params}#recorded-run`;
}

export function usePulseWorkspace(sharedLink?: string) {
  const [workspace, setWorkspace] = useState<Workspace>();
  const [entries, setEntries] = useState<WorkspaceEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const selected = workspaceId;
  const request = useRef(0);

  const refresh = useCallback(async () => {
    const version = ++request.current;
    try {
      const registry = await rpc<WorkspaceIndex>("list_workspaces");
      if (version !== request.current) return;
      setEntries(registry.workspaces);
      if (selected === "" && !browserRuntime) throw new Error("The workspace address is incomplete. Choose a project to open it again.");
      const launcher = browserRuntime && selected === "";
      const project = !launcher && (selected || registry.default) ? await rpc<Workspace>("workspace") : undefined;
      if (version === request.current) {
        setWorkspace(project);
        if (project) {
          setEntries(registry.workspaces.map(entry => entry.root === project.root ? { ...entry, name: project.name } : entry));
        }
        setError("");
      }
    } catch (cause) {
      if (version === request.current) {
        if (browserRuntime && cause instanceof PulseRpcError && cause.code === "workspace_not_found") setWorkspace(undefined);
        setError(cause instanceof Error ? cause.message : "Unable to connect to Pulse Lab.");
      }
    } finally {
      if (version === request.current) setLoading(false);
    }
  }, [selected]);

  useEffect(() => {
    void refresh();
    window.addEventListener("focus", refresh);
    return () => {
      request.current++;
      window.removeEventListener("focus", refresh);
    };
  }, [refresh, sharedLink]);

  return { workspace, entries, loading, error, refresh };
}
