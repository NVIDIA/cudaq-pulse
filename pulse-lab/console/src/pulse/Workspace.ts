// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from "react";
import type { Location } from "react-router-dom";
import { NAV_TABS, resolveDeviceCategory } from "../config/navigation";
import { PulseRpcError, rpc, workspaceId } from "./rpc";
import { browserRuntime, labRoot } from "./runtimeMode";

export interface Workspace {
  name: string;
  root: string;
  default_recipe?: string;
  default_calibration_recipe?: string;
  share_error?: string;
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

export function workspaceUrl(project: Pick<WorkspaceEntry, "id" | "starter">, from?: WorkspacePage) {
  const route = NAV_TABS.find(tab => tab.to === from?.pathname)?.to ?? "/";
  const params = new URLSearchParams();
  if (route === "/device" && from) {
    const category = resolveDeviceCategory(from.search, from.hash);
    if (category !== "all") params.set("category", category);
  }
  if (route === "/run" && browserRuntime && project.starter) params.set("preview", "starter");
  const query = params.size ? `?${params}` : "";
  return `${labRoot()}?${new URLSearchParams({ workspace: project.id })}#${route}${query}`;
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
