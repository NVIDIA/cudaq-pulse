// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { browserRuntime, labRoot } from "./runtimeMode";

export class PulseRpcError extends Error {
  constructor(message: string, readonly code?: string) {
    super(message);
    this.name = "PulseRpcError";
  }
}

export const workspaceId = new URLSearchParams(window.location.search).get("workspace");

export function scopedUrl(path: string) {
  const url = new URL(path, window.location.origin);
  if (browserRuntime && url.origin === window.location.origin && url.pathname === "/artifact") {
    return labRoot() + "#/artifact" + url.search;
  }
  if (workspaceId !== null && url.origin === window.location.origin && !url.searchParams.has("workspace")) {
    url.searchParams.set("workspace", workspaceId);
  }
  return url.origin === window.location.origin ? url.pathname + url.search + url.hash : url.href;
}

export async function rpc<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  if (browserRuntime) {
    const { browserRpc } = await import("./browser/workspace");
    return await browserRpc(method, params) as T;
  }
  const response = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(workspaceId === null ? { method, params } : { method, params, workspace: workspaceId }),
  });
  const payload = await response.json() as { result?: T; error?: { message?: string; code?: string } };
  if (!response.ok || payload.error) {
    throw new PulseRpcError(payload.error?.message ?? `Pulse Lab returned HTTP ${response.status}.`, payload.error?.code);
  }
  return payload.result as T;
}
