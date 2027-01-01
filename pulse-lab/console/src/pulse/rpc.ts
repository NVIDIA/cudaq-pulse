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
  const hint = "Check that the service is running and that this page was opened from it.";
  const body = JSON.stringify(workspaceId === null ? { method, params } : { method, params, workspace: workspaceId });
  let response: Response;
  try {
    response = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
  } catch {
    throw new PulseRpcError(`Cannot reach the Pulse Lab service. ${hint}`);
  }
  let payload: { result?: T; error?: { message?: string; code?: string } };
  try {
    payload = await response.json();
  } catch {
    const contentType = response.headers.get("content-type")?.split(";")[0].trim();
    const status = `HTTP ${response.status}${contentType ? ` (${contentType})` : ""}`;
    throw new PulseRpcError(`Pulse Lab service returned ${status} instead of JSON. ${hint}`);
  }
  if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
    throw new PulseRpcError(`Pulse Lab service returned an invalid RPC response (HTTP ${response.status}). ${hint}`);
  }
  if (!response.ok || payload.error) {
    throw new PulseRpcError(payload.error?.message ?? `Pulse Lab returned HTTP ${response.status}.`, payload.error?.code);
  }
  return payload.result as T;
}
