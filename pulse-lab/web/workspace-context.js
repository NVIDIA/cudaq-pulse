// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const workspaceId = new URLSearchParams(window.location.search).get("workspace");

export function rpcBody(method, params) {
  return JSON.stringify(workspaceId === null ? {method, params} : {method, params, workspace: workspaceId});
}

export function scopedUrl(path) {
  const url = new URL(path, window.location.origin);
  if (workspaceId !== null && url.origin === window.location.origin && !url.searchParams.has("workspace")) {
    url.searchParams.set("workspace", workspaceId);
  }
  return url.origin === window.location.origin ? url.pathname + url.search + url.hash : url.href;
}
