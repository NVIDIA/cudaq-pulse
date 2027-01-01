// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, expect, it, vi } from "vitest";
import { PulseRpcError, rpc } from "./rpc";

vi.mock("./runtimeMode", () => ({ browserRuntime: false, labRoot: () => "/" }));

afterEach(() => { vi.unstubAllGlobals(); });

it("returns the result of a successful JSON response", async () => {
  const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ result: [1, 2] })));
  vi.stubGlobal("fetch", fetch);
  await expect(rpc<number[]>("list_starters", { limit: 2 })).resolves.toEqual([1, 2]);
  expect(fetch).toHaveBeenCalledWith("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ method: "list_starters", params: { limit: 2 } }),
  });
});

it.each([200, 400])("preserves a service error and its code (HTTP %s)", async (status) => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
    error: { message: "Workspace not found", code: "workspace_not_found" },
  }), { status })));
  const error = await rpc("workspace").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error).toMatchObject({ message: "Workspace not found", code: "workspace_not_found" });
});

const nonJsonCases: [number, string, string][] = [
  [404, "text/plain", "The server is unavailable"],
  [502, "text/html; charset=utf-8", "<html>Bad gateway</html>"],
  [200, "application/json", "not valid JSON"],
];

it.each(nonJsonCases)("explains non-JSON responses (HTTP %s)", async (status, contentType, body) => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, {
    status, headers: { "Content-Type": contentType },
  })));
  const error = await rpc("list_starters").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error.message).toContain(`HTTP ${status} (${contentType.split(";")[0]}) instead of JSON`);
  expect(error.message).toContain("Check that the service is running");
  expect(error.message).not.toContain("Unexpected token");
});

it("explains a rejected fetch", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  const error = await rpc("list_starters").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error.message).toContain("Cannot reach the Pulse Lab service");
  expect(error.message).toContain("Check that the service is running");
});

it("explains an empty response without a content type", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
  const error = await rpc("list_starters").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error.message).toContain("HTTP 204 instead of JSON");
});

it.each(["null", "[]", '"not an RPC response"'])("explains an invalid JSON envelope (%s)", async (body) => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
  const error = await rpc("list_starters").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error.message).toContain("invalid RPC response (HTTP 200)");
});

it("preserves the HTTP fallback for a JSON error without a message", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { code: "unavailable" } }), { status: 503 })));
  const error = await rpc("list_starters").catch(cause => cause);
  if (!(error instanceof PulseRpcError)) {
    throw new Error("Expected a PulseRpcError");
  }
  expect(error).toMatchObject({ message: "Pulse Lab returned HTTP 503.", code: "unavailable" });
});
