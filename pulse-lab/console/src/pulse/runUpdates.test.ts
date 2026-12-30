// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { notifyRunSettled, waitForRunUpdate } from "./runUpdates";

const runtime = vi.hoisted(() => ({ browserRuntime: true }));
vi.mock("./runtimeMode", () => runtime);

beforeEach(() => {
  runtime.browserRuntime = true;
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

it("wakes only the waiters for the completed browser run", async () => {
  const unrelated = vi.fn();
  const other = waitForRunUpdate("other", 300).then(unrelated);
  const compiler = waitForRunUpdate("compile", 300);
  const script = waitForRunUpdate("compile", 75);
  notifyRunSettled("compile");
  await Promise.all([compiler, script]);
  expect(unrelated).not.toHaveBeenCalled();
  expect(vi.getTimerCount()).toBe(1);
  await vi.advanceTimersByTimeAsync(300);
  await other;
});

it("keeps polling for native runs", async () => {
  runtime.browserRuntime = false;
  const ready = vi.fn();
  const pending = waitForRunUpdate("native", 300).then(ready);
  notifyRunSettled("native");
  await vi.advanceTimersByTimeAsync(299);
  expect(ready).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);
  await pending;
  expect(ready).toHaveBeenCalledOnce();
});

it("releases the pending wait on cancellation or unmount", async () => {
  const controller = new AbortController();
  const pending = waitForRunUpdate("run", 300, controller.signal);
  controller.abort();
  await pending;
  await waitForRunUpdate("run", 300, controller.signal);
  expect(vi.getTimerCount()).toBe(0);
});
