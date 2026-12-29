// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, expect, it, vi } from "vitest";
import { rememberWorkspaceRunPoint, workspaceRecordingUrl, workspaceUrl } from "./Workspace";
import { workspaceFormat } from "./workspaceTransfer";

const runtime = vi.hoisted(() => ({ browser: true }));
vi.mock("./runtimeMode", () => ({
  get browserRuntime() { return runtime.browser; },
  labRoot: () => runtime.browser ? "/cudaq-pulse/pulse-lab/" : "/",
}));

const starter = { id: "neutral-atoms", starter: "neutral-atoms" };
const project = { id: "saved project" };
const hosted = "/cudaq-pulse/pulse-lab/";

beforeEach(() => { runtime.browser = true; sessionStorage.clear(); });

it("opens either kind of workspace in Compiler from the launcher", () => {
  expect(workspaceUrl(starter)).toBe(hosted + "?workspace=neutral-atoms#/");
  expect(workspaceUrl(project)).toBe(hosted + "?workspace=saved+project#/");
});

it.each(["/", "/device", "/calibration", "/run"])("retains the %s page on switching and uses the destination workspace context", pathname => {
  const from = { pathname, search: "?recipe=old.lab.json&source=old.py&run=old&share=old", hash: "#old" };
  expect(workspaceUrl(project, from)).toBe(hosted + "?workspace=saved+project#" + pathname);
});

it("retains a selected Device category across workspaces", () => {
  const from = { pathname: "/device", search: "?category=control-system&recipe=old.lab.json", hash: "#control-composition" };
  expect(workspaceUrl(starter, from)).toBe(hosted + "?workspace=neutral-atoms#/device?category=control-system");
});

it("can preview a new browser starter from Run and keeps native Run separate", () => {
  const from = { pathname: "/run", search: "?run=old&point=4", hash: "#iq" };
  expect(workspaceUrl(starter, from)).toBe(hosted + "?workspace=neutral-atoms#/run?preview=starter");
  runtime.browser = false;
  expect(workspaceUrl(starter, from)).toBe("/?workspace=neutral-atoms#/run");
});

it("falls back to Compiler from a workspace-specific artifact page", () => {
  const from = { pathname: "/artifact", search: "?id=old", hash: "" };
  expect(workspaceUrl(starter, from)).toBe(hosted + "?workspace=neutral-atoms#/");
});

it("resumes a selected point within its own browser workspace", () => {
  const from = { pathname: "/run", search: "?run=other&point=0", hash: "#results" };
  rememberWorkspaceRunPoint(starter.id, new URLSearchParams({
    run: "saved-run", recipe: "experiment.lab.json", point: "75", view: "measurements", ignored: "setting",
  }));
  expect(workspaceUrl(starter, from)).toBe(
    hosted + "?workspace=neutral-atoms#/run?recipe=experiment.lab.json&run=saved-run&point=75&view=measurements#recorded-run",
  );
  expect(workspaceUrl(project, from)).toBe(hosted + "?workspace=saved+project#/run");
  rememberWorkspaceRunPoint(starter.id, new URLSearchParams({ run: "saved-run" }));
  expect(workspaceUrl(starter, from)).toBe(hosted + "?workspace=neutral-atoms#/run?preview=starter");
});

it("opens a transferred recording at the original point in its new workspace", () => {
  expect(workspaceRecordingUrl(project, {
    format: workspaceFormat, name: "Recorded Rabi experiment", default_recipe: "experiments/rabi.lab.json",
    files: [], opening_run: { id: "17b42c0c-5071-4d49-b744-cbf35c752504", point: 0 },
  })).toBe(hosted + "?workspace=saved+project#/run?run=17b42c0c-5071-4d49-b744-cbf35c752504&recipe=experiments%2Frabi.lab.json&point=0#recorded-run");
});
