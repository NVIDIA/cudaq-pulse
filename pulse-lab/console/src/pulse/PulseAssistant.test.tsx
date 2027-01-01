// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";
import PulseAssistant from "./PulseAssistant";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));

const id = "a".repeat(32);
const path = "experiments/drive.lab.json";

function CurrentUrl() {
  const { pathname, search } = useLocation();
  return <span data-testid="url">{pathname}{search}</span>;
}

function show(proposal: object) {
  vi.mocked(rpc).mockImplementation(async (method) => {
    if (method === "agent_list") return [];
    if (method === "list_recipes") return [{ path, name: "Drive" }];
    if (method === "agent_status") return { id, path, state: "prepared", summary: "Sweep change", diff: "-7\n+5", ...proposal };
    if (method === "agent_apply") return { revision: "applied-revision" };
    if (method === "submit") return { id: "new-session" };
    throw new Error(`Unexpected RPC ${method}`);
  });
  const onApplied = vi.fn();
  const onNavigate = vi.fn();
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <PulseAssistant requestedProposal={id} onApplied={onApplied} onNavigate={onNavigate} />
    <CurrentUrl />
  </MemoryRouter>);
  return { onApplied, onNavigate };
}

beforeEach(() => { vi.mocked(rpc).mockReset(); });

it("applies the review with its actual RPC key and simulates the exact saved revision only after a separate action", async () => {
  const { onApplied, onNavigate } = show({ recipe: {}, preflight: { backend: "simulator", point_count: 5 } });
  fireEvent.click(await screen.findByRole("button", { name: "Apply reviewed change" }));
  const launch = await screen.findByRole("button", { name: "Simulate updated recipe" });
  expect(rpc).toHaveBeenCalledWith("agent_apply", { id });
  expect(onApplied).toHaveBeenCalledOnce();
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());

  fireEvent.click(launch);
  await waitFor(() => expect(screen.getByTestId("url")).toHaveTextContent("run=new-session"));
  expect(rpc).toHaveBeenCalledWith("submit", { path, revision: "applied-revision", action: "run" });
  expect(onNavigate).toHaveBeenCalledOnce();
});

it("takes hardware recipes to the usual run review instead of submitting directly", async () => {
  show({ recipe: { backend: "hardware:reviewed" } });
  fireEvent.click(await screen.findByRole("button", { name: "Apply reviewed change" }));
  const link = await screen.findByRole("link", { name: "Open hardware run review" });
  expect(link).toHaveAttribute("href", "/run?recipe=experiments%2Fdrive.lab.json#run");
  expect(screen.queryByRole("button", { name: "Simulate updated recipe" })).toBeNull();
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
});

it("opens a source proposal in Compiler without treating it as a recipe", async () => {
  show({ path: "routines/drive.py", source_text: "def main(): pass" });
  expect(await screen.findByRole("link", { name: "Open source" })).toHaveAttribute("href", "/?source=routines%2Fdrive.py");
  expect(screen.queryByRole("link", { name: "Open sweep builder" })).toBeNull();
});

it("reopens a native proposal by URL after reload without preparing or applying it again", async () => {
  const prepared = { id, path, state: "prepared", summary: "Sweep change", diff: "-7\n+5", recipe: {} };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_recipes") return [{ path, name: "Drive" }];
    if (method === "agent_list") return [];
    if (method === "read_recipe") return { revision: "start" };
    if (method === "agent_propose" || method === "agent_status") return prepared;
    throw new Error(`Unexpected RPC ${method}`);
  });
  function RoutedAssistant() {
    const { search } = useLocation();
    const requestedProposal = new URLSearchParams(search).get("proposal") ?? undefined;
    return <PulseAssistant requestedProposal={requestedProposal} onApplied={vi.fn()} onNavigate={vi.fn()} />;
  }
  function openPath(route: string) {
    return render(<MemoryRouter initialEntries={[route]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <RoutedAssistant />
      <CurrentUrl />
    </MemoryRouter>);
  }
  const original = openPath("/run#measurements");
  const prompt = await screen.findByLabelText("Propose a sweep change");
  fireEvent.change(prompt, { target: { value: "Set amplitude from 0 to 1 with 5 points" } });
  await waitFor(() => expect(screen.getByRole("button", { name: "Prepare proposal" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Prepare proposal" }));
  expect(await screen.findByText(id)).toBeInTheDocument();
  await waitFor(() => expect(screen.getByTestId("url")).toHaveTextContent(`/run?proposal=${id}`));
  const route = screen.getByTestId("url").textContent!;
  original.unmount();

  openPath(route);
  expect(await screen.findByRole("button", { name: "Apply reviewed change" })).toBeEnabled();
  expect(rpc).toHaveBeenCalledWith("agent_status", { id });
  expect(vi.mocked(rpc).mock.calls.filter(([method]) => method === "agent_propose")).toHaveLength(1);
  expect(rpc).not.toHaveBeenCalledWith("agent_apply", expect.anything());
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
});
