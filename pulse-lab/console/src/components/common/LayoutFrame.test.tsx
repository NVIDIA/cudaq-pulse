// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { afterAll, beforeAll, beforeEach, expect, it } from "vitest";
import LayoutFrame from "./LayoutFrame";

const originalResizeObserver = globalThis.ResizeObserver;
const originalScrollIntoView = HTMLElement.prototype.scrollIntoView;

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
  HTMLElement.prototype.scrollIntoView = function () {};
});

afterAll(() => {
  globalThis.ResizeObserver = originalResizeObserver;
  HTMLElement.prototype.scrollIntoView = originalScrollIntoView;
});

beforeEach(() => {
  document.title = "CUDA-Q Pulse Lab";
});

let finishRunLoad: () => void = () => {};

function RunView() {
  const navigate = useNavigate();
  return <section>
    <h1>Run</h1>
    <button type="button" onClick={() => navigate("/run?point=2")}>Point 2</button>
    <button type="button" onClick={() => navigate(-1)}>Back</button>
    <h2 id="results">Results</h2>
  </section>;
}

const LazyRun = lazy(() => new Promise<{ default: typeof RunView }>(resolve => {
  finishRunLoad = () => resolve({ default: RunView });
}));

function CompilerView() {
  const navigate = useNavigate();
  return <section>
    <h1>Compiler</h1>
    <button type="button" onClick={() => navigate("/run")}>Run it</button>
    <button type="button" onClick={() => navigate("/run#results")}>See results</button>
    <button type="button" onClick={() => navigate("/run#missing")}>See a missing section</button>
  </section>;
}

/** Keeps the Compiler mounted and hidden on other views, as the app does. */
function Views({ lazyRun }: { lazyRun: boolean }) {
  const { pathname } = useLocation();
  return <LayoutFrame topbar={<div />}>
    <div hidden={pathname !== "/"}><CompilerView /></div>
    <Suspense fallback={<p>Loading view</p>}>
      <Routes>
        <Route path="/" element={null} />
        <Route path="/run" element={lazyRun ? <LazyRun /> : <RunView />} />
      </Routes>
    </Suspense>
  </LayoutFrame>;
}

function renderAt(path: string, lazyRun = false) {
  return render(<MemoryRouter initialEntries={[path]}><Views lazyRun={lazyRun} /></MemoryRouter>);
}

it("names the view in the title and leaves focus alone on first render", () => {
  renderAt("/");
  expect(document.title).toBe("Compiler · Pulse Lab");
  expect(document.activeElement).toBe(document.body);
});

it("focuses main while the destination loads, and the load does not move focus again", async () => {
  renderAt("/", true);
  fireEvent.click(screen.getByRole("button", { name: "Run it" }));
  expect(document.title).toBe("Run · Pulse Lab");
  expect(document.activeElement).toBe(document.getElementById("main-content"));
  await act(async () => finishRunLoad());
  await screen.findByRole("heading", { name: "Run" });
  expect(document.activeElement).toBe(document.getElementById("main-content"));
});

it("focuses the shown view's heading, not the hidden Compiler's, and Back returns", () => {
  renderAt("/");
  fireEvent.click(screen.getByRole("button", { name: "Run it" }));
  expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Run" }));
  fireEvent.click(screen.getByRole("button", { name: "Back" }));
  expect(document.title).toBe("Compiler · Pulse Lab");
  expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Compiler" }));
});

it("keeps focus when only the query changes", () => {
  renderAt("/run");
  const point = screen.getByRole("button", { name: "Point 2" });
  point.focus();
  fireEvent.click(point);
  expect(document.activeElement).toBe(point);
});

it("moves on to a linked section in another view once it is found", async () => {
  renderAt("/");
  fireEvent.click(screen.getByRole("button", { name: "See results" }));
  await waitFor(() => expect(document.activeElement).toBe(document.getElementById("results")));
});

it("keeps focus on the view when a linked section is not there", async () => {
  renderAt("/");
  fireEvent.click(screen.getByRole("button", { name: "See a missing section" }));
  await act(() => new Promise(resolve => requestAnimationFrame(resolve)));
  expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Run" }));
});

it("focuses the section a deep link names", async () => {
  renderAt("/run#results");
  await waitFor(() => expect(document.activeElement).toBe(document.getElementById("results")));
});
