// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import StarterDetectorPanel from "../StarterDetectorPanel";
import { starterDetectorFixture } from "../starterDetectors";
import { isPlanarLattice, plaquettes, roundFaults } from "./geometry";

const open = (starter = "transmons") => render(<StarterDetectorPanel fixture={starterDetectorFixture(starter)!} />);

afterEach(() => { vi.useRealTimers(); });

describe("QEC detector panel", () => {
  it("steps rounds with the transport and scrubber", () => {
    open();
    expect(screen.getByRole("status")).toHaveTextContent("Data fault · X on q4 · 2 detector events");
    fireEvent.click(screen.getByRole("button", { name: "Next round" }));
    expect(screen.getByRole("status")).toHaveTextContent("Readout fault · Z0 outcome flips · 1 detector event");
    expect(screen.getByRole("button", { name: "Round 3" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Last round" }));
    expect(screen.getByRole("button", { name: "Next round" })).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(screen.getByRole("button", { name: "First round" }));
    expect(screen.getByRole("slider", { name: "Round scrubber" })).toHaveValue("1");
    fireEvent.change(screen.getByRole("slider", { name: "Round scrubber" }), { target: { value: "2" } });
    expect(screen.getByRole("button", { name: "Round 2" })).toHaveAttribute("aria-pressed", "true");
  });

  it("plays rounds at the chosen speed and stops at the last round", () => {
    vi.useFakeTimers();
    open();
    fireEvent.change(screen.getByRole("combobox", { name: "Playback speed" }), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: "Play rounds" }));
    expect(screen.getByRole("button", { name: "Pause rounds" })).toBeInTheDocument();
    act(() => { vi.advanceTimersByTime(600); });
    expect(screen.getByRole("button", { name: "Round 3" })).toHaveAttribute("aria-pressed", "true");
    act(() => { vi.advanceTimersByTime(600); });
    expect(screen.getByRole("button", { name: "Round 4" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Play rounds" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Play rounds" }));
    expect(screen.getByRole("button", { name: "Round 1" })).toHaveAttribute("aria-pressed", "true");
  });

  it("navigates rounds from the keyboard and selects checks on the diagram", () => {
    open();
    const check = screen.getByRole("button", { name: "Select check Z2 on diagram" });
    fireEvent.keyDown(check, { key: "Enter" });
    expect(check).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Inspect check Z2" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.keyDown(check, { key: "ArrowRight" });
    expect(screen.getByRole("button", { name: "Round 3" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.keyDown(check, { key: "Home" });
    expect(screen.getByRole("button", { name: "Round 1" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.keyDown(screen.getByRole("table", { name: "Simulated detector syndromes" }), { key: " " });
    expect(screen.getByRole("button", { name: "Pause rounds" })).toBeInTheDocument();
  });

  it("selects a round and check from the detector history", () => {
    open();
    fireEvent.click(screen.getByRole("button", { name: "Round 3 check Z0: syndrome 1, detector event" }));
    expect(screen.getByRole("status")).toHaveTextContent("Readout fault · Z0 outcome flips");
    expect(screen.getByRole("button", { name: "Inspect check Z0" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "Round 4 check Z0: syndrome 0, detector event" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Round 1 check X0: syndrome 0, no event" })).toBeInTheDocument();
  });

  it("injects user faults on the current round and clears them", () => {
    open();
    fireEvent.click(screen.getByRole("button", { name: "Round 1" }));
    const toggle = screen.getByRole("button", { name: "Inject faults" });
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByRole("img", { name: "q0, data qubit 0 in this check" })).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByRole("button", { name: "q0, data qubit 0 in this check" }));
    expect(screen.getByRole("button", { name: "q0, data qubit 0 in this check, injected X fault" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Reference outcomes + user-injected faults · 1 detector event");
    expect(screen.getByRole("button", { name: "Round 1 check Z1: syndrome 1, detector event" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Round 1 check X0: syndrome 0, no event" })).toBeInTheDocument();
    expect(screen.getByText(/not part of the recorded example/)).toHaveTextContent("X on q0");

    fireEvent.keyDown(screen.getByRole("button", { name: "q0, data qubit 0 in this check, injected X fault" }), { key: "Enter" });
    expect(screen.getByRole("button", { name: "Round 1 check X0: syndrome 1, detector event" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Round 1 check Z1: syndrome 0, no event" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Select check Z0 on diagram" }));
    expect(screen.getByRole("button", { name: "Round 1 check Z0: syndrome 1, detector event" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("2 detector events");

    fireEvent.click(screen.getByRole("button", { name: "Clear faults" }));
    expect(screen.getByRole("status")).toHaveTextContent("Reference outcomes · 0 detector events");
    expect(screen.getByRole("button", { name: "Round 1 check Z1: syndrome 0, no event" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "q0, data qubit 0" })).toBeInTheDocument();
    expect(screen.queryByText(/not part of the recorded example/)).not.toBeInTheDocument();
  });
});

describe("QEC lattice geometry", () => {
  it.each([["transmons", true], ["neutral-atoms", false], ["cat-qubits", false]])("draws a plaquette for every %s check", (starter, planar) => {
    const fixture = starterDetectorFixture(starter)!;
    expect(isPlanarLattice(fixture)).toBe(planar);
    const shapes = plaquettes(fixture);
    expect(shapes.map(shape => shape.check.id)).toEqual(fixture.checks.map(check => check.id));
    for (const shape of shapes) expect(shape.path).toMatch(/^M[^N]+Z$/);
  });

  it("accumulates data faults and reports this round's readout fault", () => {
    const fixture = starterDetectorFixture("transmons")!;
    expect(roundFaults(fixture, 0).data.size).toBe(0);
    expect([...roundFaults(fixture, 1).data.get(4)!]).toEqual(["X"]);
    expect(roundFaults(fixture, 1).introduced).toBe(4);
    expect(roundFaults(fixture, 2)).toMatchObject({ measurement: "Z0", introduced: undefined });
  });
});
