// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import RecordedIqScatter from "./RecordedIqScatter";
import type { RecordedArtifact } from "./recordedTypes";

const measurements = [
  { readout: 0, qudit: 0, iteration: [], start_ns: 10, end_ns: 310 },
  { readout: 1, qudit: 2, iteration: [1], start_ns: 400, end_ns: 700 },
  { readout: 2, qudit: 2, iteration: [2], start_ns: 800, end_ns: 1100 },
];

function artifact(shots: unknown): RecordedArtifact {
  const text = JSON.stringify({ format: "pulse-lab.readout-iq/1", measurements, shots });
  return { name: "iq_samples", encoding: "utf-8", size: text.length, text };
}

describe("recorded IQ samples", () => {
  beforeEach(() => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  });
  afterEach(() => { vi.unstubAllGlobals(); });

  it("switches measurement columns without counting skipped shots as IQ points", () => {
    const data = artifact([[[0.13, -0.47, 0], [0.55, 0.2, 1], null], [null, [0.3, 0.1, 2], null]]);
    render(<RecordedIqScatter artifact={data} loading={false} download="/artifact?name=iq_samples" />);
    expect(screen.getByText("CUDA-Q Pulse CPU simulation")).toBeVisible();
    expect(screen.getByRole("link", { name: "Download IQ samples" })).toHaveAttribute("href", "/artifact?name=iq_samples");
    expect(screen.getByRole("img", { name: "I and Q scatter for measurement 1" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("1 recorded · 1 skipped");
    expect(within(screen.getByRole("list", { name: "Reported levels" })).getByText("Level 0 · 1")).toBeVisible();

    fireEvent.change(screen.getByLabelText("Measurement"), { target: { value: "1" } });
    expect(screen.getByRole("img", { name: "I and Q scatter for measurement 2" })).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("2 recorded · 0 skipped");
    expect(screen.getByText("Level 1 · 1")).toBeVisible();
    expect(screen.getByText("Level 2 · 1")).toBeVisible();

    fireEvent.change(screen.getByLabelText("Measurement"), { target: { value: "2" } });
    expect(screen.getByRole("status")).toHaveTextContent("0 recorded · 2 skipped");
    expect(screen.getByText("No IQ samples were recorded for this measurement.")).toBeVisible();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("does not plot malformed or misaligned records", () => {
    const badArtifact = artifact([[[0.13, -0.47, 0]], [null, ["bad", 0.1, 2], null]]);
    render(<RecordedIqScatter artifact={badArtifact} loading={false} />);
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
    expect(screen.getByText("IQ samples cannot be plotted from this export.")).toBeVisible();
  });
});
