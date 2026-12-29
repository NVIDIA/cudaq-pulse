// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import RecordedMeasurements from "./RecordedMeasurements";
import type { RecordedArtifact } from "./recordedTypes";

function artifact(text: string, encoding: RecordedArtifact["encoding"] = "utf-8"): RecordedArtifact {
  return { name: "measurement_branches", encoding, size: text.length, text };
}

describe("recorded measurements", () => {
  it("uses the full point artifact and shows the chosen branch's timed calls", () => {
    const exported = artifact(JSON.stringify({
      measurements: [{ readout: 0, qudit: 0, iteration: [2], start_ns: 40, end_ns: 340 }],
      branches: [
        { levels: [0], probability: .25, calls: [{ function: "herald", start_ns: 345, inputs: [0], answer: false, in_time: false }] },
        { levels: [1], probability: .75 },
      ],
    }));
    render(<RecordedMeasurements point={{ branch_count: 2, branches: [{ levels: [2], probability: .5 }], record_count: 64 }}
      artifact={exported} loading={false} download="/artifact?id=record&name=measurement_branches&index=2"
      shotsDownload="/artifact?id=record&name=shot_records&index=2" />);
    expect(within(screen.getByRole("table", { name: "Recorded readout windows" })).getByText("340")).toBeVisible();
    expect(screen.getByText("75%")).toBeVisible();
    expect(screen.queryByText("50%")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Branch 2, 1" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Branch 1, 0" }));
    expect(screen.getByText("herald")).toBeVisible();
    expect(screen.getByText("345 ns · Late")).toBeVisible();
    expect(screen.getByText("false")).toBeVisible();
    expect(screen.getByRole("link", { name: "Download shot records" })).toHaveAttribute("href", expect.stringContaining("index=2"));
  });

  it("keeps an explicitly partial point preview for artifacts too large to inspect", () => {
    render(<RecordedMeasurements point={{ branch_count: 70, branches: [
      { levels: [], probability: 1, calls: [{ function: "provide_delay", start_ns: 0, inputs: [16], answer: 16, in_time: true }] },
    ] }} artifact={artifact("", "download")} loading={false} download="/artifact?id=record&name=measurement_branches" />);
    expect(screen.getByText("Showing 1 of 70 recorded branches.")).toBeVisible();
    expect(screen.getByText("No readout windows recorded.")).toBeVisible();
    expect(screen.getByText("0 ns · On time")).toBeVisible();
    expect(screen.getByRole("link", { name: "Download measurement artifact" })).toBeVisible();
  });

  it("offers unknown artifact payloads as raw text", () => {
    const text = '{"format":"future-export"}';
    render(<RecordedMeasurements artifact={artifact(text)} loading={false} />);
    expect(screen.getByRole("status")).toHaveTextContent("no recognized measurement structure");
    expect(screen.getByText("Raw measurement artifact")).toBeVisible();
    expect(screen.getByText(text)).toBeInTheDocument();
  });

  it("keeps custom point payloads available without inventing rows", () => {
    render(<RecordedMeasurements point={{ measurements: { iq_samples: [1, 2] }, branches: [{ detector: "custom" }] }} loading={false} />);
    expect(screen.getByText("This readout uses a custom format.")).toBeVisible();
    expect(screen.getByText("Raw point readout")).toBeVisible();
    expect(screen.getByText(/"iq_samples"/)).toBeInTheDocument();
    expect(screen.getByText(/"detector": "custom"/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});
