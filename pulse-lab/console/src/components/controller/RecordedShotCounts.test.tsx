// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import RecordedShotCounts, { summarizeShots } from "./RecordedShotCounts";

describe("retained shot counts", () => {
  it("keeps shorter readout sequences distinct in both export formats", () => {
    const records = [[0, 1], [0], [0, 1], [], [0, 1, 2]];
    const python = summarizeShots(records);
    const structured = summarizeShots({ measurements: [{ readout: 0 }], records });
    expect(structured).toEqual(python);
    expect(python?.total).toBe(5);
    expect(python?.outcomes.map(([, row]) => row)).toEqual([
      { levels: [0, 1], count: 2 }, { levels: [0], count: 1 }, { levels: [], count: 1 }, { levels: [0, 1, 2], count: 1 },
    ]);
  });

  it("reports count and share from the actual retained rows", () => {
    render(<RecordedShotCounts loading={false} artifact={{
      name: "shot_records", encoding: "utf-8", size: 13, text: "[[1],[0],[1]]",
    }} />);
    expect(screen.getByRole("table", { name: "Recorded shot counts" })).toBeInTheDocument();
    expect(screen.getByText("3 retained shots")).toBeInTheDocument();
    expect(screen.getByText("66.667%")).toBeInTheDocument();
  });

  it("does not give arbitrary JSON a shot count", () => {
    expect(summarizeShots({ records: [[0], ["1"]] })).toBeUndefined();
    expect(summarizeShots({ records: [1, 2] })).toBeUndefined();
  });
});
