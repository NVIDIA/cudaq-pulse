// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import RecordedAcquisitionWindows from "./RecordedAcquisitionWindows";

it("shows the first window end and retained loop shifts from a separate artifact", () => {
  const text = JSON.stringify({ format: "pulse-lab.acquisition-windows/1", clock_ghz: 2,
    windows: [{ qudit: 0, end_cycles: 24, rounds: [{ trips: 3, shift_cycles: 64 }, { trips: 2, shift_cycles: null }] }] });
  render(<RecordedAcquisitionWindows artifact={{ name: "acquisition_windows", encoding: "utf-8", text, size: text.length }}
    loading={false} download="/artifact?name=acquisition_windows" />);
  expect(screen.getByText("24 cycles · 12 ns")).toBeInTheDocument();
  expect(screen.getByText("3 trips · +64 cycles/round")).toBeInTheDocument();
  expect(screen.getByText("2 trips · Shift unavailable")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Download acquisition windows" })).toHaveAttribute("href", "/artifact?name=acquisition_windows");
});

it("shows acquisition completion and the input window alongside scheduled timing", () => {
  const text = JSON.stringify({ format: "pulse-lab.acquisition-windows/1", clock_ghz: 2,
    acquisition_end_cycles: 53, raw_shot_duration_ns: 26.5,
    windows: [{ qudit: 0, end_cycles: 36, input_end_cycles: 47, rounds: [] }] });
  render(<RecordedAcquisitionWindows artifact={{ name: "acquisition_windows", encoding: "utf-8", text, size: text.length }} loading={false} />);
  expect(screen.getByRole("columnheader", { name: "Input window end" })).toBeInTheDocument();
  expect(screen.getByText("36 cycles · 18 ns")).toBeInTheDocument();
  expect(screen.getByText("47 cycles · 23.5 ns")).toBeInTheDocument();
  expect(screen.getByText("53 cycles · 26.5 ns")).toBeInTheDocument();
  expect(screen.getByText("26.5 ns")).toBeInTheDocument();
});
