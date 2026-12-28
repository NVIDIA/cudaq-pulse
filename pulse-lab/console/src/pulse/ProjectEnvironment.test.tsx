// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import ProjectEnvironment from "./ProjectEnvironment";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));

it("saves and clears the optional QEC Python without changing the workspace interpreter", async () => {
  const profile = { version: 1, environment: { python: ".pulse/bin/python" } };
  vi.mocked(rpc)
    .mockResolvedValueOnce({ text: JSON.stringify(profile), revision: "original" })
    .mockResolvedValueOnce([])
    .mockResolvedValueOnce({ revision: "qec-saved" })
    .mockResolvedValueOnce({ revision: "qec-cleared" });
  const onSaved = vi.fn();
  render(<ProjectEnvironment visible focusField="qec_python" onSaved={onSaved} />);
  const interpreter = await screen.findByRole("textbox", { name: "CUDA-Q QEC interpreter" });
  const save = screen.getByRole("button", { name: "Save environment" });
  expect(interpreter).toHaveValue("");
  await waitFor(() => expect(interpreter).toHaveFocus());
  fireEvent.change(interpreter, { target: { value: ".qec/bin/python" } });
  fireEvent.click(save);
  await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
  expect(rpc).toHaveBeenCalledWith("write_file", {
    path: "pulse-lab.json",
    revision: "original",
    text: JSON.stringify({ ...profile, environment: { ...profile.environment, qec_python: ".qec/bin/python" } }, null, 2) + "\n",
  });
  fireEvent.change(interpreter, { target: { value: "" } });
  fireEvent.click(save);
  await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(2));
  expect(rpc).toHaveBeenCalledWith("write_file", {
    path: "pulse-lab.json", revision: "qec-saved", text: JSON.stringify(profile, null, 2) + "\n",
  });
});
