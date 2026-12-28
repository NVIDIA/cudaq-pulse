// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import ProjectEnvironment from "./ProjectEnvironment";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));

it("updates the workspace interpreter while preserving existing environment options", async () => {
  const profile = { version: 1, environment: { python: ".pulse/bin/python", qec_python: ".qec/bin/python" } };
  vi.mocked(rpc)
    .mockResolvedValueOnce({ text: JSON.stringify(profile), revision: "original" })
    .mockResolvedValueOnce([])
    .mockResolvedValueOnce({ revision: "updated" })
    .mockResolvedValueOnce({ revision: "cleared" });
  const onSaved = vi.fn();
  render(<ProjectEnvironment visible focusField="python" onSaved={onSaved} />);
  const interpreter = await screen.findByRole("textbox", { name: "Interpreter" });
  const save = screen.getByRole("button", { name: "Save environment" });
  expect(interpreter).toHaveValue(".pulse/bin/python");
  expect(screen.queryByRole("textbox", { name: "CUDA-Q QEC interpreter" })).not.toBeInTheDocument();
  await waitFor(() => expect(interpreter).toHaveFocus());
  fireEvent.change(interpreter, { target: { value: ".updated/bin/python" } });
  fireEvent.click(save);
  await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
  expect(rpc).toHaveBeenCalledWith("write_file", {
    path: "pulse-lab.json",
    revision: "original",
    text: JSON.stringify({ ...profile, environment: { ...profile.environment, python: ".updated/bin/python" } }, null, 2) + "\n",
  });
  fireEvent.change(interpreter, { target: { value: "" } });
  fireEvent.click(save);
  await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(2));
  expect(rpc).toHaveBeenCalledWith("write_file", {
    path: "pulse-lab.json", revision: "updated",
    text: JSON.stringify({ ...profile, environment: { qec_python: ".qec/bin/python" } }, null, 2) + "\n",
  });
});
