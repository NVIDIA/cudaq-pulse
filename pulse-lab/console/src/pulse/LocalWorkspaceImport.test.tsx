// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import cases from "../../../tests/workspace_bundle_paths.json";
import LocalWorkspaceImport from "./LocalWorkspaceImport";
import { readWorkspaceBundle, workspaceFormat } from "./workspaceTransfer";

function bundle(paths: string[]) {
  const revision = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
  const files = paths.map(path => ({ path, text: "", revision }));
  return { format: workspaceFormat, name: "Project", files };
}

it.each(cases)("checks browser backup paths $paths without rewriting them", ({ paths, browser }) => {
  const data = bundle(paths);
  if (browser) expect(readWorkspaceBundle(data).files.map(file => file.path)).toEqual(paths);
  else expect(() => readWorkspaceBundle(data)).toThrow(/duplicate/i);
});

it.each(cases)("checks local paths $paths when choosing the bundle", async ({ paths, local, serviceOnly }) => {
  render(<LocalWorkspaceImport entries={[]} disabled={false} />);
  fireEvent.click(screen.getByText("Import a workspace bundle"));
  const file = { arrayBuffer: async () => new TextEncoder().encode(JSON.stringify(bundle(paths))).buffer };
  fireEvent.change(screen.getByLabelText("Workspace bundle"), { target: { files: [file] } });

  if (local || serviceOnly) {
    expect(await screen.findByRole("status")).toHaveTextContent(`${paths.length} saved files`);
    expect(screen.getByRole("button", { name: "Import workspace" })).toBeEnabled();
  } else {
    const alert = await screen.findByRole("alert");
    for (const path of paths) expect(alert).toHaveTextContent(path);
    expect(screen.getByRole("button", { name: "Import workspace" })).toBeDisabled();
  }
});
