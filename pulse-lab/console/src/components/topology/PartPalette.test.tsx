// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { partHints } from "./partCatalog";
import PartPalette from "./PartPalette";

it("names each add button by its visible part and describes its purpose", () => {
  render(<PartPalette busy={false} dragType="text/plain" onAdd={vi.fn()} />);

  for (const [kind, hint] of Object.entries(partHints)) {
    const button = screen.getByRole("button", { name: `${kind}, add part` });
    expect(button).toHaveTextContent(new RegExp(`^${kind}$`));
    expect(button).toHaveAccessibleDescription(hint);
  }
});
