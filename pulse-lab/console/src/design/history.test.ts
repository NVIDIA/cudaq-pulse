// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it } from "vitest";
import { history, recordChange } from "./history";

describe("history", () => {
  beforeEach(() => history.clear());

  it("undoes and redoes recorded changes", () => {
    let value = 1;
    recordChange("set 2", value, 2, next => { value = next; });
    recordChange("set 3", value, 3, next => { value = next; });
    expect(value).toBe(3);
    history.undo();
    expect(value).toBe(2);
    history.undo();
    expect(value).toBe(1);
    history.redo();
    expect(value).toBe(2);
    expect(history.snapshot()).toMatchObject({ canUndo: true, canRedo: true, undoLabel: "set 2", redoLabel: "set 3" });
  });

  it("merges a burst with the same key into one step and clears by prefix", () => {
    let value = 0;
    for (const next of [1, 2, 3]) recordChange("scrub", value, next, update => { value = update; }, "field:a");
    expect(history.snapshot().size).toBe(1);
    history.undo();
    expect(value).toBe(0);
    recordChange("other", value, 5, update => { value = update; }, "timeline:x");
    history.clear("timeline:");
    expect(history.snapshot().canUndo).toBe(false);
  });
});
