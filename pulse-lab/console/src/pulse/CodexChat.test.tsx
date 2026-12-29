// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import CodexChat from "./CodexChat";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));
afterEach(() => { vi.resetAllMocks(); });

const ready = { phase: "ready", busy: false, sign_in_url: null, error: null, messages: [], draft: null, proposals: [] };

it("connects only on request and hands an approved draft to the existing proposal review", async () => {
  const review = vi.fn();
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "assistant_chat_open") return { id: "chat", ...ready } as never;
    if (method === "assistant_chat_send") return {
      ...ready, busy: true, draft: { tool: "agent_prepare", summary: "Widen amplitude", path: "rabi.lab.json" },
    } as never;
    if (method === "assistant_chat_decide") return {
      ...ready, proposals: [{ id: "prepared", summary: "Widen amplitude" }],
    } as never;
    if (method === "assistant_chat_close") return { closed: true } as never;
    return ready as never;
  });
  const { unmount } = render(<CodexChat recipe="rabi.lab.json" run="past" point={3} onReview={review} />);
  expect(rpc).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Connect Codex" }));
  const prompt = await screen.findByRole("textbox", { name: "Message Codex" });
  expect(rpc).toHaveBeenCalledWith("assistant_chat_open", { recipe: "rabi.lab.json", run: "past", point: 3 });
  fireEvent.change(prompt, { target: { value: "Widen amplitude." } });
  fireEvent.click(screen.getByRole("button", { name: "Send message" }));
  const prepare = await screen.findByRole("button", { name: "Prepare draft" });
  expect(rpc).not.toHaveBeenCalledWith("assistant_chat_decide", expect.anything());
  fireEvent.click(prepare);
  expect(rpc).toHaveBeenCalledWith("assistant_chat_decide", { id: "chat", approve: true });
  fireEvent.click(await screen.findByRole("button", { name: "Review Codex proposal" }));
  expect(review).toHaveBeenCalledWith("prepared");
  expect(rpc).not.toHaveBeenCalledWith("agent_apply", expect.anything());
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
  unmount();
  expect(rpc).toHaveBeenCalledWith("assistant_chat_close", { id: "chat" });
});
