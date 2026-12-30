// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterAll, beforeAll, expect, it } from "vitest";
import { useExperimentStore } from "../../stores/experimentStore";
import LearnButton from "./LearnButton";
import LearnPanel from "./LearnPanel";

const dialog = HTMLDialogElement.prototype;
const originalModal = dialog.showModal;
const originalClose = dialog.close;
const originalScroll = HTMLElement.prototype.scrollTo;

beforeAll(() => {
  dialog.showModal = function () { this.open = true; };
  dialog.close = function () { this.open = false; };
  HTMLElement.prototype.scrollTo = function () {};
});

afterAll(() => {
  dialog.showModal = originalModal;
  dialog.close = originalClose;
  HTMLElement.prototype.scrollTo = originalScroll;
});

function CompilerLearn() {
  const topic = useExperimentStore(state => state.learnPanelTopic);
  return <>
    <LearnButton topic="pulse_lab_compiler" compact />
    {topic && <LearnPanel />}
  </>;
}

it("opens individual workflow topics and restores focus when returning to the workspace", () => {
  render(<CompilerLearn />);
  const opener = screen.getByRole("button", { name: "Learn about Compiler source and artifacts" });
  fireEvent.click(opener);
  const overview = screen.getByRole("dialog", { name: "Compiler source and artifacts" });
  fireEvent.click(within(overview).getByRole("button", { name: "Choose a compiler output" }));

  const artifactTopic = screen.getByRole("dialog", { name: "Choose a compiler output" });
  expect(within(artifactTopic).getByRole("heading", { level: 2 })).toHaveFocus();
  expect(within(artifactTopic).getByText("Captured Pulse MLIR")).toBeVisible();
  expect(within(artifactTopic).getByText("Schedule trace")).toBeVisible();
  fireEvent.click(within(artifactTopic).getByRole("button", { name: "Follow code links and source locations" }));

  const codeLinks = screen.getByRole("dialog", { name: "Follow code links and source locations" });
  expect(within(codeLinks).getByText("Source line")).toBeVisible();
  fireEvent.click(within(codeLinks).getByRole("button", { name: "Back to Choose a compiler output" }));
  fireEvent.click(screen.getByRole("button", { name: "Back to Compiler source and artifacts" }));
  expect(within(screen.getByRole("dialog")).getByRole("heading", { name: "Compiler source and artifacts" })).toHaveFocus();

  fireEvent.click(screen.getByRole("button", { name: "Close learn panel" }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
});

it("finds a topic by its description and returns to the previous article", () => {
  render(<CompilerLearn />);
  const opener = screen.getByRole("button", { name: "Learn about Compiler source and artifacts" });
  fireEvent.click(opener);
  let panel = within(screen.getByRole("dialog"));
  const search = panel.getByRole("searchbox", { name: "Find a Learn topic" });
  expect(panel.getByRole("button", { name: "Choose a compiler output" })).toBeVisible();
  expect(panel.queryByRole("button", { name: "Wire compatible ports" })).not.toBeInTheDocument();

  fireEvent.change(search, { target: { value: "accepts signal" } });
  expect(panel.getByRole("status")).toHaveTextContent("1 topic matches.");
  expect(panel.getByRole("button", { name: "Wire compatible ports" })).toHaveAccessibleDescription(/accepts that signal/i);
  expect(panel.queryByRole("button", { name: "Choose a compiler output" })).not.toBeInTheDocument();
  fireEvent.submit(panel.getByRole("search", { name: "Learn topics" }));

  panel = within(screen.getByRole("dialog", { name: "Wire compatible ports" }));
  expect(panel.getByRole("heading", { level: 2 })).toHaveFocus();
  expect(panel.getByRole("searchbox")).toHaveValue("");
  fireEvent.click(panel.getByRole("button", { name: "Back to Compiler source and artifacts" }));
  expect(screen.getByRole("heading", { name: "Compiler source and artifacts" })).toHaveFocus();
  expect(screen.getByRole("button", { name: "Choose a compiler output" })).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "Close learn panel" }));
  expect(opener).toHaveFocus();
});

it("matches I/Q terminology, keeps search in Pulse Lab, and handles an empty result", () => {
  render(<CompilerLearn />);
  const opener = screen.getByRole("button", { name: "Learn about Compiler source and artifacts" });
  fireEvent.click(opener);
  const dialog = screen.getByRole("dialog");
  const panel = within(dialog);
  const search = panel.getByRole("searchbox");
  fireEvent.change(search, { target: { value: "IQ" } });
  const matches = within(panel.getByRole("region", { name: "Matching Learn topics" }));
  expect(matches.getAllByRole("button")[0]).toHaveAccessibleName("Recorded I/Q measurements");

  fireEvent.change(search, { target: { value: "Energy relaxation time" } });
  expect(panel.getByRole("status")).toHaveTextContent("No matching topics.");
  expect(panel.queryByRole("region", { name: "Matching Learn topics" })).not.toBeInTheDocument();
  fireEvent.submit(panel.getByRole("search", { name: "Learn topics" }));
  expect(dialog).toBeVisible();

  fireEvent.change(search, { target: { value: "" } });
  expect(panel.getByRole("button", { name: "Choose a compiler output" })).toBeVisible();
  fireEvent(dialog, new Event("cancel", { cancelable: true }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
});

it("offers the Amplitude Rabi lesson from the in-Lab experiment guide", () => {
  render(<CompilerLearn />);
  fireEvent.click(screen.getByRole("button", { name: "Learn about Compiler source and artifacts" }));
  fireEvent.change(screen.getByRole("searchbox", { name: "Find a Learn topic" }), { target: { value: "Rabi experiment" } });
  fireEvent.click(screen.getByRole("button", { name: "Run a Rabi experiment" }));

  const topic = within(screen.getByRole("dialog", { name: "Run a Rabi experiment" }));
  expect(topic.getByRole("heading", { name: "In the lab" })).toBeVisible();
  const resources = within(topic.getByRole("region", { name: "CUDA-Q Academic" }));
  const lesson = resources.getByRole("link", { name: "Amplitude Rabi interactive" });
  expect(lesson).toHaveAttribute("href", "https://nvidia.github.io/cuda-q-academic/interactive_widgets/rabi-oscillations.html");
  expect(lesson).toHaveAttribute("target", "_blank");
  fireEvent.click(topic.getByRole("button", { name: "Close learn panel" }));
});

it("gives a classroom prediction, a step-by-step run, and an expected result", () => {
  render(<CompilerLearn />);
  fireEvent.click(screen.getByRole("button", { name: "Learn about Compiler source and artifacts" }));
  fireEvent.click(screen.getByRole("button", { name: "Read a Rabi chevron in class" }));
  const topic = within(screen.getByRole("dialog", { name: "Read a Rabi chevron in class" }));
  expect(topic.getByText(/about 10 minutes/)).toBeVisible();
  expect(topic.getByText(/ground and excited states/)).toBeVisible();
  expect(topic.getByText(/Predict which will excite D1 more/)).toBeVisible();
  expect(topic.getByText("0.87")).toBeVisible();
  expect(topic.getByRole("link", { name: "Calibration learning path" })).toHaveAttribute(
    "href", "https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-calibration",
  );
  fireEvent.click(topic.getByRole("button", { name: "Close learn panel" }));
});

it.each([
  ["QEC 101", "Quantum error correction (QEC) with CUDA-Q Academic", "QEC 101 learning path", "track-qec"],
  ["QAOA", "QAOA and circuit algorithms with CUDA-Q Academic", "QAOA for Max-Cut learning path", "track-qaoa"],
])("links the %s search to the appropriate Academic track", (query, title, label, track) => {
  render(<CompilerLearn />);
  fireEvent.click(screen.getByRole("button", { name: "Learn about Compiler source and artifacts" }));
  fireEvent.change(screen.getByRole("searchbox", { name: "Find a Learn topic" }), { target: { value: query } });
  fireEvent.click(screen.getByRole("button", { name: title }));
  const topic = within(screen.getByRole("dialog", { name: title }));
  expect(topic.getByRole("link", { name: label })).toHaveAttribute(
    "href", `https://nvidia.github.io/cuda-q-academic/learningpath.html?track=${track}`,
  );
  fireEvent.click(topic.getByRole("button", { name: "Close learn panel" }));
});
