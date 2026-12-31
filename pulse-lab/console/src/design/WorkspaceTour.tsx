// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useLayoutEffect, useRef, useState } from "react";
import { useNavigate, type Location } from "react-router-dom";
import { workspaceRecipeSearch, type DeviceCategory } from "../config/navigation";
import { transmonRabiChevronRecipe } from "../pulse/starterExampleTitles";
import { Icon } from "./icons";
import "./workspace-tour.css";

export type TourContext = {
  location: Location;
  recipe: string;
  compilerRecipe?: string;
  scrollTop: number;
  opener: HTMLElement | null;
};

export type TourExit = { kind: "learn"; topic: string } | { kind: "run" };

type Step = {
  title: string;
  text: string;
  targets: string[];
  topic?: string;
  route?: string;
  category?: DeviceCategory;
};

const steps: Step[] = [
  { title: "Choose a workspace", targets: [".pl-context"], topic: "pulse_lab_workspaces",
    text: "Start with a simulated device and runnable examples. Use the workspace picker to explore another QPU or open a saved project." },
  { title: "Compile a pulse program", route: "/", topic: "pulse_lab_compiler",
    targets: [".compiler-heading", '[aria-label="Compiler workspace view"]', ".compiler-compile-toolbar"],
    text: "Start with the source and experiment already selected. Compile to inspect the scheduled timeline, MLIR or controller output. Select an instruction to jump to its source." },
  { title: "Run and inspect results", route: "/run", topic: "pulse_lab_run",
    targets: ['#run [data-command="run"]', "#run h2", 'nav[aria-label="Main navigation"] [aria-current="page"]'],
    text: "Check the experiment and backend before running. When results arrive, select a sweep point to inspect its data." },
  { title: "Calibrate a qudit", route: "/calibration", topic: "pulse_lab_calibration",
    targets: ["#calibration-database h2", "#builder h2", 'nav[aria-label="Main navigation"] [aria-current="page"]'],
    text: "Open the calibration database to look up values for a qudit. Run a focused calibration, inspect its fit, and review the new value before saving it." },
  { title: "Inspect the quantum device", route: "/device", category: "quantum", topic: "pulse_lab_device",
    targets: ["#topology .pl-panel__title", "#target .pl-panel__title", 'nav[aria-label="Main navigation"] [aria-current="page"]'],
    text: "Quantum shows the device topology, active qudits, and target settings. Use it to see which part of the chip the current experiment addresses." },
  { title: "Wire the control system", route: "/device", category: "control-system", topic: "pulse_lab_control",
    targets: ['[aria-label="Signal wiring"] h3', "#control-composition .pl-panel__title", 'nav[aria-label="Main navigation"] [aria-current="page"]'],
    text: "Control System shows how sequencers, outputs, inputs, and qudits connect. Select two compatible ports to connect them, or drag between ports." },
  { title: "Find your next experiment", targets: [".pl-search"], topic: "pulse_lab_workspaces",
    text: "Search by experiment name, file, command, or workspace. You can reopen this tour from Search or Settings whenever you need it." },
];

type Box = { top: number; left: number; width: number; height: number };

export default function WorkspaceTour({ context, onFinish }: {
  context: TourContext;
  onFinish: (exit?: TourExit) => void;
}) {
  const [index, setIndex] = useState(0);
  const [box, setBox] = useState<Box>();
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const titleId = useId();
  const descriptionId = useId();
  const navigate = useNavigate();
  const step = steps[index];
  const firstRabi = step.route === "/run" && (context.compilerRecipe ?? context.recipe) === transmonRabiChevronRecipe;
  const topic = firstRabi ? "pulse_lab_rabi_lesson" : step.topic;

  useLayoutEffect(() => {
    const element = dialog.current;
    if (!element) return;
    element.showModal();
    return () => { if (element.open) element.close(); };
  }, []);

  useLayoutEffect(() => {
    heading.current?.focus({ preventScroll: true });
    let target: HTMLElement | undefined;
    let frame = 0;
    const resize = new ResizeObserver(schedule);
    const content = new MutationObserver(schedule);
    function measure() {
      frame = 0;
      const next = step.targets.map(selector => document.querySelector<HTMLElement>(selector))
        .find((element): element is HTMLElement => Boolean(element?.getClientRects().length));
      if (target !== next) {
        if (target) resize.unobserve(target);
        target = next;
        if (target) resize.observe(target);
      }
      if (!target || !dialog.current) { setBox(undefined); return; }
      let rect = target.getBoundingClientRect();
      const viewport = dialog.current.getBoundingClientRect();
      const header = document.querySelector(".pl-shell__head")?.getBoundingClientRect().bottom ?? viewport.top;
      if (main?.contains(target) && (rect.top < header || rect.bottom > viewport.bottom)) {
        target.scrollIntoView({ block: "center", behavior: "instant" });
        rect = target.getBoundingClientRect();
      }
      const top = Math.max(2, rect.top - viewport.top - 5);
      const left = Math.max(2, rect.left - viewport.left - 5);
      const width = Math.min(viewport.width - 2, rect.right - viewport.left + 5) - left;
      const height = Math.min(viewport.height - 2, rect.bottom - viewport.top + 5) - top;
      if (width <= 0 || height <= 0) { setBox(undefined); return; }
      setBox(previous => previous && previous.top === top && previous.left === left &&
        previous.width === width && previous.height === height ? previous : { top, left, width, height });
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(measure);
    }
    const main = document.getElementById("main-content");
    if (main) content.observe(main, { childList: true, subtree: true });
    window.addEventListener("resize", schedule);
    window.addEventListener("scroll", schedule, { passive: true });
    measure();
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      content.disconnect();
      window.removeEventListener("resize", schedule);
      window.removeEventListener("scroll", schedule);
    };
  }, [step]);

  function show(next: number) {
    const upcoming = steps[next];
    setBox(undefined);
    setIndex(next);
    if (!upcoming.route) {
      if (next === 0) navigate(context.location, { replace: true, state: context.location.state });
      return;
    }
    const { location, recipe, compilerRecipe } = context;
    const search = new URLSearchParams(location.pathname === upcoming.route
      ? location.search : workspaceRecipeSearch(upcoming.route, recipe, compilerRecipe, location));
    if (upcoming.category) search.set("category", upcoming.category);
    if (upcoming.route === "/run") search.delete("preview");
    navigate({ pathname: upcoming.route, search: search.toString() }, { replace: true });
  }

  return <dialog ref={dialog} className="pl-tour" aria-labelledby={titleId} aria-describedby={descriptionId}
    data-highlighted={Boolean(box)} data-panel={box && box.top > (dialog.current?.clientHeight ?? 0) / 2 ? "top" : "bottom"}
    onCancel={event => { event.preventDefault(); onFinish(); }}>
    {box && <div className="pl-tour__highlight" aria-hidden="true" style={box} />}
    <div className="pl-tour__card">
      <header className="pl-tour__head">
        <p>Guided tour · {index + 1} of {steps.length}</p>
        <button type="button" className="pl-icon-button" aria-label="Close guided tour" onClick={() => onFinish()}>
          <Icon name="close" size={16} />
        </button>
      </header>
      <h2 id={titleId} ref={heading} tabIndex={-1}>{step.title}</h2>
      <p id={descriptionId}>{firstRabi
        ? "Run the preset Rabi sweep once. Its heatmap shows how drive strength and frequency change the chance of exciting D1. Predict whether a cell at zero detuning will show more excitation than a cell at the same amplitude away from resonance."
        : step.text}</p>
      <div className="pl-tour__actions">
        {topic && <button type="button" className="pl-button"
          onClick={() => onFinish({ kind: "learn", topic })}>Learn more</button>}
        {step.route === "/run" && <button type="button" className="pl-button"
          onClick={() => onFinish({ kind: "run" })}>Go to Run</button>}
        <button type="button" className="pl-button" disabled={index === 0} onClick={() => show(index - 1)}>Back</button>
        <button type="button" className="pl-button pl-button--primary"
          onClick={() => index + 1 === steps.length ? onFinish() : show(index + 1)}>
          {index + 1 === steps.length ? "Finish tour" : "Next"}
        </button>
      </div>
    </div>
  </dialog>;
}
