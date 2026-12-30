// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import LearnButton from "../components/common/LearnButton";
import RecordedController from "../components/controller/ControllerTab";
import SweepsTab from "../components/sweeps/SweepsTab";
import { useExperimentStore } from "../stores/experimentStore";
import { starterExampleShare } from "./browser/portable";
import type { ToolchainAccess } from "./ToolchainReadiness";
import { rpc } from "./rpc";
import { browserRuntime } from "./runtimeMode";
import { transmonRabiChevronRecipe } from "./starterExampleTitles";
import { StarterIqRecordingButton } from "./StarterIqRecording";

const deviceLink = "inline-block rounded border border-[var(--border)] px-2 py-1 text-xs hover:border-[var(--accent)]";

export default function RunWorkspace({ toolchain, recipeRevision, starter, workspaceId }: {
  toolchain: ToolchainAccess; recipeRevision?: number; starter?: string; workspaceId?: string;
}) {
  const [search] = useSearchParams();
  const navigate = useNavigate();
  const [recordingError, setRecordingError] = useState("");
  const [showcaseError, setShowcaseError] = useState("");
  const compilerRecipe = useExperimentStore(state => state.compilerExperiment?.path);
  const hasExample = browserRuntime && starter === "transmons";
  const openSample = hasExample && search.get("example") === "iq";
  const openShowcase = browserRuntime && Boolean(starter) && search.get("preview") === "starter" &&
    !search.has("recipe") && !search.has("run");
  const share = search.get("share");
  const starterLink = share === starterExampleShare;
  const workingRecipe = search.get("recipe") ?? (search.has("run") ? undefined : compilerRecipe ?? transmonRabiChevronRecipe);
  const showRabiGuide = hasExample && !openSample && !openShowcase &&
    (starterLink || (!share && workingRecipe === transmonRabiChevronRecipe));
  useEffect(() => {
    if (!openSample) return;
    let active = true;
    setRecordingError("");
    rpc<{ id: string; point: number }>("open_starter_iq_recording").then(({ id, point }) => {
      if (active) navigate({ pathname: "/run",
        search: new URLSearchParams({ run: id, point: String(point), view: "measurements" }).toString(),
        hash: "iq" }, { replace: true });
    }).catch(error => {
      if (active) setRecordingError(error instanceof Error ? error.message : "The simulated I/Q recording could not be opened.");
    });
    return () => { active = false; };
  }, [openSample, navigate]);
  useEffect(() => {
    if (!openShowcase) return;
    let active = true;
    setShowcaseError("");
    rpc<{ id: string } | { skipped: string }>("run_starter_showcase").then(result => {
      if (!active) return;
      navigate({ pathname: "/run", search: "id" in result ? new URLSearchParams({ run: result.id }).toString() : "",
        hash: "id" in result ? "results" : "" }, { replace: true });
    }).catch(error => {
      if (active) setShowcaseError(error instanceof Error ? error.message : "The starter plot could not be loaded.");
    });
    return () => { active = false; };
  }, [openShowcase, navigate]);
  return (
    <div className="min-w-0 space-y-4">
      <div className="pl-page-head">
        <div>
          <h1 className="pl-page-head__title">Run</h1>
          <p className="pl-page-head__lede">Run the experiment set up in Compiler and inspect its recorded outputs.</p>
        </div>
        <LearnButton topic="pulse_lab_run" compact />
      </div>
      {showRabiGuide && <section className="pl-card flex flex-wrap items-center gap-3 text-xs" aria-label="Guide to the Rabi sweep">
        <div className="min-w-0 flex-1 basis-64 space-y-1">
          <h2 className="font-semibold">First Rabi sweep</h2>
          <p>Amplitude is how strongly the pulse drives D1. Detuning is how far the pulse frequency is from D1’s resonance.</p>
          <p>Run once, then compare two heatmap cells at amplitude 0.20 and detunings of 0 and +20 MHz.
            Population is the simulated probability of finding D1 in its first excited state.</p>
        </div>
        <LearnButton topic="pulse_lab_rabi_lesson" />
      </section>}
      {openSample ? <section className="pl-card" aria-label="Simulated I/Q recording">
        <p role={recordingError ? "alert" : "status"}>{recordingError || "Opening simulated I/Q recording…"}</p>
        {recordingError && <Link className={deviceLink} to="/run">Back to Run</Link>}
      </section> : openShowcase ? <section className="pl-card" aria-label="Starter simulation">
        <p role={showcaseError ? "alert" : "status"}>{showcaseError || "Preparing the starter simulation…"}</p>
        <Link className={deviceLink} to="/run" replace>Open Run</Link>
      </section> : <SweepsTab mode="experiment" embedded compilerBound toolchain={toolchain} recipeRevision={recipeRevision}
        resultActions={hasExample && !search.get("run")?.startsWith("iq-") &&
          <StarterIqRecordingButton className={deviceLink}>Open simulated I/Q recording</StarterIqRecordingButton>}
        renderInspection={({ recipe, ...selection }) => {
        const run = selection.run;
        const recorded = run?.recipe_path && run.execution?.mode !== "recorded" ? run : null;
        const separate = recorded && recipe && recorded.recipe_path !== recipe.path;
        const device = recipe && new URLSearchParams({ recipe: recipe.path });
        const snapshot = recorded && new URLSearchParams({ recipe: recorded.recipe_path, run: recorded.id });
        if (separate) snapshot?.set("working_recipe", recipe.path);
        if (snapshot && search.get("run") === recorded?.id) {
          const point = search.get("point");
          if (point !== null) snapshot.set("point", point);
          if (search.get("view") === "measurements") snapshot.set("view", "measurements");
        }
        const nearbyRuns = browserRuntime ? selection.runs.filter(item =>
          item.id === run?.id || (item.action === "run" && item.recipe_path === recipe?.path)) : selection.runs;
        return <RecordedController {...selection} runs={nearbyRuns} workspaceId={workspaceId}
          plotPointPicker={Boolean(run?.action === "run" && run.recipe.axes.length)}
          actions={
          <div className="flex flex-wrap gap-2">
            {device && <Link className={deviceLink} to={`/device?${device}`}>
              {recorded ? "Working experiment device" : "View device configuration"}
            </Link>}
            {snapshot && <Link className={deviceLink} to={`/device?${snapshot}`}>
              View recorded device
            </Link>}
          </div>
        } />;
      }} />}
    </div>
  );
}
