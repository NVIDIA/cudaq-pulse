// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import LearnButton from "../components/common/LearnButton";
import WorkspaceHardwareTab from "../components/topology/WorkspaceHardwareTab";
import type { RecipeFile, RecipeSummary, SweepRun } from "../components/sweeps/sweepData";
import { deviceCategorySearch, resolveDeviceCategory } from "../config/navigation";
import { useExperimentStore } from "../stores/experimentStore";
import { rpc } from "./rpc";
import { browserRuntime } from "./runtimeMode";
import BrowserDeviceSetup from "./BrowserDeviceSetup";
import type { Workspace } from "./Workspace";

type ListedRecipe = RecipeSummary & { options?: Record<string, unknown>; backend?: string };

function canAttachRack(routine?: Pick<ListedRecipe, "kind" | "options">, backend = "simulator") {
  return backend === "simulator" && !routine?.options?.concrete &&
    (routine?.kind === "mlir" || (routine?.kind === "visual" &&
      routine.options?.language === "mlir" && routine.options?.place_qudits !== false));
}

export default function DeviceWorkspace({ workspace, recipeRevision, refreshWorkspace, starter }: {
  workspace: Workspace; recipeRevision?: number; refreshWorkspace: () => void; starter?: string;
}) {
  const { search, hash } = useLocation();
  const query = new URLSearchParams(search);
  const view = resolveDeviceCategory(search, hash);
  const requested = query.get("recipe");
  const requestedRun = query.get("run");
  const requestedPoint = query.get("point");
  const workingRecipe = query.get("working_recipe");
  const setWorkspaceRecipe = useExperimentStore(state => state.setWorkspaceRecipe);
  const [recipes, setRecipes] = useState<ListedRecipe[]>([]);
  const [selection, setSelection] = useState<{ key: string; experiment: RecipeFile | null; run: SweepRun | null }>();
  const [error, setError] = useState("");
  const [version, setVersion] = useState(0);
  const [loading, setLoading] = useState(true);
  const selectionKey = JSON.stringify([requested, requestedRun, workspace.root, workspace.default_recipe, recipeRevision, version]);
  const current = selection?.key === selectionKey ? selection : undefined;
  const experiment = current?.experiment;
  const path = experiment?.path;
  const run = current?.run;
  const pinned = requestedRun && run?.id === requestedRun ? run : undefined;
  const pointIndex = requestedPoint && /^\d+$/.test(requestedPoint) ? Number(requestedPoint) : undefined;
  const point = pinned?.results?.find(item => item.index === pointIndex);
  const measurements = pinned && query.get("view") === "measurements" && (requestedPoint === null || Boolean(point));
  const runPath = pinned ? [workingRecipe, path].find(candidate => recipes.some(item => item.path === candidate)) : path;
  const runQuery = new URLSearchParams();
  if (runPath) runQuery.set("recipe", runPath);
  if (pinned) runQuery.set("run", pinned.id);
  if (point) runQuery.set("point", String(point.index));
  if (measurements) runQuery.set("view", "measurements");
  const anchor = measurements ? "#measurements" : pinned ? "#recorded-run" : "";
  const runLink = `/run?${runQuery}${anchor}`;
  const routine = experiment?.recipe.routine;
  const browserDeviceEditable = routine?.kind === "mlir" || (routine?.kind === "visual" && routine.options?.language === "mlir");
  const needsRackRecipe = view !== "quantum" && browserRuntime && !pinned && experiment &&
    !canAttachRack(routine, experiment.recipe.backend);
  const alternatives = needsRackRecipe ? recipes.filter(recipe => recipe.path !== path && canAttachRack(recipe, recipe.backend)) : [];
  const relatedName = experiment?.recipe.name.replace(/ · Pulse MLIR$/, " · Pulse Builder");
  const alternate = alternatives.find(recipe => recipe.name === relatedName) ??
    alternatives.find(recipe => recipe.kind === "visual") ?? alternatives[0];
  const reload = () => setVersion(current => current + 1);

  useEffect(() => {
    let current = true;
    setLoading(true);
    setError("");
    async function load() {
      const [listed, history] = await Promise.all([rpc<ListedRecipe[]>("list_recipes"), rpc<SweepRun[]>("list_runs")]);
      const explicitRun = requestedRun ? history.find(run => run.id === requestedRun && run.execution?.mode !== "recorded") : undefined;
      const defaultPath = [workspace.default_recipe, listed[0]?.path].find(item => listed.some(recipe => recipe.path === item));
      const candidate = requested ?? explicitRun?.recipe_path ?? defaultPath;
      const selected = listed.find(recipe => recipe.path === candidate);
      const recorded = explicitRun?.recipe_path === candidate ? explicitRun : undefined;
      const recent = !requestedRun && selected
        ? history.find(run => run.recipe_path === selected.path && run.status === "succeeded") : undefined;
      const runId = recorded?.id ?? recent?.id;
      const [experiment, run] = await Promise.all([
        !requestedRun && selected ? rpc<RecipeFile>("read_recipe", { path: selected.path }) : null,
        runId ? rpc<SweepRun>("get_run", { id: runId }) : null,
      ]);
      if (!current) return;
      setRecipes(listed);
      setSelection({ key: selectionKey, experiment: recorded && run
        ? { path: run.recipe_path, revision: run.recipe_revision, recipe: run.recipe }
        : experiment, run });
      if (experiment) setWorkspaceRecipe(experiment.path);
      if (requestedRun && !recorded) setError("This recorded run is unavailable for the selected experiment and workspace.");
      else if (!recorded && candidate && !selected) setError(`Experiment unavailable: ${candidate}.`);
    }
    void load().catch(reason => {
      if (current) {
        setSelection(undefined);
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [requested, requestedRun, workspace.default_recipe, selectionKey, setWorkspaceRecipe]);

  return <div className="min-w-0 space-y-4">
    <header className="pl-page-head">
      <div className="min-w-0">
        <h1 className="pl-page-head__title">Device</h1>
        {pinned && <p className="pl-page-head__lede">Inspect the device configuration captured by this run.</p>}
      </div>
      <div className="flex flex-wrap gap-2">
        {pinned && <Link className="pl-button pl-button--primary" to={runLink}>Back to recorded run</Link>}
        {pinned && <Link className="pl-button" to={{ pathname: "/device",
          search: deviceCategorySearch(runPath ? new URLSearchParams({ recipe: runPath }).toString() : "", view) }}>Open working device</Link>}
        {!pinned && path && <Link className="pl-button" to={runLink}>Open in Run</Link>}
        <LearnButton topic={view === "control-system" ? "pulse_lab_control" : "pulse_lab_device"} compact />
      </div>
    </header>
    {experiment && <p className="break-words text-xs text-[var(--pl-fg-muted)]">
      {pinned ? "Recorded experiment" : "Working experiment"}{" "}
      <strong className="text-[var(--pl-fg)]">{experiment.recipe.name}</strong>
      {point && <> · Point {point.index + 1}</>}
    </p>}
    {error && <div className="space-y-2">
      <p role="alert" className="text-xs text-[var(--pl-danger-fg)]">{error}</p>
      <div className="flex flex-wrap gap-2">
        {(requested !== null || requestedRun !== null) && <Link className="pl-button"
          to={{ pathname: "/device", search: deviceCategorySearch("", view) }}>Open workspace device</Link>}
        <Link className="pl-button" to="/run#run">Choose an experiment in Run</Link>
      </div>
    </div>}
    {!loading && !error && !experiment && <Link className="pl-button" to="/">Create an experiment in Compiler</Link>}
    {loading && <div role="status" className="grid gap-3">
      <span className="sr-only">Loading device…</span>
      {!current && <div aria-hidden="true" className="pl-skeleton h-24" />}
    </div>}
    <WorkspaceHardwareTab view={view} workspace={workspace} starter={starter}
      experiment={experiment ?? null} run={run ?? null} recorded={Boolean(requestedRun)}
      experimentPending={loading || (!current && !error)}
      targetEditor={!requestedRun && browserRuntime && browserDeviceEditable && experiment && experiment.path === (requested ?? path) &&
        <BrowserDeviceSetup key={experiment.path} experiment={experiment} onSaved={reload} />}
      rackNotice={needsRackRecipe && <p className="text-xs text-[var(--pl-fg-muted)]">
        To attach this wiring, open an editable simulator experiment.{" "}
        {alternate ? <Link className="font-semibold text-[var(--pl-accent-fg)] hover:underline"
          to={{ pathname: "/device", search: deviceCategorySearch(new URLSearchParams({ recipe: alternate.path }).toString(), view),
            hash: "control-actions" }}>
          Open {alternate.name}
        </Link> : <Link className="font-semibold text-[var(--pl-accent-fg)] hover:underline" to="/">Create a visual experiment in Compiler</Link>}
      </p>}
      onAttached={reload} onAdaptersChanged={refreshWorkspace} />
  </div>;
}
