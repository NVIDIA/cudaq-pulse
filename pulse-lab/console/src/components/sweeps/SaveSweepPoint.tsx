// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { rpc } from "../../pulse/rpc";
import { browserRuntime } from "../../pulse/runtimeMode";
import { ExperimentDialog } from "../compiler/ProjectAuthoring";
import { routineKinds, type RecipeDocument } from "../compiler/authoring";
import { describeError, type ProjectFile } from "../compiler/pulseCompiler";
import type { RecipeSummary, SweepPoint, SweepRun } from "./sweepData";

export default function SaveSweepPoint({ run, point, recipes, onSaved }: {
  run: SweepRun;
  point: SweepPoint;
  recipes: RecipeSummary[];
  onSaved: (path: string) => void;
}) {
  const [draft, setDraft] = useState<{ recipe: RecipeDocument; paths: string[]; sourceText: string; warning?: string }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { routine } = run.recipe;
  const adapter = routineKinds.find(item => item.id === routine.kind);
  if (run.status !== "succeeded" || run.execution?.mode !== "simulator" || !run.recipe_revision || !adapter ||
      !recipes.some(item => item.path === run.recipe_path) ||
      !run.recipe.axes.every(axis => point.point?.[axis.name] !== undefined)) return null;

  async function prepare() {
    if (busy || !adapter) return;
    setBusy(true);
    setError("");
    try {
      const [current, files, source] = await Promise.all([
        rpc<{ revision: string }>("read_recipe", { path: run.recipe_path }),
        rpc<{ path: string }[]>("list_files", browserRuntime ? { paths_only: true } : undefined),
        routine.kind === "packed" || /\.(?:mlirbc|packed)$/i.test(routine.source)
          ? null : rpc<ProjectFile>("read_file", { path: routine.source }),
      ]);
      const changed = current.revision !== run.recipe_revision || (source && run.source_revision && source.revision !== run.source_revision);
      setDraft({
        recipe: {
          ...run.recipe, version: 1, name: `${run.recipe.name} · Point ${point.index + 1}`,
          routine: { ...routine, kind: adapter.id }, parameters: point.point, axes: [],
        },
        paths: files.map(file => file.path).filter(path => !/\.(?:lab|pulsemap)\.json$/i.test(path)),
        sourceText: source?.text ?? "",
        warning: changed ? "The recipe or source has changed since this run. This copy uses the recorded settings and the current workspace source." : undefined,
      });
    } catch (reason) {
      setError(describeError(reason));
    } finally {
      setBusy(false);
    }
  }

  return <>
    <button type="button" className="pl-button pl-button--sm" aria-haspopup="dialog" disabled={busy}
      onClick={prepare}>Save point as experiment</button>
    {error && <p role="alert" className="break-words text-danger">{error}</p>}
    {draft && <ExperimentDialog sourcePath={routine.source} sourceText={draft.sourceText} paths={draft.paths}
      recipes={recipes} hardware={[]} copy={draft} close={() => setDraft(undefined)}
      onSaved={saved => { setDraft(undefined); onSaved(saved.path); }} />}
  </>;
}
