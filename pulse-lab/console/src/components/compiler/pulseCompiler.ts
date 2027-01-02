// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { rpc } from "../../pulse/rpc";
import { waitForRunUpdate } from "../../pulse/runUpdates";
import { pythonStarters } from "../../pulse/browser/pythonStarters";
import type { PythonMlirLocation } from "../../pulse/browser/pythonMlirLocations";
import { browserRuntime } from "../../pulse/runtimeMode";
import type { RecipeDocument } from "./authoring";
import { dropDraft, draftPaths, hasDrafts, keepDraft, readDraft } from "./compilerDrafts";

type Workspace = { root: string; default_recipe?: string; share_error?: string; hardware_backends?: Record<string, unknown> };
export type ProjectFile = { path: string; revision: string; text: string };
export type RecipeItem = { path: string; name: string; source?: string; kind?: string };
export type Recipe = ProjectFile & { recipe: RecipeDocument };
type Diagnostic = string | { message?: string };
type Artifact = { path?: string; size?: number };
export type ScheduleEvent = {
  id?: string;
  operation?: string;
  name?: string;
  kind?: string;
  channel?: string;
  /** Index into the schedule's lines. */
  line?: number | null;
  qudit?: number | null;
  start_ns?: number;
  start_ticks?: number;
  start_cycles?: number;
  duration_ns?: number;
  duration_cycles?: number;
  source?: string | { path?: string; file?: string; line?: number; point?: number };
  source_line?: number;
  location?: ScheduleEvent["source"];
};
export type Schedule = {
  events?: ScheduleEvent[];
  instructions?: ScheduleEvent[];
  motion_events?: unknown[];
  layout?: "flat" | "loops" | "calls";
  truncated?: boolean;
  /** Each program line's role and the qudits it reaches, in the events' line numbering. */
  lines?: ScheduleLine[];
};
export type ScheduleLine = { role: string; qudits: Array<number | null> };
export type Run = {
  id: string;
  action: string;
  status: string;
  execution?: { mode?: string };
  recipe_path: string;
  recipe_revision?: string;
  input_revision?: string;
  recipe?: Recipe["recipe"];
  /** The target's qudit names, by qudit index, for labelling schedule rows. */
  qudit_labels?: Record<string, string>;
  point_index?: number;
  point?: Record<string, unknown>;
  results?: Array<{ index: number; point?: Record<string, unknown>; metrics?: Record<string, unknown> }>;
  started_at?: string;
  finished_at?: string;
  source_revision?: string;
  editor_draft?: boolean;
  diagnostics?: Diagnostic[];
  error?: Diagnostic;
  schedule?: Schedule;
  artifacts?: Record<string, Artifact>;
  files?: Record<string, { revision: string }>;
  source_inputs?: Array<{ path: string; revision: string }>;
};
export type Result = {
  run: Run; draftText?: string; draftSource?: string; pointIndex?: number; capture?: PythonCapture; captureKey?: string;
};
export type PythonCompiler = {
  path: string;
  key: string;
  automatic: boolean;
  runningScript: boolean;
  capture: (text: string, signal: AbortSignal) => Promise<PythonCapture>;
  prepare?: (signal: AbortSignal) => void;
};
export type PythonCapture = {
  payload: string;
  captured_sources: Array<{ path: string; text: string }>;
  point_index: number;
  source_locations?: PythonMlirLocation[];
};
type Intent = { run?: string; source?: string; recipe?: string; line?: number; point?: number; sourceInput?: boolean; share?: string };
type Catalog = { workspace: Workspace; recipes: RecipeItem[]; paths: string[]; share?: string };

const activePhases = new Set(["queued", "running", "pending", "cancelling", "cancel_requested"]);
const draftKinds = new Set(["visual", "python", "mlir", "native"]);
const filesMatch = (path: string) => !/\.(?:lab\.json|pulsemap\.json)$/i.test(path);
const codeMatch = (path: string) => /\.(?:py|mlir|sh|js|ts|jl|rb|lua|cpp|c)$/i.test(path);
const visualOrBinaryMatch = (path: string) => /\.(?:mlirbc|packed|pulse\.json)$/i.test(path);
const binaryInput = (path: string) => /\.(?:packed|mlirbc)$/i.test(path);
const changedWorkingFile = "The working file changed while this draft was open. Reload before saving or compiling it.";

export const describeError = (error: unknown): string =>
  typeof error === "string" ? error :
    error && typeof error === "object" && "message" in error ? String(error.message) :
      "The Pulse Lab service could not complete this request.";

function pointCount(recipe: Recipe | null) {
  return Math.max(1, (recipe?.recipe.axes ?? []).reduce(
    (count, axis) => count * (axis.spacing === "values" ? axis.values?.length ?? 1 : axis.count ?? 1),
    1,
  ));
}

async function recordedResult(run: Run, requestedIndex?: number): Promise<Result> {
  const index = requestedIndex ?? (run.schedule || Object.keys(run.artifacts ?? {}).length ? undefined : run.results?.[0]?.index);
  if (index === undefined || run.status !== "succeeded") return { run };
  const point = await rpc<{ schedule?: Schedule; artifacts?: Record<string, Artifact>; diagnostics?: Diagnostic[] }>(
    "get_point", { id: run.id, index },
  );
  return { run: { ...run, ...point }, pointIndex: index };
}

function route(intent: Intent) {
  const params = new URLSearchParams();
  if (intent.run) params.set("run", intent.run);
  if (intent.source !== undefined) params.set("source", intent.source);
  if (intent.recipe) params.set("recipe", intent.recipe);
  if (intent.line) params.set("line", String(intent.line));
  if (intent.point !== undefined) params.set("point", String(intent.point));
  if (intent.sourceInput) params.set("source_input", "1");
  return { pathname: "/", search: params.size ? `?${params}` : "" };
}

export function usePulseCompiler(savedRevision = 0) {
  const location = useLocation();
  const navigate = useNavigate();
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const root = catalog?.workspace.root ?? "";
  const [refreshVersion, refresh] = useState(0);
  const [file, setFile] = useState<ProjectFile | null>(null);
  const [path, setPath] = useState("");
  const [recipe, setRecipe] = useState<Recipe | null>(null);
  const [text, setText] = useState("");
  const [point, setPoint] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const currentResult = useRef(result);
  currentResult.current = result;
  const [busy, setBusy] = useState(false);
  const [pendingRun, setPendingRun] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);
  const [settledSearch, setSettledSearch] = useState<string>();
  const [externalLine, setExternalLine] = useState(0);
  const [snapshot, setSnapshot] = useState("");
  const [requestedPath, setRequestedPath] = useState(searchIntent(location.search).source ?? "");
  const active = useRef<{ id?: string; context: string; controller?: AbortController } | null>(null);
  const compilerRoute = location.pathname === "/";
  const share = searchIntent(location.search).share;
  const contextRef = useRef("");
  const mounted = useRef(false);
  const lastAttempt = useRef("");
  const latestText = useRef("");
  const pendingWrites = useRef(new Set<string>());
  const lastSelection = useRef<{ root: string; path: string; recipe?: string }>();
  const openedRoute = useRef<{ catalog: Catalog; search: string; refreshVersion: number; savedRevision: number } | null>(null);

  useEffect(() => {
    mounted.current = true;
    const unload = (event: BeforeUnloadEvent) => {
      if (hasDrafts()) event.preventDefault();
    };
    window.addEventListener("beforeunload", unload);
    return () => {
      mounted.current = false;
      active.current?.controller?.abort();
      window.removeEventListener("beforeunload", unload);
    };
  }, []);

  useEffect(() => {
    const onFocus = () => refresh((version) => version + 1);
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, []);

  useEffect(() => {
    if (!compilerRoute) return;
    let use = true;
    Promise.all([
      rpc<Workspace>("workspace"),
      rpc<RecipeItem[]>("list_recipes"),
      rpc<Array<{ path: string }>>("list_files", browserRuntime ? { paths_only: true } : undefined),
    ]).then(([workspace, recipes, files]) => {
      if (!use) return;
      const registered = new Set(recipes.flatMap((item) => item.source ? [item.source] : []));
      const paths = files.filter((item) => registered.has(item.path) || filesMatch(item.path)).map((item) => item.path);
      const next = { workspace, recipes, paths, share };
      setCatalog((old) => JSON.stringify(old) === JSON.stringify(next) ? old : next);
    }).catch((reason) => {
      if (use) {
        setError(describeError(reason));
        setLoading(false);
      }
    });
    return () => { use = false; };
  }, [compilerRoute, refreshVersion, savedRevision, share]);

  useEffect(() => {
    if (!catalog || catalog.share !== share || location.pathname !== "/") return;
    const opened = openedRoute.current;
    if (opened?.catalog === catalog && opened.search === location.search &&
        opened.refreshVersion === refreshVersion && opened.savedRevision === savedRevision) return;
    let use = true;
    let sourceLoaded = false;
    const search = location.search;
    const intent = searchIntent(location.search);
    if (opened?.search !== location.search) setLoading(true);
    setError("");
    setNotice("");
    setExternalLine(intent.line ?? 0);
    async function load(loadedCatalog: Catalog) {
      const { recipes, workspace, paths } = loadedCatalog;
      const defaultRecipe = recipes.find((item) => item.path === workspace.default_recipe) ?? recipes[0];
      const pinned = intent.run !== undefined ? await rpc<Run>("get_run", { id: intent.run }) : null;
      const sharedRecipe = intent.share && !workspace.share_error && !pinned && intent.source === undefined
        ? workspace.default_recipe : undefined;
      const recipeItem = recipes.find((item) => item.path === (intent.recipe ?? sharedRecipe));
      if (intent.recipe !== undefined && !recipeItem) throw new Error(`Experiment not found: ${intent.recipe || "(empty path)"}`);
      if (intent.source !== undefined && recipeItem && recipeItem.source !== intent.source) {
        throw new Error("The requested source does not belong to this experiment.");
      }
      const previous = lastSelection.current;
      const remembered = previous && previous.root === workspace.root && (
        previous.path === "" || paths.includes(previous.path)
      ) ? previous : undefined;
      const registeredCode = [defaultRecipe, ...recipes].find((item) =>
        item?.source && paths.includes(item.source) && codeMatch(item.source));
      const preferredSource = registeredCode?.path === workspace.default_recipe ? registeredCode?.source : undefined;
      const stockPython = browserRuntime && import.meta.env.VITE_PULSE_PYTHON_RUNTIME === "1" &&
        !workspace.root.startsWith("browser/projects/")
        ? [...pythonStarters].find(([path, starter]) =>
          paths.includes(path) && paths.includes(starter.device) && (!starter.inventory || paths.includes(starter.inventory)))?.[0]
        : undefined;
      const defaultSource = preferredSource ?? stockPython ?? registeredCode?.source ?? paths.find(codeMatch) ??
        (defaultRecipe?.source && paths.includes(defaultRecipe.source) ? defaultRecipe.source : paths.find(visualOrBinaryMatch));
      const requested = intent.source ?? (pinned ? pinned.recipe?.routine.source : recipeItem?.source ?? remembered?.path ?? defaultSource);
      const rememberedRecipe = recipes.find((item) => item.path === remembered?.recipe);
      const candidate = requested ? [recipeItem, rememberedRecipe, defaultRecipe, ...recipes]
        .find((item) => item?.source === requested) : undefined;
      const selected = candidate && !pinned ? await rpc<Recipe>("read_recipe", { path: candidate.path }) : null;
      const gate = selected?.recipe.routine.kind ?? pinned?.recipe?.routine.kind;
      const sourceInput = Boolean(pinned && intent.sourceInput);
      const saved = requested && gate !== "packed" && !binaryInput(requested)
        ? await rpc<ProjectFile>(pinned ? "read_snapshot_file" : "read_file",
          pinned ? { path: requested, id: pinned.id, ...(sourceInput && { source_input: true }) } : { path: requested })
        : null;
      if (!use) return;
      let draft = requested && !pinned ? readDraft(workspace.root, requested) : undefined;
      // A reload during a save can leave a draft that the file already holds, or one typed back to where it began.
      if (draft?.recovered && (draft.text === saved?.text || draft.text === draft.file.text) &&
          !pendingWrites.current.has(draft.file.path)) {
        dropDraft(workspace.root, draft.file.path);
        draft = undefined;
      }
      const nextText = draft?.text ?? saved?.text ?? "";
      const activePath = requested ?? "";
      const context = `${activePath}\0${selected?.path ?? ""}\0${pinned?.id ?? ""}\0${pinned ? intent.point ?? "" : ""}\0${sourceInput}`;
      const sameContext = contextRef.current === context;
      if (!sameContext) active.current?.controller?.abort();
      contextRef.current = context;
      latestText.current = nextText;
      setFile(draft?.file ?? saved);
      setText(nextText);
      setPath(activePath);
      setRequestedPath(activePath);
      setSnapshot(pinned?.id ?? "");
      setRecipe(selected);
      if (!sameContext) {
        setPoint(pinned?.point_index ?? 0);
        setResult(null);
      } else if (selected) {
        setPoint((current) => Math.min(current, pointCount(selected) - 1));
      }
      if (draft && saved && draft.file.revision !== saved.revision) {
        setNotice(changedWorkingFile);
      }
      if (!pinned && (intent.source !== undefined || recipeItem)) {
        lastSelection.current = { root: workspace.root, path: activePath, recipe: candidate?.path };
      }
      sourceLoaded = true;
      setSettledSearch(search);
      setLoading(false);
      if (sameContext && currentResult.current) {
        openedRoute.current = { catalog: loadedCatalog, search: location.search, refreshVersion, savedRevision };
        return;
      }
      const runs = pinned ? [] : await rpc<Run[]>("list_runs");
      let pythonPreview: Run | undefined;
      if (!pinned && browserRuntime && saved && requested && /\.py$/i.test(requested)) {
        const revision = draft
          ? Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(nextText))),
            byte => byte.toString(16).padStart(2, "0")).join("")
          : saved.revision;
        pythonPreview = runs.find((run) => run.action === "compile" && run.status === "succeeded" &&
          run.files?.[requested]?.revision === revision);
      }
      const recent = pinned ?? runs.find((run) =>
        run.recipe_path === candidate?.path && run.status === "succeeded" &&
        run.recipe?.routine.source === requested && run.action === "compile" && !run.editor_draft,
      ) ?? runs.find((run) =>
        run.recipe_path === candidate?.path && run.status === "succeeded" && run.recipe?.routine.source === requested,
      ) ?? pythonPreview;
      if (recent && use && !active.current && contextRef.current === context) {
        const recorded = await recordedResult(pinned ?? await rpc<Run>("get_run", { id: recent.id }), pinned ? intent.point : undefined);
        if (use && !active.current && contextRef.current === context) {
          setResult(recent === pythonPreview ? { ...recorded, draftSource: requested, draftText: nextText } : recorded);
        }
      }
      if (use && contextRef.current === context) openedRoute.current = { catalog: loadedCatalog, search: location.search, refreshVersion, savedRevision };
    }
    load(catalog).catch((reason) => {
      if (use) {
        if (!sourceLoaded) {
          contextRef.current = "";
          latestText.current = "";
          setFile(null);
          setPath("");
          setRequestedPath("");
          setRecipe(null);
          setText("");
          setSnapshot("");
          setPoint(0);
          setResult(null);
          setSettledSearch(search);
        }
        setError(describeError(reason));
        setLoading(false);
      }
    });
    return () => { use = false; };
  }, [catalog, location.pathname, location.search, refreshVersion, savedRevision, share]);

  const edit = useCallback((value: string) => {
    if (!file || snapshot) return;
    latestText.current = value;
    setText(value);
    if (file.text === value && !pendingWrites.current.has(file.path)) dropDraft(root, file.path);
    else keepDraft(root, file, value);
  }, [file, root, snapshot]);

  const save = useCallback(async () => {
    if (!file || snapshot || file.text === latestText.current || pendingWrites.current.has(file.path)) return;
    const context = contextRef.current;
    pendingWrites.current.add(file.path);
    try {
      const submittedText = latestText.current;
      const saved = await rpc<ProjectFile>("write_file", { path: file.path, text: submittedText, revision: file.revision });
      const nextText = readDraft(root, file.path)?.text ?? submittedText;
      if (nextText === saved.text) dropDraft(root, file.path);
      else keepDraft(root, saved, nextText);
      if (context === contextRef.current && mounted.current) {
        setFile(saved);
        setNotice(`Saved ${file.path}`);
        setError("");
      }
    } catch (reason) {
      if (context === contextRef.current && mounted.current) setError(describeError(reason));
      const draft = readDraft(root, file.path);
      if (draft && draft.text === draft.file.text) dropDraft(root, file.path);
    } finally {
      pendingWrites.current.delete(file.path);
    }
  }, [file, root, snapshot]);

  const editGenerated = useCallback(async (draft: { path: string; text: string }) => {
    const existing = readDraft(root, draft.path);
    if (existing && existing.text !== draft.text && !window.confirm("Replace the current editor draft?")) return false;
    try {
      const saved = draft.path === file?.path && !snapshot ? file : await rpc<ProjectFile>("read_file", { path: draft.path });
      dropDraft(root, saved.path);
      keepDraft(root, saved, draft.text);
      if (saved.path === path && !snapshot) edit(draft.text);
      else navigate(route({ source: saved.path }));
      return true;
    } catch (reason) {
      setError(describeError(reason));
      return false;
    }
  }, [edit, file, path, root, snapshot, navigate]);

  const loadBuilderResult = useCallback(async (id: string) => {
    try {
      const run = await rpc<Run>("get_run", { id });
      const result = await recordedResult(run);
      const source = run.recipe?.routine.source;
      if (source && source !== path) navigate(route({ source, run: id }));
      else setResult(result);
    } catch (reason) {
      setError(describeError(reason));
    }
  }, [navigate, path]);

  const refreshSavedGraph = useCallback(({ path: savedPath, revision }: Pick<ProjectFile, "path" | "revision">) => {
    if (!compilerRoute || snapshot || file?.path !== savedPath || file.revision === revision) return;
    if (readDraft(root, savedPath) || pendingWrites.current.has(savedPath)) {
      setNotice(changedWorkingFile);
      return;
    }
    refresh((version) => version + 1);
  }, [compilerRoute, file, root, snapshot]);

  const selectPath = useCallback((source: string) => {
    setRequestedPath(source);
    navigate(route({ source }));
  }, [navigate]);

  const openCreatedSource = useCallback((created: ProjectFile) => {
    setCatalog((current) => current ? {
      ...current,
      paths: [...new Set([...current.paths, created.path])].sort(),
    } : current);
    refresh((version) => version + 1);
    selectPath(created.path);
  }, [selectPath]);

  const openSavedRecipe = useCallback((saved: Recipe) => {
    const { name, routine } = saved.recipe;
    const summary = { path: saved.path, name, source: routine.source, kind: routine.kind };
    setCatalog((current) => current ? {
      ...current,
      recipes: [...current.recipes.filter((entry) => entry.path !== saved.path), summary]
        .sort((a, b) => a.path.localeCompare(b.path)),
      paths: [...new Set([...current.paths, routine.source])].sort(),
    } : current);
    refresh((version) => version + 1);
    navigate(route({ source: routine.source, recipe: saved.path }));
  }, [navigate]);

  const dirty = Boolean(file && !snapshot && file.text !== text);
  const supportsDraft = Boolean(recipe && draftKinds.has(recipe.recipe.routine.kind));
  const intent = searchIntent(location.search);
  const routeLoading = Boolean(catalog) && compilerRoute && (catalog?.share !== share || settledSearch !== location.search);
  const explicitRecipe = !snapshot && recipe && (intent.recipe === recipe.path ||
    (intent.share && !catalog?.workspace.share_error && catalog?.workspace.default_recipe === recipe.path))
    ? recipe.path : undefined;
  const canCompile = Boolean(recipe && location.pathname === "/" && !routeLoading && !loading && !snapshot && (!dirty || supportsDraft));
  const compileKey = recipe ? JSON.stringify([recipe.path, recipe.revision, point, file?.revision, text]) : "";

  const compile = useCallback(async (python?: PythonCompiler, pythonKey?: string) => {
    if (active.current || (python ? !file || file.path !== python.path || loading || routeLoading || snapshot || !compilerRoute
      : !recipe || !canCompile)) return;
    const controller = python ? new AbortController() : undefined;
    const request = { context: contextRef.current, id: undefined as string | undefined, controller };
    active.current = request;
    lastAttempt.current = pythonKey ?? compileKey;
    const capturedText = latestText.current;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      let run: Run;
      let capture: PythonCapture | undefined;
      if (python && controller) {
        capture = await python.capture(capturedText, controller.signal);
        controller.signal.throwIfAborted();
        run = await rpc<Run>("compile_python_capture", {
          ...capture,
          python_script: { path: python.path, text: capturedText },
        });
      } else if (recipe) {
        const params = { path: recipe.path, revision: recipe.revision, point_index: point };
        run = file && supportsDraft
          ? await rpc<Run>("compile_source", {
            ...params, source: file.path, text: capturedText, source_revision: file.revision,
          })
          : await rpc<Run>("submit", { ...params, action: "compile" });
      } else return;
      request.id = run.id;
      if (controller?.signal.aborted) {
        if (activePhases.has(run.status)) await rpc<Run>("cancel_run", { id: run.id });
        return;
      }
      if (mounted.current) setPendingRun(run.id);
      while (activePhases.has(run.status) && mounted.current && !controller?.signal.aborted) {
        await waitForRunUpdate(run.id, 300, controller?.signal);
        if (!mounted.current || controller?.signal.aborted) return;
        run = await rpc<Run>("get_run", { id: run.id });
      }
      if (!mounted.current || request.context !== contextRef.current || controller?.signal.aborted) return;
      const savedResult = await recordedResult(run);
      if (mounted.current && request.context === contextRef.current && !controller?.signal.aborted) {
        setResult({ ...savedResult, draftText: capturedText,
          ...(python && { draftSource: python.path, capture, captureKey: python.key }) });
      }
    } catch (reason) {
      if (mounted.current && request.context === contextRef.current && !controller?.signal.aborted) setError(describeError(reason));
    } finally {
      active.current = null;
      if (mounted.current) {
        setBusy(false);
        setPendingRun("");
      }
    }
  }, [recipe, canCompile, compileKey, compilerRoute, file, loading, point, routeLoading, snapshot, supportsDraft]);

  const cancel = useCallback(async () => {
    active.current?.controller?.abort();
    if (!active.current?.id) return;
    try {
      await rpc<Run>("cancel_run", { id: active.current.id });
    } catch (reason) {
      if (mounted.current) setError(describeError(reason));
    }
  }, []);

  const reload = useCallback(() => {
    if (dirty && !window.confirm("Discard this draft and reload the working file?")) return;
    dropDraft(root, path);
    refresh((value) => value + 1);
  }, [dirty, path, root]);

  const shownRecipes = (catalog?.recipes ?? []).filter((item) => item.source === path);
  const selection = {
    paths: catalog?.paths ?? [], draftPaths: draftPaths(root), selectedPath: requestedPath, path, snapshot, text,
    sourceInput: Boolean(snapshot && intent.sourceInput), explicitRecipe,
    dirty, recovered: dirty && Boolean(readDraft(root, path)?.recovered), loading: loading || routeLoading, externalLine, error, notice, canCompile, compileKey, busy, pendingRun, revision: file?.revision,
    result, recipe, recipes: shownRecipes, allRecipes: catalog?.recipes ?? [],
    hardware: Object.keys(catalog?.workspace.hardware_backends ?? {}),
    requiresSave: Boolean(recipe && dirty && !supportsDraft),
    point, points: pointCount(recipe), lastAttempt,
  };

  return {
    ...selection, edit, save, selectPath, openCreatedSource, openSavedRecipe,
    selectRecipe: (recipe: string) => navigate(route({ recipe })),
    selectPoint: (value: number) => setPoint(value),
    showSource: (source: string, line: number, run?: string, point?: number, sourceInput?: boolean) =>
      navigate(route({ source, line, run, point, sourceInput })),
    showController: (run: Run, pointIndex?: number) => navigate({
      pathname: "/run",
      search: `?run=${encodeURIComponent(run.id)}${pointIndex === undefined ? "" : `&point=${pointIndex}`}`,
      hash: "recorded-run",
    }),
    compile, cancel, reload, editGenerated, loadBuilderResult, refreshSavedGraph,
  };
}

function searchIntent(search: string): Intent {
  const params = new URLSearchParams(search);
  return {
    run: params.get("run") ?? undefined,
    source: params.get("source") ?? undefined,
    recipe: params.get("recipe") ?? undefined,
    line: Number(params.get("line")) || undefined,
    point: params.has("point") ? Number(params.get("point")) : undefined,
    sourceInput: params.get("source_input") === "1",
    share: params.get("share") || undefined,
  };
}
