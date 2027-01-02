import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import type { CSSProperties, KeyboardEvent, PointerEvent } from "react";
import "../../pulse/monaco";
import { useCompilerStore } from "../../stores/compilerStore";
import { useCircuitStore } from "../../stores/circuitStore";
import { useExperimentStore } from "../../stores/experimentStore";
import { Icon } from "../../design/icons";
import { history } from "../../design/history";
import PulseBuilderFrame from "../../pulse/PulseBuilderFrame";
import VisualTimeline from "./timeline/VisualTimeline";
import { browserRuntime } from "../../pulse/runtimeMode";
import ToolchainReadiness, { type ToolchainAccess } from "../../pulse/ToolchainReadiness";
import LearnButton from "../common/LearnButton";
import SourceEditor, { GateSourceEditor, type LineFocus, type SourceJump } from "./SourceEditor";
import OutputPanel from "./OutputPanel";
import ProjectJsonOutput from "./ProjectJsonOutput";
import CompilerToolbar, { CompilerExperimentActions } from "./CompilerToolbar";
import WorkspaceFiles from "./WorkspaceFiles";
import BrowserPulseControls from "./BrowserPulseControls";
import CircuitBuilder from "./CircuitBuilder";
import { usePulseCompiler, type PythonCompiler } from "./pulseCompiler";
import { ExperimentDialog, NewSourceDialog } from "./ProjectAuthoring";
import type { GeneratedRoutine } from "./authoring";
import "./compiler.css";

const BrowserPythonCompile = import.meta.env.VITE_PULSE_PYTHON_RUNTIME === "1"
  ? lazy(() => import("./BrowserPythonCompile")) : undefined;
const MIN_PANE_WIDTH = 300;
const MIN_EDITOR_HEIGHT = 200;
const MIN_BUILDER_HEIGHT = 200;
const STACK_WIDTH = 650;
const DEFAULT_HORIZONTAL = .5;
const DEFAULT_VERTICAL = .4;
const FILES_WIDTH_KEY = "pulse-console-compiler-files-width";
const MIN_FILES_WIDTH = 160;
const DEFAULT_FILES_WIDTH = 232;
const MAX_FILES_WIDTH = 352;
const COMPACT_QUERY = "(max-width: 47.99rem)";
type PaneView = "output" | "timeline" | "json";
type CompactPane = "files" | "source" | "output";
type CodeFocus = { pane: "source" | "output"; focus: LineFocus };
const isJsonFile = (path: string) => /\.(?:jsonc?|json5|jsonl|ndjson)$/i.test(path);
const stripButton = "rounded border border-[var(--border)] px-1.5 py-0.5 text-[10px] text-[var(--muted)] hover:text-[var(--text)]";

function savedRatio(key: string, fallback: number) {
  try {
    const saved = window.localStorage.getItem(key);
    const value = Number(saved);
    return saved && value > 0 && value < 1 ? value : fallback;
  } catch {
    return fallback;
  }
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), Math.max(min, max));
}

function initialFilesWidth() {
  try {
    const width = Number(localStorage.getItem(FILES_WIDTH_KEY));
    return width >= MIN_FILES_WIDTH && width <= MAX_FILES_WIDTH ? width : DEFAULT_FILES_WIDTH;
  } catch {
    return DEFAULT_FILES_WIDTH;
  }
}

const CompilerTab = ({ active = true, toolchain, savedRevision, starter }: {
  active?: boolean; toolchain: ToolchainAccess; savedRevision?: number; starter?: string;
}) => {
  const compiler = usePulseCompiler(savedRevision);
  const { search } = useLocation();
  const navigate = useNavigate();
  const autoCompile = useCompilerStore((state) => state.autoCompile);
  const codeLinks = useCompilerStore((state) => state.codeLinks);
  const fontScale = useExperimentStore((state) => state.fontScale);
  const setWorkspaceRecipe = useExperimentStore(state => state.setWorkspaceRecipe);
  const setCompilerExperiment = useExperimentStore(state => state.setCompilerExperiment);
  const setAutoCompile = useCompilerStore((state) => state.setAutoCompile);
  const builderPreference = useCircuitStore((state) => state.builderActive);
  const setBuilderActive = useCircuitStore((state) => state.setBuilderActive);
  const [mode, setMode] = useState<"pulse" | "gates">("pulse");
  const [builderOpened, setBuilderOpened] = useState(false);
  const builderActive = builderPreference ?? (mode === "gates" || /\.pulse\.json$/i.test(compiler.path));
  const [filesOpen, showFiles] = useState(() => window.matchMedia("(min-width: 64rem)").matches);
  const [pulseControlsOpen, showPulseControls] = useState(false);
  const [pythonCompiler, setPythonCompiler] = useState<PythonCompiler | null>(null);
  const [pythonOpened, setPythonOpened] = useState(false);
  const [pythonToolsHost, setPythonToolsHost] = useState<HTMLDivElement | null>(null);
  const [pythonReportHost, setPythonReportHost] = useState<HTMLDivElement | null>(null);
  const [paneView, setPaneView] = useState<{ key: string; view: PaneView; timelineOpened: boolean }>();
  const [compact, setCompact] = useState(() => window.matchMedia(COMPACT_QUERY).matches);
  const [compactSelection, setCompactSelection] = useState<{ key: string; pane: CompactPane }>();
  const [openFiles, setOpenFiles] = useState<string[]>([]);
  const closeButtons = useRef(new Map<string, HTMLButtonElement>());
  const workspaceFiles = useRef<HTMLElement>(null);
  const showFilesButton = useRef<HTMLButtonElement>(null);
  const focusAfterClose = useRef<string | null>();
  const rightPane = useRef<HTMLDivElement>(null);
  const [authoring, setAuthoring] = useState<
    { type: "source"; recorded?: { path: string; text: string }; imported?: { file: File; folder: string } } |
    { type: "experiment"; source: string; editing?: boolean; generated?: GeneratedRoutine }
  >();
  const [mappedLines, setMappedLines] = useState<number[]>([]);
  const [codeFocus, setCodeFocus] = useState<{ hover?: CodeFocus; selected?: CodeFocus }>({});
  const focusCode = useCallback((pane: CodeFocus["pane"], focus?: LineFocus, select = focus?.follow ?? false) => {
    if (!codeLinks) return;
    setCodeFocus(current => {
      if (select) return { selected: focus && { pane, focus } };
      if (!focus) return current.hover?.pane === pane ? { ...current, hover: undefined } : current;
      return current.hover?.pane === pane && current.hover.focus.line === focus.line &&
        current.hover.focus.column === focus.column && current.hover.focus.outputLine === focus.outputLine
        ? current : { ...current, hover: { pane, focus } };
    });
  }, [codeLinks]);
  const [localJump, setLocalJump] = useState<SourceJump>();
  const jumpCounter = useRef(0);
  const isPulse = mode === "pulse";
  const hasPulseControls = browserRuntime && isPulse && !compiler.snapshot && /\.mlir$/i.test(compiler.path);
  const projectJson = isPulse && isJsonFile(compiler.path);
  const hasTimeline = isPulse && /\.pulse\.json$/i.test(compiler.path);
  const builderOnly = hasTimeline && builderActive;
  const paneKey = JSON.stringify([compiler.path, compiler.snapshot]);
  const outputOnly = projectJson && !hasTimeline;
  const defaultCompactPane = outputOnly ? "output" : "source";
  // Files can open while the selected source is still loading.
  const compactPane = compactSelection?.key === (compactSelection?.pane === "files" ? search : paneKey)
    ? compactSelection.pane : defaultCompactPane;
  const filesVisible = isPulse && (compact ? compactPane === "files" : filesOpen);
  const requested = new URLSearchParams(search);
  const directJson = requested.get("source") === compiler.path && !requested.has("recipe") && !requested.has("visual");
  const selectedView = paneView?.key === paneKey ? paneView : undefined;
  const view = projectJson
    ? !hasTimeline ? "json" : selectedView?.view ?? (directJson ? "json" : "output")
    : "output";
  const focus = codeLinks ? codeFocus.hover ?? codeFocus.selected : undefined;
  const sourceHighlight = focus && view === "output" ? { ...focus.focus, follow: focus.pane === "output" } : undefined;
  const outputHighlight = focus && view === "output" ? { ...focus.focus, follow: focus.pane === "source" } : undefined;
  useEffect(() => setCodeFocus({}), [active, paneKey, view, compiler.text, codeLinks]);
  const timelineMounted = hasTimeline && !compiler.loading && selectedView?.timelineOpened;
  const hasSourceTab = !compiler.snapshot && compiler.path && !projectJson;
  const tabs = [...new Set([...openFiles, ...(hasSourceTab ? [compiler.path] : [])])];
  useEffect(() => {
    if (!hasSourceTab) return;
    setOpenFiles(paths => paths.includes(compiler.path) ? paths : [...paths, compiler.path]);
  }, [compiler.path, hasSourceTab]);
  useEffect(() => {
    history.clear("timeline:");
  }, [compiler.path, compiler.snapshot]);

  useEffect(() => {
    const media = window.matchMedia(COMPACT_QUERY);
    const update = () => setCompact(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  function selectCompactPane(pane: CompactPane) {
    setCompactSelection({ key: pane === "files" ? search : paneKey, pane });
  }

  function selectPaneView(view: PaneView) {
    setPaneView({ key: paneKey, view, timelineOpened: view === "timeline" || Boolean(selectedView?.timelineOpened) });
  }

  function openWorkingFile(path: string) {
    setLocalJump(undefined);
    if (compact) selectCompactPane(isJsonFile(path) && !/\.pulse\.json$/i.test(path) ? "output" : "source");
    if (isJsonFile(path) && path === compiler.path && !compiler.snapshot) selectPaneView("json");
    else compiler.selectPath(path);
  }

  useLayoutEffect(() => {
    const path = focusAfterClose.current;
    if (path === undefined) return;
    focusAfterClose.current = undefined;
    const target = path === null ? showFilesButton.current ?? workspaceFiles.current : closeButtons.current.get(path);
    target?.focus();
  }, [openFiles]);

  function closeFile(path: string) {
    const index = tabs.indexOf(path);
    const remaining = tabs.filter(file => file !== path);
    const neighbor = remaining[index] ?? remaining[index - 1];
    focusAfterClose.current = neighbor ?? null;
    setOpenFiles(remaining);
    if (!compiler.snapshot && path === compiler.path) compiler.selectPath(neighbor ?? "");
  }
  useEffect(() => {
    if (active && new URLSearchParams(search).get("visual") === "recorded") {
      setMode("pulse");
      setBuilderActive(true);
    }
  }, [active, search, setBuilderActive]);
  useEffect(() => {
    if (builderActive) setBuilderOpened(true);
  }, [builderActive]);
  useEffect(() => {
    if (!active || compiler.loading || !compiler.recipe) return;
    const intent = new URLSearchParams(search);
    if (intent.get("edit") !== "experiment" || intent.get("recipe") !== compiler.recipe.path) return;
    setMode("pulse");
    setAuthoring({ type: "experiment", source: compiler.recipe.recipe.routine.source, editing: true });
    intent.delete("edit");
    navigate({ pathname: "/", search: intent.toString() }, { replace: true });
  }, [active, compiler.loading, compiler.recipe, navigate, search]);
  const containerRef = useRef<HTMLDivElement>(null);
  const sidebarDrag = useRef({ x: 0, width: DEFAULT_FILES_WIDTH });
  const leftPaneRef = useRef<HTMLDivElement>(null);
  const explorerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 920, height: 600 });
  const [verticalBudget, setVerticalBudget] = useState(640);
  const [hSplitRatio, setHSplitRatio] = useState(() => savedRatio("pulse-console-compiler-horizontal", DEFAULT_HORIZONTAL));
  const [vSplitRatio, setVSplitRatio] = useState(() => savedRatio("pulse-console-compiler-vertical", DEFAULT_VERTICAL));
  const [filesWidth, setFilesWidth] = useState(initialFilesWidth);
  const [dragging, setDragging] = useState(false);
  const stacked = compact || dimensions.width < STACK_WIDTH * fontScale;
  const minPaneWidth = MIN_PANE_WIDTH * fontScale;
  const editorFontSize = Math.round((compact ? 14 : stacked ? 12 : 13) * fontScale);

  useEffect(() => {
    const container = containerRef.current;
    const left = leftPaneRef.current;
    const explorer = explorerRef.current;
    if (!container || !left || !explorer) return;
    const measure = () => {
      const { width } = container.getBoundingClientRect();
      const { height } = left.getBoundingClientRect();
      if (!width || !height) return;
      const budget = Math.max(580, window.innerHeight - explorer.getBoundingClientRect().top - window.scrollY - 24);
      setDimensions((old) => old.width === width && old.height === height ? old : { width, height });
      setVerticalBudget((old) => old === budget ? old : budget);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    observer.observe(left);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("pulse-console-compiler-horizontal", String(hSplitRatio));
      localStorage.setItem("pulse-console-compiler-vertical", String(vSplitRatio));
      localStorage.setItem(FILES_WIDTH_KEY, String(filesWidth));
    } catch { /* Private browsing can block local storage. */ }
  }, [filesWidth, hSplitRatio, vSplitRatio]);

  const { compile: compileSource, save, busy, dirty, lastAttempt, externalLine, text: sourceText } = compiler;
  const pythonSource = Boolean(browserRuntime && BrowserPythonCompile && !compiler.snapshot && /\.py$/i.test(compiler.path));
  useEffect(() => {
    if (pythonSource) setPythonOpened(true);
  }, [pythonSource]);
  const python = pythonSource && pythonCompiler?.path === compiler.path ? pythonCompiler : undefined;
  const canCompile = pythonSource ? Boolean(python && !python.runningScript && !compiler.loading && sourceText.trim()) : compiler.canCompile;
  const canAutoCompile = canCompile && (!python || python.automatic);
  const compileKey = python ? JSON.stringify([python.path, python.key, compiler.revision, sourceText]) : compiler.compileKey;
  const preparedCapture = useRef<AbortController>();
  const compile = useCallback(() => {
    if (canCompile) {
      preparedCapture.current = undefined;
      void compileSource(python, compileKey);
    }
  }, [canCompile, compileKey, compileSource, python]);
  const { explicitRecipe } = compiler;
  const experimentPath = compiler.recipe?.path ?? "";
  const compiledCapture = !experimentPath && python && compiler.result?.run.status === "succeeded" &&
    compiler.result.draftSource === compiler.path && compiler.result.draftText === sourceText &&
    compiler.result.captureKey === python.key ? compiler.result.capture : undefined;
  const recordedSource = Boolean(compiler.snapshot || requested.has("run"));
  const selectedRecipe = recordedSource ? compiler.result?.run.recipe : compiler.recipe?.recipe;
  const experimentName = isPulse && !compiler.loading && selectedRecipe?.name;
  useEffect(() => {
    if (active || compiledCapture) {
      if (recordedSource) return;
      if (compiler.loading) setCompilerExperiment({ path: "", dirty: false });
      else setCompilerExperiment({ path: experimentPath, dirty, capture: compiledCapture });
    }
  }, [active, compiler.loading, recordedSource, experimentPath, dirty, compiledCapture, setCompilerExperiment]);
  useEffect(() => {
    if (active && !compiler.loading && explicitRecipe) setWorkspaceRecipe(explicitRecipe);
  }, [active, compiler.loading, explicitRecipe, setWorkspaceRecipe]);
  // A shared link compiles its experiment on opening, so it shows the schedule it was shared with.
  const compileShared = Boolean(explicitRecipe) && new URLSearchParams(search).has("share");
  useEffect(() => {
    if (!active || authoring || !(autoCompile || compileShared) || !isPulse || !canAutoCompile || busy || lastAttempt.current === compileKey) return;
    const preparation = !dirty && python?.prepare ? new AbortController() : undefined;
    if (preparation) {
      preparedCapture.current = preparation;
      python?.prepare?.(preparation.signal);
    }
    const timer = window.setTimeout(compile, 650);
    return () => {
      window.clearTimeout(timer);
      if (preparation && preparedCapture.current === preparation) {
        preparedCapture.current = undefined;
        preparation.abort();
      }
    };
  }, [active, authoring, autoCompile, compileShared, isPulse, canAutoCompile, busy, compileKey, compile, dirty, lastAttempt, python]);

  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (!active || authoring || !isPulse || (!event.ctrlKey && !event.metaKey)) return;
      if (event.target instanceof HTMLElement && event.target.closest("#pulse-assistant, #pulse-settings")) return;
      // A held key, an input composition, and an open modal dialog run no command. A key that
      // would run one is still consumed, so the browser does not act on it instead.
      const ignored = event.repeat || event.isComposing ||
        [...document.querySelectorAll("dialog[open]")].some(dialog => dialog.matches(":modal"));
      if (event.key === "Enter") {
        event.preventDefault();
        if (!ignored) compile();
      }
      if (event.key.toLowerCase() === "s" && dirty) {
        event.preventDefault();
        if (!ignored) save();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [active, authoring, compile, save, dirty, isPulse]);

  const split = useCallback((ratio: number, vertical: boolean) => {
    if (vertical) {
      const height = leftPaneRef.current?.clientHeight ?? MIN_BUILDER_HEIGHT + MIN_EDITOR_HEIGHT;
      setVSplitRatio(clamp(ratio, MIN_BUILDER_HEIGHT / height, 1 - MIN_EDITOR_HEIGHT / height));
    } else {
      const width = containerRef.current?.clientWidth ?? STACK_WIDTH;
      setHSplitRatio(clamp(ratio, minPaneWidth / width, 1 - minPaneWidth / width));
    }
  }, [minPaneWidth]);

  const drag = (event: PointerEvent<HTMLDivElement>, vertical: boolean) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    const bounds = (vertical ? leftPaneRef.current : containerRef.current)?.getBoundingClientRect();
    if (!bounds) return;
    split(vertical ? (event.clientY - bounds.top) / bounds.height : (event.clientX - bounds.left) / bounds.width, vertical);
  };
  const startDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setDragging(true);
  };
  const keyResize = (event: KeyboardEvent<HTMLDivElement>, vertical: boolean) => {
    const increase = vertical ? "ArrowDown" : "ArrowRight";
    const decrease = vertical ? "ArrowUp" : "ArrowLeft";
    if (![increase, decrease, "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const current = vertical ? actualVertical : actualHorizontal;
    split(event.key === "Home" ? 0 : event.key === "End" ? 1 : current + (event.key === increase ? .03 : -.03), vertical);
  };
  const resizeFiles = (width: number) => setFilesWidth(Math.round(clamp(width, MIN_FILES_WIDTH, MAX_FILES_WIDTH)));
  const startFilesDrag = (event: PointerEvent<HTMLDivElement>) => {
    sidebarDrag.current = { x: event.clientX, width: filesWidth };
    startDrag(event);
  };
  const dragFiles = (event: PointerEvent<HTMLDivElement>) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    resizeFiles(sidebarDrag.current.width + event.clientX - sidebarDrag.current.x);
  };
  const keyResizeFiles = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "Home") resizeFiles(MIN_FILES_WIDTH);
    else if (event.key === "End") resizeFiles(MAX_FILES_WIDTH);
    else resizeFiles(filesWidth + (event.key === "ArrowRight" ? 16 : -16));
  };
  const actualHorizontal = clamp(hSplitRatio, minPaneWidth / dimensions.width, 1 - minPaneWidth / dimensions.width);
  const actualVertical = clamp(vSplitRatio, MIN_BUILDER_HEIGHT / dimensions.height, 1 - MIN_EDITOR_HEIGHT / dimensions.height);
  const jump = useMemo(() => localJump ?? (externalLine ? { line: externalLine, sequence: 0 } : undefined), [localJump, externalLine]);
  const toggleBuilder = () => setBuilderActive(!builderActive);
  const closeAuthoring = () => setAuthoring(undefined);
  const compileToolbar = isPulse && <div className="compiler-compile-toolbar shrink-0">
    <CompilerToolbar
      onCompile={() => {
        if (compact) {
          selectPaneView("output");
          selectCompactPane("output");
        }
        compile();
      }}
      onCancel={compiler.cancel} canCompile={canCompile} isCompiling={busy}
      canCancel={Boolean(compiler.pendingRun || (python && busy))} autoCompile={autoCompile} setAutoCompile={setAutoCompile}
      recipe={compiler.loading ? "" : compiler.recipe?.path ?? ""} point={compiler.point} points={compiler.points}
      onPoint={compiler.selectPoint}
    />
    {active && !compiler.loading && compiler.recipe && !compiler.snapshot && (
      <ToolchainReadiness path={compiler.recipe.path} revision={compiler.recipe.revision} action="compile" access={toolchain} />
    )}
  </div>;
  const fileTools = active && !compiler.snapshot && <div className="space-y-2">
    <LearnButton topic="pulse_lab_compiler" compact />
    {compiler.path && !compiler.loading && (!projectJson || hasTimeline) && <CompilerExperimentActions
      recipe={compiler.recipe?.path} recipes={compiler.recipes}
      onRecipe={compiler.selectRecipe}
      onConfigure={() => setAuthoring({ type: "experiment", source: compiler.path })}
      onEdit={() => setAuthoring({ type: "experiment", source: compiler.path, editing: true })} />}
    {hasPulseControls && <button type="button" className="pl-button pl-button--sm" aria-expanded={pulseControlsOpen}
      aria-controls="browser-pulse-controls" disabled={compiler.loading}
      onClick={() => {
        showPulseControls(open => !open);
        if (compact) selectCompactPane("source");
      }}>Pulse controls</button>}
    {pythonSource && <div ref={setPythonToolsHost} />}
  </div>;

  return (
    <div ref={explorerRef} className={`pulse-compiler flex min-w-0 flex-col gap-3 ${stacked ? "is-stacked" : ""} ${compact ? "is-compact" : ""} ${dragging ? "is-dragging" : ""}`}
      style={stacked ? undefined : { height: verticalBudget }}>
      {active && authoring?.type === "source" && (
        <NewSourceDialog close={closeAuthoring} recorded={authoring.recorded} imported={authoring.imported} onCreated={(file) => {
          closeAuthoring();
          if (compact) selectCompactPane("source");
          compiler.openCreatedSource(file);
        }} />
      )}
      {active && authoring?.type === "experiment" && (
        <ExperimentDialog close={closeAuthoring}
          sourcePath={authoring.source} sourceText={authoring.source === compiler.path ? sourceText : ""}
          paths={compiler.paths} recipes={compiler.allRecipes} hardware={compiler.hardware}
          existing={authoring.editing ? compiler.recipe ?? undefined : undefined} generated={authoring.generated}
          onSaved={(recipe) => { closeAuthoring(); compiler.openSavedRecipe(recipe); }}
        />
      )}
      <header className="compiler-heading flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 flex-1">
          <h1 className="pl-page-head__title">Compiler Explorer</h1>
          {compiler.recovered && <p role="status" className="mt-1 text-xs text-[var(--pl-fg-muted)]">Recovered unsaved edits.</p>}
          {experimentName && <div className="mt-1 flex flex-wrap items-baseline gap-x-3 gap-y-1 text-xs text-[var(--pl-fg-muted)]">
            <p className="min-w-0 break-words">
              {recordedSource ? "Recorded experiment" : "Experiment"} · <span className="font-medium text-[var(--pl-fg)]">{experimentName}</span>
            </p>
            {!recordedSource && dirty && <span role="status" className="min-w-0 break-words">
              {compiler.requiresSave ? "Save the working source to compile and run it." : "Save this draft to run your changes."}
            </span>}
          </div>}
        </div>
        {!recordedSource && experimentPath && canCompile && !dirty && <Link className="pl-button pl-button--sm compiler-run-link"
          to={{ pathname: "/run", search: new URLSearchParams({ recipe: experimentPath }).toString() }}>Open in Run</Link>}
        {isPulse && (pythonSource || pythonOpened) && BrowserPythonCompile && <Suspense fallback={null}>
          <BrowserPythonCompile ref={setPythonCompiler} path={compiler.path} paths={compiler.paths} source={sourceText}
            loading={compiler.loading} compiling={busy} visible={active && pythonSource}
            toolsHost={pythonToolsHost} reportHost={pythonReportHost}
            onJump={line => {
              if (compact) selectCompactPane("source");
              setLocalJump({ line, sequence: ++jumpCounter.current });
            }}
            onRunScript={compact ? () => selectCompactPane("output") : undefined} />
        </Suspense>}
      </header>

      {compact && <div className="compiler-mobile-nav pl-segmented" role="group" aria-label="Compiler workspace view">
        {isPulse && <button ref={showFilesButton} type="button" aria-pressed={compactPane === "files"} aria-controls="compiler-workspace-files"
          onClick={() => selectCompactPane("files")}><Icon name="folder" size={15} />Files</button>}
        <button type="button" aria-pressed={compactPane === "source"} aria-controls="compiler-left-pane"
          disabled={outputOnly} onClick={() => selectCompactPane("source")}>{hasTimeline ? "Builder" : "Source"}</button>
        <button type="button" aria-pressed={compactPane === "output"} aria-controls="compiler-right-pane"
          onClick={() => selectCompactPane("output")}>Output</button>
      </div>}
      <div className="compiler-workbench flex min-h-0 min-w-0 flex-1 gap-2"
        style={{ "--compiler-files-width": `${filesWidth}px` } as CSSProperties}>
        {isPulse && (filesOpen || compact) && <><WorkspaceFiles panelRef={workspaceFiles} paths={compiler.paths} starter={starter}
          hidden={!filesVisible} compact={compact}
          activePath={compiler.snapshot ? "" : compiler.path} drafts={compiler.draftPaths}
          onOpen={source => {
            if (source !== compiler.path || compiler.snapshot || projectJson) openWorkingFile(source);
            else if (compact) selectCompactPane("source");
          }}
          onNew={() => setAuthoring({ type: "source" })} onClose={() => showFiles(false)}
          onImport={(file, folder) => setAuthoring({ type: "source", imported: { file, folder } })}
          tools={fileTools} />
          {!compact && <div className="compiler-files-separator pulse-compiler-separator group -mx-1 hidden w-1.5 shrink-0 cursor-col-resize items-center justify-center rounded hover:bg-[var(--accent)]/30"
            onPointerDown={startFilesDrag} onPointerMove={dragFiles} onLostPointerCapture={() => setDragging(false)}
            onKeyDown={keyResizeFiles} onDoubleClick={() => setFilesWidth(DEFAULT_FILES_WIDTH)} tabIndex={0}
            role="separator" aria-orientation="vertical" aria-label="Resize workspace files" aria-controls="compiler-workspace-files"
            aria-valuemin={MIN_FILES_WIDTH} aria-valuemax={MAX_FILES_WIDTH} aria-valuenow={filesWidth}>
            <div className="h-8 w-0.5 rounded-full bg-[var(--muted)]/30 transition-colors group-hover:bg-[var(--accent)]" />
          </div>}
        </>}
        <div ref={containerRef} hidden={compact && compactPane === "files"} className="pulse-compiler-panes flex min-w-0 flex-1 overflow-hidden rounded-lg border border-[var(--border)]">
        {compact && compactPane !== "files" && (!outputOnly || compiler.result) && compileToolbar}
        <div ref={leftPaneRef} id="compiler-left-pane" hidden={compact && compactPane !== "source"} className="pulse-compiler-left flex min-w-0 flex-col overflow-hidden"
          style={stacked ? undefined : { width: `${actualHorizontal * 100}%` }}>
          {(!isPulse || (!compact && (!filesOpen || stacked))) && <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-[var(--pl-line)] bg-[var(--pl-surface-1)] px-2 py-1.5">
            {!isPulse && <button type="button" className="pl-button pl-button--sm" onClick={() => setMode("pulse")}>Pulse Compiler</button>}
            {isPulse && !filesOpen && <button ref={showFilesButton} type="button" className="pl-button pl-button--sm"
              onClick={() => showFiles(true)}><Icon name="folder" size={14} /> Show workspace files</button>}
            {isPulse && stacked && !compact && <button type="button" className="pl-button pl-button--sm" onClick={() => {
              if (hasTimeline && view === "timeline") selectPaneView("output");
              rightPane.current?.focus({ preventScroll: true });
              rightPane.current?.scrollIntoView({ block: "start" });
            }}>View output</button>}
          </div>}
          <div id="compiler-builder" hidden={!builderActive} className={`pulse-compiler-builder flex min-w-0 flex-col overflow-hidden ${builderOnly ? "flex-1" : ""}`}
                style={stacked || builderOnly ? undefined : { height: `${actualVertical * 100}%` }}>
                <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2">
                  <span className="mr-auto text-[10px] uppercase tracking-wide text-[var(--muted)]">{isPulse ? "Pulse Builder" : "Circuit Builder"}</span>
                  <button className={stripButton} onClick={() => setMode("pulse")} aria-pressed={isPulse}>Pulse</button>
                  {!browserRuntime && <button className={stripButton} onClick={() => setMode("gates")} aria-pressed={!isPulse}>Gates</button>}
                  {!stacked && <button className={stripButton} title="Restore the original pane split sizes"
                    onClick={() => { setHSplitRatio(DEFAULT_HORIZONTAL); setVSplitRatio(DEFAULT_VERTICAL); }}>Reset splits</button>}
                  {builderOnly && dirty && !compiler.snapshot && <button type="button" className={stripButton}
                    onClick={save} disabled={compiler.loading}>Save draft</button>}
                  <button className={stripButton} onClick={toggleBuilder}>Collapse</button>
                </div>
                <div className="min-h-0 flex-1 overflow-auto">
                  <div hidden={!isPulse} className="h-full">
                    {(builderOpened || builderActive) && (
                      <PulseBuilderFrame contextReady={!compiler.loading} source={compiler.path} recipe={compiler.recipe?.path} onDraft={compiler.editGenerated} onCompiled={compiler.loadBuilderResult} onSaved={compiler.refreshSavedGraph}
                        onRegister={generated => setAuthoring({ type: "experiment", source: generated.path, generated })}
                      />
                    )}
                  </div>
                  {!isPulse && <CircuitBuilder />}
                </div>
              </div>
              {!stacked && builderActive && !builderOnly && <div
                onPointerDown={startDrag} onPointerMove={(event) => drag(event, true)} onLostPointerCapture={() => setDragging(false)}
                onKeyDown={(event) => keyResize(event, true)} tabIndex={0}
                className="pulse-compiler-separator group relative z-10 flex h-1.5 shrink-0 cursor-row-resize items-center justify-center bg-[var(--border)]/50 transition-colors hover:bg-[var(--accent)]/30"
                role="separator" aria-orientation="horizontal" aria-label="Resize builder and source editor"
                aria-controls="compiler-builder" aria-valuenow={Math.round(actualVertical * 100)}>
                <div className="h-0.5 w-8 rounded-full bg-[var(--muted)]/30 transition-colors group-hover:bg-[var(--accent)]" />
              </div>}
          {hasPulseControls && pulseControlsOpen && <BrowserPulseControls key={compiler.path} source={sourceText}
            disabled={compiler.loading} onEdit={compiler.edit} />}
          <div className={`pulse-compiler-source flex min-h-0 min-w-0 flex-col overflow-hidden ${builderOnly ? "is-builder-only shrink-0" : "flex-1"}`}>
            {isPulse && (tabs.length > 0 || (compiler.snapshot && !projectJson)) && <div className="compiler-open-files flex min-w-0 shrink-0 items-stretch overflow-x-auto border-b border-[var(--border)] bg-[var(--bg)]" role="group" aria-label="Open files">
              {tabs.map(path => {
                const active = !compiler.snapshot && compiler.path === path;
                const filename = path.split("/").pop();
                return <div key={path} className={`flex shrink-0 items-stretch border-r border-[var(--border)] ${active ? "bg-[var(--panel)] text-[var(--text)]" : "text-[var(--muted)]"}`}>
                  <button type="button" title={path} aria-pressed={active} className="compiler-open-file truncate px-2.5 py-2 text-xs" onClick={() => { if (!active) compiler.selectPath(path); }}>
                    {filename}{compiler.draftPaths.includes(path) && <span role="img" aria-label="Unsaved changes"> ●</span>}
                  </button>
                  <button type="button" className="min-w-[24px] px-2 text-xs hover:bg-[var(--border)]/30" aria-label={`Close ${path}`}
                    ref={button => {
                      if (button) closeButtons.current.set(path, button);
                      else closeButtons.current.delete(path);
                    }} onClick={() => closeFile(path)}>×</button>
                </div>;
              })}
              {compiler.snapshot && !projectJson && <span className="shrink-0 bg-[var(--panel)] px-3 py-2 text-xs" title={compiler.path}>
                {compiler.path.split("/").pop()} · Recorded
              </span>}
            </div>}
            {!builderOnly && <div className="min-h-0 min-w-0 flex-1">
            {isPulse ? <SourceEditor
              path={compiler.path}
              compact={compact}
              value={sourceText} snapshot={compiler.snapshot} loading={compiler.loading} notice={compiler.notice} fontSize={editorFontSize}
              dirty={dirty} mappedLines={mappedLines} highlight={sourceHighlight}
              onLineFocus={codeLinks ? focus => focusCode("source", focus) : undefined}
              jump={jump} builderActive={builderActive} projectJson={projectJson}
              toggleBuilder={toggleBuilder} onPath={openWorkingFile}
              onNewSource={() => setAuthoring({ type: "source" })}
              capturedInput={compiler.sourceInput}
              showWorkingFile={!compiler.sourceInput || compiler.paths.includes(compiler.path)}
              onUseCapturedDraft={compiler.sourceInput && !compiler.loading && compiler.paths.includes(compiler.path)
                ? () => void compiler.editGenerated({ path: compiler.path, text: sourceText }) : undefined}
              onEdit={compiler.edit} onSave={save} onReload={compiler.reload}
            /> : <GateSourceEditor toggle={toggleBuilder} expanded={builderActive} fontSize={editorFontSize} compact={compact} />}
            </div>}
          </div>
        </div>

        {!stacked && <div
          onPointerDown={startDrag} onPointerMove={(event) => drag(event, false)} onLostPointerCapture={() => setDragging(false)}
          onKeyDown={(event) => keyResize(event, false)} tabIndex={0}
          className="pulse-compiler-separator group relative z-10 flex w-1.5 shrink-0 cursor-col-resize items-center justify-center bg-[var(--border)]/50 transition-colors hover:bg-[var(--accent)]/30"
          role="separator" aria-orientation="vertical" aria-label="Resize source and output panels"
          aria-controls="compiler-right-pane" aria-valuenow={Math.round(actualHorizontal * 100)}>
          <div className="h-8 w-0.5 rounded-full bg-[var(--muted)]/30 transition-colors group-hover:bg-[var(--accent)]" />
        </div>}

        <div ref={rightPane} id="compiler-right-pane" hidden={compact && compactPane !== "output"} tabIndex={-1}
          className="pulse-compiler-output flex min-h-0 min-w-0 flex-1 scroll-mt-24 flex-col overflow-hidden">
          {hasTimeline && <div className="shrink-0 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2">
            <div className="pl-segmented" role="group" aria-label="Compiler pane view">
              <button type="button" aria-pressed={view === "output"} aria-controls="compiler-output" onClick={() => selectPaneView("output")}>
                {compact ? "Artifacts" : "Output"}
              </button>
              <button type="button" aria-pressed={view === "timeline"} aria-controls="compiler-timeline" disabled={compiler.loading}
                onClick={() => selectPaneView("timeline")}>Timeline</button>
              <button type="button" aria-pressed={view === "json"} aria-controls="compiler-json" disabled={compiler.loading}
                onClick={() => selectPaneView("json")}>JSON</button>
            </div>
          </div>}
          <div id="compiler-output" hidden={view !== "output"} role="region" aria-label="Compiler output"
            className={`${view === "output" ? "flex" : "hidden"} min-h-0 min-w-0 flex-1 flex-col overflow-hidden`}>
            {!compact && compileToolbar}
            {pythonSource && <div ref={setPythonReportHost} className="shrink-0" />}
            <div className="min-h-0 flex-1">
            {isPulse ? <OutputPanel linkSearch={search}
              result={compiler.result} busy={busy} error={compiler.error} source={compiler.path} sourceText={sourceText} fontSize={editorFontSize} compact={compact}
              revision={compiler.revision} recipeRevision={compiler.recipe?.revision} selectedPoint={compiler.recipe ? compiler.point : undefined} saved={!dirty} snapshot={compiler.snapshot}
              onJump={(path, line, run, openSnapshot, point, sourceInput) => {
                if (compact && !projectJson) selectCompactPane("source");
                if (openSnapshot) { setLocalJump(undefined); compiler.showSource(path, line, run, point, sourceInput); }
                else {
                  setLocalJump({ line, sequence: ++jumpCounter.current });
                  if (projectJson) selectPaneView("json");
                }
              }}
              onMappedLines={setMappedLines} highlight={outputHighlight} onLineFocus={(focus, select) => focusCode("output", focus, select)}
              onController={compiler.showController}
              onSaveMlir={(text, run, point) => {
                const suffix = point === undefined ? "" : `-point-${point + 1}`;
                setAuthoring({ type: "source", recorded: { path: `routines/scheduled-${run.id.slice(0, 8)}${suffix}.mlir`, text } });
              }}
            /> : <p className="p-3 text-xs text-[var(--muted)]">Open Pulse to compile a registered pulse experiment.</p>}
            </div>
          </div>
          {hasTimeline && <div id="compiler-timeline" hidden={view !== "timeline"} className="pulse-compiler-timeline min-h-0 min-w-0 flex-1 overflow-auto">
            {timelineMounted && <VisualTimeline key={compiler.path} text={sourceText} path={compiler.path}
              readOnly={Boolean(compiler.snapshot)} onEdit={compiler.edit} />}
          </div>}
          {projectJson && <div id="compiler-json" hidden={view !== "json"} className="min-h-0 min-w-0 flex-1 overflow-hidden">
            {view === "json" && <ProjectJsonOutput path={compiler.path} text={sourceText} snapshot={compiler.snapshot}
              loading={compiler.loading} error={compiler.error} notice={compiler.notice} dirty={dirty} line={jump?.line}
              fontSize={editorFontSize} onSave={hasTimeline ? save : undefined} onReload={compiler.reload}
              onWorkingFile={compiler.paths.includes(compiler.path) ? () => openWorkingFile(compiler.path) : undefined} />}
          </div>}
        </div>
      </div>
      </div>
    </div>
  );
};

export default CompilerTab;
