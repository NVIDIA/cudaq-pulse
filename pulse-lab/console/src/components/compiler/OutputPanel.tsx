import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Editor, { type OnMount } from "@monaco-editor/react";
import CopyButton from "../../design/CopyButton";
import { useCompilerStore, type OutputFilters } from "../../stores/compilerStore";
import { useExperimentStore } from "../../stores/experimentStore";
import { rpc, scopedUrl } from "../../pulse/rpc";
import { utf8ByteLength } from "../../pulse/utf8";
import { browserRuntime } from "../../pulse/runtimeMode";
import { mlirRegionEnds } from "../../pulse/browser/pythonMlirLocations";
import { configurePulseEditor } from "./mlirLanguage";
import { compilerWordWrap } from "./editorOptions";
import { Icon } from "../../design/icons";
import { uniqueMlirOperationLines, uniqueScheduledPythonLines } from "./mlirLineLinks";
import { monacoThemeFor } from "../../pulse/monacoTheme";
import { describeError, type Result, type Run } from "./pulseCompiler";
import ScheduleGantt from "./gantt/ScheduleGantt";
import { eventSource, linkLines } from "./gantt/scheduleLinks";
import type { LineFocus } from "./SourceEditor";
import { hideMlirLocations } from "../../../../web/mlir-locations.js";
import LearnButton from "../common/LearnButton";

const FILTER_KEYS: Array<{ key: keyof OutputFilters; label: string }> = [
  { key: "comments", label: "Comments" },
  { key: "directives", label: "Directives" },
  { key: "blankLines", label: "Blanks" },
  { key: "labels", label: "Labels" },
];
const KNOWN = {
  captured_mlir: { label: "Captured Pulse MLIR", language: "mlir" },
  scheduled_mlir: { label: "Scheduled MLIR", language: "mlir" },
  pulse: { label: "Pulse MLIR", language: "mlir" },
  qop: { label: "QOP MLIR", language: "mlir" },
  cudm: { label: "CuDM MLIR", language: "mlir" },
  llvm: { label: "LLVM IR", language: "plaintext" },
  controller: { label: "Controller JSON", language: "json" },
  compile_target: { label: "Compile target JSON", language: "json" },
  python_symbolic_sweep: { label: "Python sweep capture", language: "json" },
} as const;
const TRACE = "@trace";
const EMPTY_DIAGNOSTICS: NonNullable<Run["diagnostics"]> = [];
const legacyPythonBanner = /^(?:\/\/ (?:Python (?:source|device|import) SHA-256 [a-f0-9]{64}[^\r\n]*|Captured Python source SHA-256 [a-f0-9]{64}|CUDA-Q Pulse Python capture, CPython [^\r\n]*, packed schema [\d.]+)\r?\n)+/;

type Choice = { name: string; label: string; language: string; local: boolean };
type ArtifactData = { text: string; encoding: "utf-8" | "base64" | "download"; downloadUrl: string; size?: number };
type SourceLocation = { path: string; line: number; column?: number };
type OutputLine = { number: number; text: string; source?: SourceLocation };
type OutputPanelProps = {
  /** The route's query, whose artifact and event parameters choose the output and schedule event to show. */
  linkSearch?: string;
  result: Result | null;
  busy: boolean;
  error: string;
  source: string;
  revision?: string;
  recipeRevision?: string;
  selectedPoint?: number;
  saved: boolean;
  sourceText: string;
  fontSize: number;
  compact?: boolean;
  snapshot: string;
  onJump: (path: string, line: number, runId: string, openSnapshot: boolean, point?: number, sourceInput?: boolean) => void;
  onMappedLines: (lines: number[]) => void;
  highlight?: LineFocus;
  onLineFocus?: (focus?: LineFocus, select?: boolean) => void;
  onController: (run: Run, point?: number) => void;
  onSaveMlir: (text: string, run: Run, point?: number) => void;
};
const action = "rounded border border-[var(--border)] px-1.5 py-0.5 text-[10px] text-[var(--muted)] hover:text-[var(--text)] hover:bg-[var(--border)] disabled:opacity-50";

function BrowserPythonPoint({ runId, inputRevision, index, sweepAvailable }: {
  runId: string; inputRevision: string; index: number; sweepAvailable: boolean;
}) {
  const [pending, setPending] = useState<"point" | "sweep">();
  const [error, setError] = useState("");

  async function download(sweep: boolean) {
    if (pending) return;
    setError("");
    setPending(sweep ? "sweep" : "point");
    try {
      const bundle = await rpc("export_browser_run", {
        id: runId, input_revision: inputRevision, index, ...(sweep && { sweep: true }),
      });
      const url = URL.createObjectURL(new Blob([JSON.stringify(bundle)], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `pulse-python-${runId.slice(0, 12)}-${sweep ? "sweep" : `point-${index + 1}`}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (reason) { setError(describeError(reason)); }
    finally { setPending(undefined); }
  }

  return <>
    <button type="button" className={action} disabled={Boolean(pending)} onClick={() => void download(false)}>
      {pending === "point" ? "Preparing browser point…" : `Download Python browser point ${index + 1}`}
    </button>
    {sweepAvailable && <button type="button" className={action} disabled={Boolean(pending)} onClick={() => void download(true)}>
      {pending === "sweep" ? "Preparing browser sweep…" : "Download Python browser sweep"}
    </button>}
    {error && <span role="alert" className="text-[var(--danger)]">{error}</span>}
  </>;
}

function sourceLocations(run: Run) {
  const file = run.recipe?.routine.source;
  const pinned = new Set([...(file ? [file] : []), ...Object.keys(run.files ?? {}), ...(run.source_inputs ?? []).map(input => input.path)]);
  return (path: string | undefined, line: unknown, column?: number): SourceLocation | undefined => {
    if (!path || !Number.isSafeInteger(line) || Number(line) < 1) return;
    const position = { line: Number(line), column: column && Number.isSafeInteger(column) && column > 0 ? column : undefined };
    if (pinned.has(path)) return { path, ...position };
    if (path.startsWith("/")) {
      const relative = [...pinned].filter(file => path.endsWith(`/${file}`));
      return relative.length === 1 ? { path: relative[0], ...position } : undefined;
    }
    if (run.files || path.includes("\\") || path.includes("://") || path.split("/").includes("..") || path.startsWith("<")) return;
    return { path, ...position };
  };
}

function irLines(text: string, run: Run, workingMlir?: { path: string; text: string }): OutputLine[] {
  const lines = text.split(/\r?\n/);
  const locations = new Map<string, SourceLocation>();
  const mapLocation = sourceLocations(run);
  const direct = (line: string) => {
    const loc = line.match(/\bloc\(("(?:[^"\\]|\\.)+"):([0-9]+):([0-9]+)\)\s*$/);
    if (!loc) return;
    try { return mapLocation(JSON.parse(loc[1]), Number(loc[2]), Number(loc[3])); }
    catch { return undefined; }
  };
  for (const text of lines) {
    const alias = text.match(/^\s*(#[\w.$-]+)\s*=\s*loc\("/)?.[1];
    const location = alias && direct(text);
    if (alias && location) locations.set(alias, location);
  }
  const locationOf = (text: string) => {
    const alias = text.match(/\bloc\((#[\w.$-]+)\)\s*$/)?.[1];
    return direct(text) ?? (alias ? locations.get(alias) : undefined);
  };
  const regions = mlirRegionEnds(lines);
  const closingLines = new Set(regions.values());
  const structural = workingMlir ? uniqueMlirOperationLines(workingMlir.text, lines, run.recipe?.routine.entry) : undefined;
  return lines.map((text, index) => {
    if (closingLines.has(index) || /^\s*(?:\/\/|#[\w.$-]+\s*=)/.test(text)) return { text, number: index + 1 };
    const line = structural?.get(index + 1);
    const close = regions.get(index);
    return { text, number: index + 1, source: locationOf(close === undefined ? text : lines[close]) ??
      (workingMlir && line ? { path: workingMlir.path, line } : undefined) };
  });
}

function traceLines(run: Run): OutputLine[] {
  const events = run.schedule?.events ?? run.schedule?.instructions ?? [];
  const mapLocation = sourceLocations(run);
  return events.map((event, index) => {
    const source = eventSource(event);
    const timing = event.start_ns !== undefined ? `${event.start_ns} ns` :
      event.start_ticks !== undefined ? `${event.start_ticks} ticks` :
        event.start_cycles !== undefined ? `${event.start_cycles} cycles` : "Untimed";
    const duration = event.duration_ns === undefined ? "" : ` +${event.duration_ns} ns`;
    return {
      number: index + 1,
      text: `${(timing + duration).padEnd(21)}${(event.channel ?? "").padEnd(18)}${event.operation ?? event.name ?? event.kind ?? event.id ?? "Instruction"}`,
      source: source && mapLocation(source.path, source.line),
    };
  });
}

function filteredLines(lines: OutputLine[], filters: OutputFilters, format: string) {
  return lines.filter(({ text }) => {
    const trimmed = text.trim();
    if (filters.blankLines && !trimmed) return false;
    if (format === "json") return true;
    if (filters.comments && /^(\/\/|;|#(?:\s|$))/.test(trimmed)) return false;
    if (filters.directives && /^(#[\w.$-]+\s*=|\.[\w.$-]+\s)/.test(trimmed)) return false;
    if (filters.labels && /^\^?[\w.$-]+(?:\([^)]*\))?\s*:(?:\s*(?:\/\/.*)?$)/.test(trimmed)) return false;
    return true;
  });
}

function compileTime(run?: Run) {
  if (run?.action !== "compile" || !run.started_at || !run.finished_at) return "";
  const duration = Date.parse(run.finished_at) - Date.parse(run.started_at);
  return Number.isFinite(duration) && duration >= 0 ? `${(duration / 1000).toFixed(2)} s` : "";
}

const OutputPanel = ({ linkSearch = "", result, busy, error, source, revision, recipeRevision, selectedPoint, saved, sourceText, fontSize, compact, snapshot, onJump, onMappedLines, highlight, onLineFocus, onController, onSaveMlir }: OutputPanelProps) => {
  const filters = useCompilerStore((state) => state.filters);
  const setFilter = useCompilerStore((state) => state.setFilter);
  const codeLinks = useCompilerStore((state) => state.codeLinks);
  const setCodeLinks = useCompilerStore((state) => state.setCodeLinks);
  const setOutputView = useCompilerStore((state) => state.setOutputView);
  const restored = useRef("");
  const theme = useExperimentStore((state) => state.theme);
  const [format, setFormat] = useState("");
  const [asset, setAsset] = useState<{ key: string; data: ArtifactData } | null>(null);
  const [capture, setCapture] = useState<{ key: string; text: string } | null>(null);
  const [assetError, setAssetError] = useState("");
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const [diagnosticFilter, setDiagnosticFilter] = useState("");
  const [selectedDiagnostic, setSelectedDiagnostic] = useState<number>();
  const [selectedLine, setSelectedLine] = useState(1);
  const [hoveredEvent, setHoveredEvent] = useState<number | null>(null);
  const [selectedEvent, setSelectedEvent] = useState<number | null>(null);
  const [pendingEvent, setPendingEvent] = useState<number>();
  const [editorReady, setEditorReady] = useState(false);
  const editorRef = useRef<Parameters<OnMount>[0]>();
  const monacoRef = useRef<Parameters<OnMount>[1]>();
  const decorations = useRef<string[]>([]);
  const codeDecorations = useRef<ReturnType<Parameters<OnMount>[0]["createDecorationsCollection"]>>();
  const run = result?.run;
  const point = result?.pointIndex;
  useEffect(() => {
    setHoveredEvent(null);
    setSelectedEvent(null);
    setPendingEvent(undefined);
  }, [run?.id, point]);
  useEffect(() => {
    setDiagnosticFilter("");
    setSelectedDiagnostic(undefined);
  }, [run?.id]);
  const routine = run?.recipe?.routine;
  const python = routine?.kind === "python" || (routine?.kind === "visual" && routine.options?.language === "python");
  const recordedPoint = result?.pointIndex ?? run?.point_index;
  const differentPoint = !snapshot && selectedPoint !== undefined && recordedPoint !== undefined && recordedPoint !== selectedPoint;
  const choices = useMemo<Choice[]>(() => {
    if (!run) return [];
    const names = Object.entries(run.artifacts ?? {}).flatMap(([name, artifact]) =>
      name === "schedule" || name === "schedule.json" || artifact.path?.split("/").pop() === "schedule.json" ? [] : [name]);
    const order = Object.keys(KNOWN);
    const rank = (name: string) => order.includes(name) ? order.indexOf(name) : order.length;
    return names.sort((a, b) => rank(a) - rank(b)).map<Choice>((name) => {
      const known = KNOWN[name as keyof typeof KNOWN];
      const file = run.artifacts?.[name]?.path;
      return {
        name,
        label: known?.label ?? file?.split("/").pop() ?? name,
        language: known?.language ?? (file?.endsWith(".json") ? "json" : file?.endsWith(".mlir") ? "mlir" : "plaintext"),
        local: false,
      };
    }).concat(run.schedule ? [
      { name: TRACE, label: "Schedule trace", language: "plaintext", local: true },
    ] : []);
  }, [run]);
  const selected = choices.find((choice) => choice.name === format) ?? choices[0];
  const key = `${run?.id ?? ""}:${result?.pointIndex ?? ""}:${selected?.name ?? ""}`;
  const artifact = asset?.key === key ? asset.data : null;
  const capturedKey = run?.artifacts?.captured_mlir && selected?.name === "scheduled_mlir" ? key : "";
  const capturedText = capturedKey && capture?.key === capturedKey ? capture.text : "";
  const awaitingCapture = Boolean(capturedKey && capture?.key !== capturedKey);

  useEffect(() => {
    let use = true;
    setAssetError("");
    setSelectedLine(1);
    if (!selected || selected.local || !run) return;
    rpc<ArtifactData>("read_artifact", { id: run.id, name: selected.name, ...(result?.pointIndex === undefined ? {} : { index: result.pointIndex }) })
      .then((data) => { if (use) setAsset({ key, data }); })
      .catch((reason) => { if (use) setAssetError(describeError(reason)); });
    return () => { use = false; };
  }, [key, result?.pointIndex, run, selected]);

  useEffect(() => {
    if (!capturedKey || !run) return;
    let use = true;
    rpc<ArtifactData>("read_artifact", { id: run.id, name: "captured_mlir", ...(point === undefined ? {} : { index: point }) })
      .then(data => { if (use) setCapture({ key: capturedKey, text: data.encoding === "utf-8" ? data.text : "" }); })
      .catch(() => { if (use) setCapture({ key: capturedKey, text: "" }); });
    return () => { use = false; };
  }, [capturedKey, point, run]);

  const notice = error || (run?.error ? describeError(run.error) : "");
  const keepsPreviousOutput = Boolean(notice && run?.status === "succeeded");
  const blocksOutput = Boolean(notice && !keepsPreviousOutput);
  const status = busy ? "Compiling…" : differentPoint ? `Earlier output · Point ${recordedPoint + 1}` : run?.status === "cancelled" ? "Cancelled" : notice ? "Error" : run?.status === "succeeded" ?
    run.action === "compile" ? "Compiled" : "Recorded" : run?.status ?? "";
  const diagnostics = run?.diagnostics ?? EMPTY_DIAGNOSTICS;
  const matchingDiagnostics = useMemo(() => {
    const query = diagnosticFilter.trim().toLocaleLowerCase();
    return diagnostics.flatMap((diagnostic, index) => {
      const message = describeError(diagnostic);
      return !query || message.toLocaleLowerCase().includes(query) ? [{ index, message }] : [];
    });
  }, [diagnosticFilter, diagnostics]);
  const selectedDiagnosticIndex = matchingDiagnostics.some(item => item.index === selectedDiagnostic)
    ? selectedDiagnostic : matchingDiagnostics[0]?.index;
  const selectedDiagnosticMessage = matchingDiagnostics.find(item => item.index === selectedDiagnosticIndex)?.message;
  const copiedDiagnostic = showDiagnostics ? selectedDiagnosticMessage : undefined;
  const compiledPath = result?.draftSource ?? run?.recipe?.routine.source;
  const currentSource = Boolean(run && (snapshot === run.id || source === compiledPath &&
    (result?.draftText !== undefined ? sourceText === result.draftText : saved && run.source_revision === revision)));
  const previousCompile = run?.action === "compile" && run.status === "succeeded" && !snapshot &&
    (!currentSource || keepsPreviousOutput);
  let sourceStatus = "";
  if (snapshot || !currentSource) sourceStatus = "Recorded source";
  else if (run?.editor_draft) sourceStatus = saved ? "Saved source" : "Editor draft";
  const loadedText = artifact?.encoding === "utf-8"
    ? selected?.language === "mlir" ? artifact.text.replace(legacyPythonBanner, "") : artifact.text
    : "";
  const linkedMlir = currentSource && /\.mlir$/i.test(source) &&
    (selected?.name === "pulse" || selected?.name === "scheduled_mlir") ? sourceText : undefined;
  const actualLines = useMemo(() => {
    if (!run || !selected) return [];
    if (selected.name === TRACE) return traceLines(run);
    if (!loadedText) return [];
    if (selected.language === "mlir") {
      const workingMlir = linkedMlir === undefined ? undefined : { path: source, text: linkedMlir };
      const rows = irLines(loadedText, run, workingMlir);
      if (!capturedText) return rows;
      const capturedRows = irLines(capturedText, run);
      const recorded = run.results?.find(result => result.index === (point ?? run.point_index));
      const bindings = { ...run.recipe?.parameters, ...recorded?.point, ...run.point };
      const origins = uniqueScheduledPythonLines(capturedText, rows.map(row => row.text), run.recipe?.routine.entry, bindings);
      return rows.map(row => {
        const from = origins.get(row.number);
        return row.source || from === undefined ? row : { ...row, source: capturedRows[from - 1]?.source };
      });
    }
    return loadedText.split(/\r?\n/).map((text, index) => ({ text, number: index + 1 }));
  }, [capturedText, linkedMlir, loadedText, point, run, selected, source]);
  const copyText = useCallback(() => actualLines.map(line => line.text).join("\n"), [actualLines]);
  const visible = useMemo(() => {
    const language = selected?.language ?? "";
    const rows = filteredLines(actualLines, filters, language);
    if (language !== "mlir") return rows;
    return rows.flatMap(row => {
      const text = hideMlirLocations(row.text);
      return text === null ? [] : [text === row.text ? row : { ...row, text }];
    });
  }, [actualLines, filters, selected]);
  const outputBySourceLine = useMemo(() => {
    const index = new Map<number, { line: number; outputLine: number; column?: number }[]>();
    if (codeLinks && currentSource) visible.forEach(({ source: location, number }, position) => {
      if (location?.path !== source) return;
      const rows = index.get(location.line) ?? [];
      rows.push({ line: position + 1, outputLine: number, column: location.column });
      index.set(location.line, rows);
    });
    return index;
  }, [codeLinks, currentSource, source, visible]);
  const display = useMemo(() => visible.map(({ text }) => text).join("\n"), [visible]);
  const events = useMemo(() => run?.schedule?.events ?? run?.schedule?.instructions ?? [], [run]);
  const linkFormat = selected?.name === TRACE ? "trace" : selected?.name === "scheduled_mlir" ? "scheduled_mlir" : "other";
  const flatSchedule = run?.schedule?.layout === "flat" && !run.schedule.truncated && !run.schedule.motion_events?.length;
  const links = useMemo(() => linkLines(events, visible, linkFormat, flatSchedule ? actualLines : undefined),
    [actualLines, events, flatSchedule, visible, linkFormat]);
  const linked = hoveredEvent ?? selectedEvent;
  const lineLinks = useRef(links);
  lineLinks.current = links;
  const linksEnabled = useRef(codeLinks);
  linksEnabled.current = codeLinks;
  const lastMappedRef = useRef<string>();

  useEffect(() => {
    const keys = [...outputBySourceLine.keys()];
    const sig = keys.join(",");
    if (sig === lastMappedRef.current) return;
    lastMappedRef.current = sig;
    onMappedLines(keys);
  }, [onMappedLines, outputBySourceLine]);

  const onOpen = (line: number) => {
    const loc = visible[line - 1]?.source;
    if (!loc || !run) return;
    const input = !run.files?.[loc.path] && run.source_inputs?.some(item => item.path === loc.path);
    onJump(loc.path, loc.line, run.id, !currentSource || loc.path !== source, result?.pointIndex, input);
  };
  const jump = useRef(onOpen);
  jump.current = onOpen;
  const lineFocus = useRef<(line?: number, follow?: boolean) => void>();
  lineFocus.current = (line, follow = false) => {
    if (!codeLinks) return;
    const row = line === undefined ? undefined : visible[line - 1];
    const loc = row?.source;
    onLineFocus?.(currentSource && row && loc?.path === source ? { line: loc.line, follow, outputLine: row.number } : undefined, follow);
  };
  const handleEditorMount: OnMount = useCallback((editor, monaco) => {
    editorRef.current = editor;
    monacoRef.current = monaco;
    codeDecorations.current = editor.createDecorationsCollection();
    setEditorReady(true);
    editor.onMouseMove(({ target }) => {
      if (!linksEnabled.current) return;
      lineFocus.current?.(target.position?.lineNumber);
      const event = target.position ? lineLinks.current.toEvent.get(target.position.lineNumber) : undefined;
      setHoveredEvent(event ?? null);
    });
    editor.onMouseLeave(() => { setHoveredEvent(null); lineFocus.current?.(); });
    editor.onDidChangeCursorPosition(event => {
      setSelectedLine(event.position.lineNumber);
      if (event.source === "keyboard") lineFocus.current?.(event.position.lineNumber, true);
    });
    editor.onMouseDown(({ target }) => {
      if (!target.position) return;
      const line = target.position.lineNumber;
      if (target.type === monaco.editor.MouseTargetType.GUTTER_LINE_NUMBERS) jump.current(line);
      lineFocus.current?.(line, true);
    });
  }, []);

  useEffect(() => {
    if (pendingEvent === undefined || !selected || (!selected.local && !artifact && !assetError) ||
        (awaitingCapture && !assetError)) return;
    const line = links.toLine.get(pendingEvent);
    if (line !== undefined && !assetError) {
      setSelectedLine(line);
      lineFocus.current?.(line, true);
      editorRef.current?.setPosition({ lineNumber: line, column: 1 });
      editorRef.current?.revealLineInCenter(line);
      setPendingEvent(undefined);
    } else if (selected.name !== TRACE) {
      setFormat(TRACE);
    } else {
      lineFocus.current?.(undefined, true);
      setPendingEvent(undefined);
    }
  }, [artifact, assetError, awaitingCapture, links, pendingEvent, selected]);

  useEffect(() => {
    setOutputView({ artifact: selected?.name, ...(selectedEvent !== null && { event: selectedEvent }) });
  }, [selected?.name, selectedEvent, setOutputView]);
  useEffect(() => () => setOutputView({}), [setOutputView]);

  // A link to this view names the output to show and the schedule event to select: apply them once to its result.
  useEffect(() => {
    const params = new URLSearchParams(linkSearch);
    const wanted = params.get("artifact");
    const event = Number(params.get("event") ?? NaN);
    if (!run || run.status !== "succeeded" || (!wanted && !Number.isInteger(event))) return;
    const applied = `${linkSearch}\0${run.id}`;
    if (restored.current === applied) return;
    restored.current = applied;
    if (wanted && choices.some(choice => choice.name === wanted)) setFormat(wanted);
    if (Number.isInteger(event) && event >= 0 && event < events.length) {
      setSelectedEvent(event);
      setPendingEvent(event);
    }
  }, [choices, events.length, linkSearch, run]);

  function inspectEvent(index: number) {
    setSelectedEvent(index);
    setPendingEvent(index);
    if (!links.toLine.has(index) && selected?.name !== TRACE && selected?.name !== "scheduled_mlir") {
      setFormat(run?.artifacts?.scheduled_mlir ? "scheduled_mlir" : TRACE);
    }
  }

  function hoverEvent(index: number | null) {
    setHoveredEvent(index);
    lineFocus.current?.(index === null ? undefined : links.toLine.get(index));
  }

  const lineForLink = !codeLinks || linked === null ? undefined : links.toLine.get(linked);
  useEffect(() => {
    const editor = editorRef.current;
    const monaco = monacoRef.current;
    if (!editor || !monaco) return;
    decorations.current = editor.deltaDecorations(decorations.current, lineForLink === undefined ? [] : [{
      range: new monaco.Range(lineForLink, 1, lineForLink, 1),
      options: { isWholeLine: true, className: "pl-mlir-link", linesDecorationsClassName: "pl-mlir-link-gutter" },
    }]);
    if (lineForLink !== undefined) editor.revealLineInCenterIfOutsideViewport(lineForLink);
  }, [lineForLink, display]);

  useEffect(() => {
    const editor = editorRef.current;
    const rows = highlight && !blocksOutput && !assetError ? outputBySourceLine.get(highlight.line) ?? [] : [];
    const match = highlight?.outputLine === undefined
      ? rows
      : rows.filter(({ outputLine }) => outputLine === highlight.outputLine);
    let sourceLine: string | undefined;
    if (highlight?.column !== undefined && match.length >= 2) {
      let start = 0;
      let line = 1;
      while (line < highlight.line && start < sourceText.length) {
        const next = sourceText.indexOf("\n", start);
        if (next === -1) break;
        start = next + 1;
        line++;
      }
      if (line === highlight.line) {
        const end = sourceText.indexOf("\n", start);
        const raw = end === -1 ? sourceText.slice(start) : sourceText.slice(start, end);
        sourceLine = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
      }
    }
    const byteColumn = sourceLine === undefined || highlight?.column === undefined ? undefined :
      utf8ByteLength(sourceLine.slice(0, highlight.column - 1)) + 1;
    const nearest = byteColumn === undefined ? 0 : Math.max(0, ...match.map(({ column }) => column && column <= byteColumn ? column : 0));
    const selected = nearest ? match.filter(({ column }) => column === nearest) : match;
    codeDecorations.current?.set(selected.map(({ line }) => ({
      range: { startLineNumber: line, startColumn: 1, endLineNumber: line, endColumn: 1 },
      options: { isWholeLine: true, className: "pulse-code-link", linesDecorationsClassName: "pulse-code-link-gutter" },
    })));
    if (highlight?.follow && selected.length) editor?.revealLineInCenterIfOutsideViewport(selected[0].line);
  }, [assetError, blocksOutput, editorReady, highlight, outputBySourceLine, sourceText]);

  const message = blocksOutput ? `Compilation error:\n\n${notice}` : assetError ||
    (artifact && artifact.encoding !== "utf-8" ? `Download this recorded artifact (${artifact.size ?? 0} bytes).`
      : selected && !selected.local && !artifact ? "Loading recorded output…" :
        actualLines.length ? "" : "Choose an experiment and compile its Pulse source.");
  const downloadHref = artifact?.downloadUrl.startsWith("/artifact?") ? scopedUrl(artifact.downloadUrl) : "";
  const outputFilters = <div className="compiler-output-filters flex flex-wrap items-center gap-1.5">
    {!compact && <span className="text-[10px] uppercase tracking-wide text-[var(--muted)]">Filter:</span>}
    {FILTER_KEYS.map(({ key, label }) => (
      <label key={key} className="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--muted)] hover:text-[var(--text)]">
        <input type="checkbox" checked={filters[key]} disabled={!actualLines.length || (selected?.language === "json" && key !== "blankLines")}
          onChange={(event) => setFilter(key, event.target.checked)} className="h-3 w-3 rounded border-[var(--border)] accent-[var(--accent)]" />
        {label}
      </label>
    ))}
  </div>;
  const sourceLineAction = visible[selectedLine - 1]?.source &&
    <button className={action} onClick={() => onOpen(selectedLine)}>Source line</button>;

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col">
      {blocksOutput && <span className="sr-only" role="alert">{notice}</span>}
      <div className="compiler-output-bar flex flex-wrap items-center gap-2 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2">
        <select value={selected?.name ?? ""} onChange={(event) => {
          setFormat(event.target.value);
          setHoveredEvent(null);
          setSelectedEvent(null);
          setPendingEvent(undefined);
          onLineFocus?.(undefined, true);
        }}
          className="compiler-output-format max-w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs font-medium text-[var(--text)]"
          aria-label="Compiler output" disabled={!choices.length}>
          {!choices.length && <option value="">Compiler output</option>}
          {choices.map((choice) => <option key={choice.name} value={choice.name}>{choice.label}</option>)}
        </select>
        {compact
          ? <details className="compiler-filter-menu"><summary>Filters</summary>{outputFilters}</details>
          : <div className="ml-2">{outputFilters}</div>}
        <button type="button" aria-pressed={codeLinks} title="Highlight corresponding source and output lines"
          className={`${action} compiler-code-links`} onClick={() => {
            setHoveredEvent(null);
            onLineFocus?.(undefined, true);
            setCodeLinks(!codeLinks);
          }}>
          <Icon name="link" size={13} /> Code links
        </button>
        <div className="compiler-output-status ml-auto flex flex-wrap items-center gap-2">
          {status && <span role="status" className={`text-[10px] ${notice && !differentPoint ? "text-danger" : busy || differentPoint ? "text-warning" : "text-[var(--pl-accent-fg)]"}`}>{status}</span>}
          {!busy && compileTime(run) && <span className="text-[10px] text-[var(--muted)]">{compileTime(run)}</span>}
          {!!diagnostics.length && (
            <button type="button" aria-expanded={showDiagnostics} onClick={() => setShowDiagnostics(!showDiagnostics)}
              className="rounded bg-warning-soft px-1.5 py-0.5 text-[9px] font-medium text-warning">
              Diagnostics ({diagnostics.length})
            </button>
          )}
          {compact && sourceLineAction}
        </div>
      </div>
      {keepsPreviousOutput && <p role="alert" className="max-h-24 overflow-auto whitespace-pre-wrap break-words border-b border-[var(--border)] px-3 py-2 text-xs text-[var(--pl-danger-fg)]">
        {notice}
      </p>}
      {previousCompile && <p className="break-words border-b border-[var(--border)] px-3 py-2 text-xs text-[var(--muted)]">
        <strong className="font-semibold text-[var(--text)]">Previous compile</strong>
        {!currentSource && <> · {compiledPath && compiledPath !== source ? <code title={compiledPath}>{compiledPath}</code> : "Earlier source revision"}</>}
      </p>}
      {differentPoint && <p className="border-b border-[var(--border)] px-3 py-2 text-xs text-[var(--muted)]">
        Point {selectedPoint + 1} is selected. Compile it to update this output.
      </p>}
      {showDiagnostics && !!diagnostics.length && (
        <div className="max-h-40 overflow-y-auto border-b border-[var(--border)] bg-[var(--bg)] px-3 py-2">
          <LearnButton topic="pulse_lab_compile_diagnostics" compact />
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="compiler-diagnostic-filter">Filter diagnostics</label>
            <input id="compiler-diagnostic-filter" type="search" value={diagnosticFilter}
              onChange={event => {
                const value = event.target.value;
                const query = value.trim().toLocaleLowerCase();
                const matches = diagnostics.flatMap((diagnostic, index) => {
                  const message = describeError(diagnostic);
                  return !query || message.toLocaleLowerCase().includes(query) ? [index] : [];
                });
                setDiagnosticFilter(value);
                setSelectedDiagnostic(current => current !== undefined && matches.includes(current) ? current : matches[0]);
              }}
              onKeyDown={event => {
                if (!event.altKey || (event.key !== "ArrowDown" && event.key !== "ArrowUp")) return;
                event.preventDefault();
                const current = matchingDiagnostics.findIndex(item => item.index === selectedDiagnosticIndex);
                const next = Math.max(0, Math.min(matchingDiagnostics.length - 1,
                  current + (event.key === "ArrowDown" ? 1 : -1)));
                if (matchingDiagnostics.length) setSelectedDiagnostic(matchingDiagnostics[next].index);
              }}
              placeholder="Filter diagnostics" aria-label="Filter diagnostics"
              className="min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-xs text-[var(--text)]" />
            <span role="status" aria-live="polite" className="text-[10px] text-[var(--muted)]">
              {matchingDiagnostics.length} {matchingDiagnostics.length === 1 ? "match" : "matches"}
            </span>
            <button type="button" className={action} onClick={() => {
              setDiagnosticFilter("");
              setSelectedDiagnostic(diagnostics.length ? 0 : undefined);
            }}>Clear</button>
            <button type="button" className={action} disabled={!matchingDiagnostics.length || matchingDiagnostics[0].index === selectedDiagnosticIndex}
              onClick={() => {
                const current = matchingDiagnostics.findIndex(item => item.index === selectedDiagnosticIndex);
                if (current > 0) setSelectedDiagnostic(matchingDiagnostics[current - 1].index);
              }}>Previous</button>
            <button type="button" className={action} disabled={!matchingDiagnostics.length || matchingDiagnostics[matchingDiagnostics.length - 1].index === selectedDiagnosticIndex}
              onClick={() => {
                const current = matchingDiagnostics.findIndex(item => item.index === selectedDiagnosticIndex);
                if (current >= 0 && current < matchingDiagnostics.length - 1) setSelectedDiagnostic(matchingDiagnostics[current + 1].index);
              }}>Next</button>
          </div>
          {!matchingDiagnostics.length
            ? <p role="status" className="text-xs text-[var(--muted)]">No matching diagnostics</p>
            : matchingDiagnostics.map(({ index, message: diagnosticMessage }) => <button key={index} type="button"
              aria-current={index === selectedDiagnosticIndex ? "true" : undefined}
              className={`block w-full whitespace-pre-wrap break-words text-left font-mono text-[11px] leading-relaxed ${index === selectedDiagnosticIndex ? "rounded bg-warning-soft text-warning" : "text-warning"}`}
              onClick={() => setSelectedDiagnostic(index)}>{diagnosticMessage}</button>)}
        </div>
      )}
      {run && !blocksOutput && <ScheduleGantt events={events} linked={linked} onLink={hoverEvent} onPick={inspectEvent} compact={compact} />}
      <div className="compiler-editor-body min-h-0 flex-1">
        <Editor
          height="100%"
          value={message || display}
          language={message ? "plaintext" : selected?.language ?? "plaintext"}
          beforeMount={configurePulseEditor}
          onMount={handleEditorMount}
          theme={monacoThemeFor(theme)}
          options={{
            ariaLabel: "Recorded compiler output",
            readOnly: true,
            fontSize,
            lineHeight: 1.5,
            fontFamily: "'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace",
            minimap: { enabled: false },
            scrollBeyondLastLine: false,
            lineNumbers: message ? "on" : (line) => String(visible[line - 1]?.number ?? line),
            renderLineHighlight: "none",
            automaticLayout: true,
            padding: { top: 8, bottom: 8 },
            ...compilerWordWrap,
            lineNumbersMinChars: compact ? 2 : 5,
            lineDecorationsWidth: compact ? 8 : 10,
            folding: !compact,
            domReadOnly: true,
          }}
        />
      </div>
      {run && <div className="compiler-output-actions flex flex-wrap items-center gap-2 border-t border-[var(--border)] px-3 py-2 text-[10px] text-[var(--muted)]">
        <span className="break-all">{run.id.slice(0, 8)}{sourceStatus && ` · ${sourceStatus}`}{recipeRevision && run.recipe_revision !== recipeRevision ? " · Earlier experiment revision" : ""}</span>
        {(actualLines.length > 0 || copiedDiagnostic !== undefined) && <CopyButton className={action} text={() => copiedDiagnostic ?? copyText()}
          title={copiedDiagnostic === undefined && selected?.language === "mlir" ? "Copy MLIR with source locations" : undefined} />}
        {downloadHref && <a className={action} href={downloadHref} download={browserRuntime ? undefined : true}>Download</a>}
        {selected?.name === "scheduled_mlir" && artifact?.encoding === "utf-8" && run.status === "succeeded" && (
          <button type="button" className={action} onClick={() => onSaveMlir(loadedText, run, recordedPoint)}>
            Save MLIR source
          </button>
        )}
        {!browserRuntime && python && run.action === "compile" && run.execution?.mode === "simulator" && run.status === "succeeded" && run.input_revision &&
          recordedPoint !== undefined && run.artifacts?.scheduled_mlir && !run.schedule?.motion_events?.length && !run.schedule?.truncated && (
          <BrowserPythonPoint key={`${run.id}:${recordedPoint}`} runId={run.id} inputRevision={run.input_revision} index={recordedPoint}
            sweepAvailable={Boolean(run.artifacts.python_symbolic_sweep)} />
        )}
        {!compact && sourceLineAction}
        {run.schedule && <button type="button" className={action} onClick={() => onController(run, recordedPoint)}>
          {differentPoint ? `Inspect recorded point ${recordedPoint + 1}` : "Inspect recorded run"}
        </button>}
      </div>}
    </div>
  );
};

export default memo(OutputPanel);
