import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Editor, { DiffEditor, type Monaco, type OnMount } from "@monaco-editor/react";
import { useExperimentStore } from "../../stores/experimentStore";
import { toSource, useCircuitStore } from "../../stores/circuitStore";
import type { SourceLanguage } from "../../stores/compilerStore";
import type { editor } from "monaco-editor";
import { monacoLanguage, configurePulseEditor } from "./mlirLanguage";
import { compilerWordWrap } from "./editorOptions";
import { browserRuntime } from "../../pulse/runtimeMode";
import { monacoThemeFor } from "../../pulse/monacoTheme";
import { readExperimentFile } from "../../pulse/experimentInputs";

export type SourceJump = { line: number; sequence: number };
export type LineFocus = { line: number; follow: boolean; column?: number; outputLine?: number };

type SourceProps = {
  path: string;
  value: string;
  snapshot: string;
  loading: boolean;
  notice: string;
  dirty: boolean;
  fontSize: number;
  compact?: boolean;
  mappedLines: number[];
  highlight?: LineFocus;
  onLineFocus?: (focus?: LineFocus) => void;
  jump?: SourceJump;
  builderActive: boolean;
  projectJson?: boolean;
  capturedInput?: boolean;
  toggleBuilder?: () => void;
  onPath: (path: string) => void;
  showWorkingFile?: boolean;
  onUseCapturedDraft?: () => void;
  onNewSource: () => void;
  onEdit: (value: string) => void;
  onSave: () => void;
  onReload: () => void;
};

const control = "rounded px-2 py-0.5 text-[10px] font-medium text-[var(--muted)] hover:text-[var(--text)] hover:bg-[var(--border)] disabled:opacity-50";
const pulseLanguageNames: Record<string, string> = { python: "Python", mlir: "Pulse MLIR" };
const picker = "min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs font-medium text-[var(--text)]";

const SourceEditor = ({
  path, value, snapshot, loading, notice, dirty, fontSize, compact, mappedLines, highlight, onLineFocus, jump,
  builderActive, projectJson, capturedInput, toggleBuilder, onPath, showWorkingFile = true, onUseCapturedDraft, onNewSource, onEdit, onSave, onReload,
}: SourceProps) => {
  const theme = useExperimentStore((state) => state.theme);
  const editorRef = useRef<editor.IStandaloneCodeEditor | null>(null);
  const monacoRef = useRef<Monaco | null>(null);
  const synchronizing = useRef(false);
  const decorations = useRef<editor.IEditorDecorationsCollection | null>(null);
  const activeDecoration = useRef<editor.IEditorDecorationsCollection | null>(null);
  const focusListener = useRef(onLineFocus);
  focusListener.current = onLineFocus;
  const [editorReady, setEditorReady] = useState(false);
  const [comparison, setComparison] = useState<
    | { key: string; status: "loading" }
    | { key: string; status: "ready"; saved: string }
    | { key: string; status: "error"; message: string }
  >();
  const requestId = useRef(0);
  const comparisonKey = JSON.stringify([snapshot, path, capturedInput, showWorkingFile, projectJson, loading]);
  const currentComparisonKey = useRef(comparisonKey);
  currentComparisonKey.current = comparisonKey;
  const isReadOnly = Boolean(snapshot) || loading;
  const language = monacoLanguage(path);
  const modelPath = snapshot ? `snapshot/${snapshot}/${capturedInput ? "inputs/" : "files/"}${path}` : `project/${path}`;
  const sdkSource = browserRuntime && !snapshot && language === "python";
  const browserPython = language === "python" && import.meta.env.VITE_PULSE_PYTHON_RUNTIME === "1";
  const canCompare = Boolean(
    snapshot &&
    path &&
    !loading &&
    !projectJson &&
    showWorkingFile &&
    !/\.(?:packed|mlirbc)$/i.test(path)
  );

  useEffect(() => {
    requestId.current += 1;
    setComparison(undefined);
    return () => { requestId.current += 1; };
  }, [comparisonKey]);

  const closeComparison = () => {
    requestId.current += 1;
    setComparison(undefined);
  };

  const compareWithSavedFile = async () => {
    if (!canCompare) return;
    const id = ++requestId.current;
    const key = comparisonKey;
    setComparison({ key, status: "loading" });
    try {
      // No run ID: this reads the current workspace file rather than the recorded snapshot.
      const saved = await readExperimentFile(path);
      if (id !== requestId.current || key !== currentComparisonKey.current) return;
      setComparison({ key, status: "ready", saved: saved.text });
    } catch (error) {
      if (id !== requestId.current || key !== currentComparisonKey.current) return;
      const message = error instanceof Error ? error.message : "The saved workspace file could not be read.";
      setComparison({ key, status: "error", message: message || "The saved workspace file could not be read." });
    }
  };

  const handleEditorMount: OnMount = useCallback((ed, monaco) => {
    editorRef.current = ed;
    monacoRef.current = monaco;
    decorations.current = ed.createDecorationsCollection();
    activeDecoration.current = ed.createDecorationsCollection();
    ed.onMouseMove(({ target }) => focusListener.current?.(target.position
      ? { line: target.position.lineNumber, column: target.position.column, follow: false } : undefined));
    ed.onMouseLeave(() => focusListener.current?.());
    ed.onMouseDown(({ target }) => {
      if (target.position) focusListener.current?.({ line: target.position.lineNumber, column: target.position.column, follow: true });
    });
    ed.onDidChangeCursorPosition(event => {
      if (event.source === "keyboard") focusListener.current?.({ line: event.position.lineNumber, column: event.position.column, follow: true });
    });
    setEditorReady(true);
  }, []);

  useEffect(() => {
    const model = editorRef.current?.getModel();
    const uri = monacoRef.current?.Uri.parse(modelPath);
    if (!model || !uri || model.uri.toString() !== uri.toString() || model.getValue() === value) return;

    // Switching from a snapshot can select a cached working model while the value prop stays the same.
    synchronizing.current = true;
    try {
      model.pushStackElement();
      model.pushEditOperations(null, [{ range: model.getFullModelRange(), text: value }], () => null);
      model.pushStackElement();
    } finally {
      synchronizing.current = false;
    }
  }, [modelPath, value, editorReady]);

  useEffect(() => {
    const count = editorRef.current?.getModel()?.getLineCount() ?? 0;
    decorations.current?.set(mappedLines.filter((line) => line <= count).map((line) => ({
      range: { startLineNumber: line, startColumn: 1, endLineNumber: line, endColumn: 1 },
      options: {
        isWholeLine: true,
        className: "pulse-source-mapped-line",
        overviewRuler: { color: "rgba(118, 185, 0, .55)", position: 1 },
      },
    })));
  }, [mappedLines, editorReady, modelPath, value]);

  const mappedSet = useMemo(() => new Set(mappedLines), [mappedLines]);

  useEffect(() => {
    const ed = editorRef.current;
    const line = highlight?.line;
    if (!ed || line === undefined || !mappedSet.has(line) || line > (ed.getModel()?.getLineCount() ?? 0)) {
      activeDecoration.current?.clear();
      return;
    }
    activeDecoration.current?.set([{
      range: { startLineNumber: line, startColumn: 1, endLineNumber: line, endColumn: 1 },
      options: { isWholeLine: true, className: "pulse-code-link", linesDecorationsClassName: "pulse-code-link-gutter" },
    }]);
    if (highlight?.follow) ed.revealLineInCenterIfOutsideViewport(line);
  }, [highlight, mappedSet, editorReady, modelPath, value]);

  useEffect(() => {
    const ed = editorRef.current;
    if (!ed || !jump || !jump.line || loading) return;
    const count = ed.getModel()?.getLineCount() ?? 0;
    if (jump.line > count || jump.line < 1) return;
    ed.setSelection({ startLineNumber: jump.line, startColumn: 1, endLineNumber: jump.line, endColumn: ed.getModel()?.getLineMaxColumn(jump.line) ?? 1 });
    ed.revealLineInCenter(jump.line);
    if (!compact) ed.focus();
  }, [jump, loading, editorReady, compact]);

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col">
      <div className="compiler-source-toolbar flex flex-wrap items-center gap-2 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2">
        {(!compact || snapshot || dirty) && <span className="text-[10px] text-[var(--muted)]">
          {snapshot ? `Recorded ${snapshot.slice(0, 8)}` : dirty ? "Draft" :
            path ? pulseLanguageNames[language] ?? "" : ""}
        </span>}
        {sdkSource && (!compact || !browserPython) && <span className="text-[10px] text-[var(--muted)]">
          {browserPython ? "Browser Python" : "Runs in the local Pulse Lab"}
        </span>}
        <div className="ml-auto flex min-w-0 flex-wrap items-center justify-end gap-1.5">
          {!compact && <button type="button" className={control} onClick={onNewSource} disabled={loading}>New source</button>}
          {snapshot
            ? <>
                {canCompare && <button type="button" className={control} onClick={compareWithSavedFile}>Compare with saved file</button>}
                {showWorkingFile && <button className={control} onClick={() => onPath(path)}>Working file</button>}
                {onUseCapturedDraft && <button className={control} onClick={onUseCapturedDraft}>Use captured text as draft</button>}
              </>
            : <>
                <button className={control} disabled={!path || loading} onClick={onReload}>Reload</button>
                <button className={control} disabled={!dirty || loading} onClick={onSave}>Save</button>
              </>}
          {toggleBuilder && <button className={control} onClick={toggleBuilder} aria-expanded={builderActive} aria-controls="compiler-builder">
            {builderActive ? "Hide Builder" : "Show Builder"}
          </button>}
        </div>
      </div>
      {notice && <p role="status" className="border-b border-[var(--border)] px-3 py-1 text-xs text-[var(--muted)]">{notice}</p>}
      <div className="compiler-editor-body min-h-0 flex-1">
        {comparison?.key === comparisonKey ? (
          <div className="flex h-full min-h-0 flex-col">
            <div className="flex shrink-0 items-center gap-3 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2 text-xs">
              <span className="text-[var(--text)]">Recorded source</span>
              <span aria-hidden="true" className="text-[var(--muted)]">→</span>
              <span className="text-[var(--text)]">Saved workspace file</span>
              <button type="button" className={`ml-auto ${control}`} onClick={closeComparison}>Close comparison</button>
            </div>
            {comparison.status === "loading" ? (
              <p role="status" className="p-3 text-xs text-[var(--muted)]">Loading saved workspace file…</p>
            ) : comparison.status === "error" ? (
              <p role="alert" className="p-3 text-xs text-rose-400">Could not compare with the saved workspace file: {comparison.message}</p>
            ) : comparison.saved === value ? (
              <p role="status" className="p-3 text-xs text-[var(--muted)]">No differences. The recorded source and saved workspace file are identical.</p>
            ) : (
              <DiffEditor
                height="100%"
                original={value}
                modified={comparison.saved}
                language={language}
                theme={monacoThemeFor(theme)}
                beforeMount={configurePulseEditor}
                options={{
                  ariaLabel: "Recorded source compared with saved workspace file",
                  readOnly: true,
                  originalEditable: false,
                  renderSideBySide: true,
                  minimap: { enabled: false },
                  scrollBeyondLastLine: false,
                  automaticLayout: true,
                  fontSize,
                  lineNumbers: "on",
                  padding: { top: 8, bottom: 8 },
                  ...compilerWordWrap,
                }}
              />
            )}
          </div>
        ) : path && !projectJson && !/\.(?:packed|mlirbc)$/i.test(path)
          ? <Editor
              height="100%"
              path={modelPath}
              keepCurrentModel
              language={language}
              value={value}
              onChange={(next) => { if (!isReadOnly && !synchronizing.current) onEdit(next ?? ""); }}
              beforeMount={configurePulseEditor}
              onMount={handleEditorMount}
              theme={monacoThemeFor(theme)}
              options={{
                ariaLabel: "Pulse source editor",
                readOnly: isReadOnly,
                fontSize,
                lineHeight: 1.5,
                fontFamily: "'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace",
                minimap: { enabled: false },
                scrollBeyondLastLine: false,
                lineNumbers: "on",
                renderLineHighlight: isReadOnly ? "none" : "line",
                automaticLayout: true,
                padding: { top: 8, bottom: 8 },
                ...compilerWordWrap,
                lineNumbersMinChars: compact ? 2 : 5,
                lineDecorationsWidth: compact ? 8 : 10,
                folding: !compact,
                tabSize: 2,
                domReadOnly: isReadOnly,
              }}
            />
          : <p className="p-3 text-xs text-[var(--muted)]">
              {loading ? "Loading project files…" : projectJson ? "This file is available in the output pane." : path ? "Packed Pulse input can be compiled as a recorded artifact." : "Create a source file or choose an existing project script."}
            </p>}
      </div>
    </div>
  );
};

let scratchLanguage: SourceLanguage = "cpp";
let scratchDraft = "";

export function GateSourceEditor({ toggle, expanded, fontSize, compact }: { toggle: () => void; expanded: boolean; fontSize: number; compact?: boolean }) {
  const [language, setLanguage] = useState<SourceLanguage>(scratchLanguage);
  const theme = useExperimentStore((state) => state.theme);
  const qubits = useCircuitStore((state) => state.numQubits);
  const gates = useCircuitStore((state) => state.gates);
  const synced = useCircuitStore((state) => state.synced);
  const setSynced = useCircuitStore((state) => state.setSynced);
  const [draft, setDraft] = useState(scratchDraft);
  const editDraft = (text: string) => { scratchDraft = text; setDraft(text); };
  const generated = toSource(qubits, gates, language);
  const detach = () => {
    editDraft(generated);
    setSynced(false);
  };
  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border)] bg-[var(--panel)] px-3 py-2">
        <select className={picker} value={language} onChange={(event) => { scratchLanguage = event.target.value as SourceLanguage; setLanguage(scratchLanguage); }} aria-label="Gate source language">
          <option value="cpp">C++ (CUDA-Q)</option>
          <option value="python">Python (CUDA-Q)</option>
          <option value="mlir">Quake MLIR</option>
        </select>
        <span className="text-[10px] text-[var(--muted)]">Gate scratchpad</span>
        <button className={control} onClick={synced ? detach : () => setSynced(true)}>{synced ? "Detach" : "Re-sync"}</button>
        <button className={`ml-auto ${control}`} onClick={toggle} aria-expanded={expanded} aria-controls="compiler-builder">
          {expanded ? "Hide Builder" : "Show Builder"}
        </button>
      </div>
      <div className="compiler-editor-body min-h-0 flex-1">
        <Editor height="100%" path="gate-scratchpad" language={language} beforeMount={configurePulseEditor}
          value={synced ? generated : draft} onChange={(value) => { if (!synced) editDraft(value ?? ""); }}
          theme={monacoThemeFor(theme)}
          options={{
            automaticLayout: true, ariaLabel: "Gate source scratchpad", readOnly: synced, fontSize,
            lineHeight: 1.5, minimap: { enabled: false }, scrollBeyondLastLine: false,
            ...compilerWordWrap, lineNumbersMinChars: compact ? 2 : 5, lineDecorationsWidth: compact ? 8 : 10,
          }} />
      </div>
    </div>
  );
}

export default memo(SourceEditor);
