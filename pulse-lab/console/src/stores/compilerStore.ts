import { create } from "zustand";

export type SourceLanguage = "cpp" | "python" | "mlir";
export type CompileTarget = "quake" | "pulse" | "qir";

export type CompileStatus = "idle" | "compiling" | "success" | "error";

export interface LineMapping {
  sourceLine: number;
  outputLines: number[];
  colorIndex: number;
}

export interface OutputFilters {
  comments: boolean;
  directives: boolean;
  blankLines: boolean;
  labels: boolean;
}

/** What the compiler Output pane shows: the artifact (for example scheduled_mlir) and the selected schedule event. */
export interface CompilerOutputView {
  artifact?: string;
  event?: number;
}

interface CompilerState {
  source: string;
  language: SourceLanguage;
  target: CompileTarget;
  compilerFlags: string;
  autoCompile: boolean;
  codeLinks: boolean;
  selectedExample: string;

  output: string;
  filteredOutput: string;
  compileTimeMs: number | null;
  lineMappings: LineMapping[];
  status: CompileStatus;
  error: string | null;
  diagnostics: string[];
  stageTimes: Record<string, number>;
  cacheHit: boolean;
  toolchainStatus: Record<string, boolean>;

  filters: OutputFilters;
  /** The compiler output shown and the schedule event selected, for links to this view. */
  outputView: CompilerOutputView;
  setOutputView: (view: CompilerOutputView) => void;

  setSource: (source: string) => void;
  setLanguage: (lang: SourceLanguage) => void;
  setTarget: (target: CompileTarget) => void;
  setCompilerFlags: (flags: string) => void;
  setAutoCompile: (on: boolean) => void;
  setCodeLinks: (on: boolean) => void;
  setSelectedExample: (id: string) => void;
  setFilter: (key: keyof OutputFilters, value: boolean) => void;

  setCompiling: () => void;
  setSuccess: (data: {
    output: string;
    compileTimeMs: number;
    lineMappings: LineMapping[];
    diagnostics: string[];
    stageTimes: Record<string, number>;
    cacheHit: boolean;
    toolchainStatus: Record<string, boolean>;
  }) => void;
  setError: (error: string, diagnostics?: string[]) => void;
}

function applyFilters(raw: string, filters: OutputFilters): string {
  if (!raw) return "";
  const lines = raw.split("\n");
  const filtered = lines.filter((line) => {
    const trimmed = line.trim();
    if (filters.blankLines && trimmed === "") return false;
    if (
      filters.comments &&
      (trimmed.startsWith("//") ||
        trimmed.startsWith("#") ||
        trimmed.startsWith(";"))
    )
      return false;
    if (filters.directives && trimmed.startsWith(".")) return false;
    if (filters.labels && /^[a-zA-Z_]\w*:$/.test(trimmed)) return false;
    return true;
  });
  return filtered.join("\n");
}

const autoCompilePreference = "pulse-console-auto-compile";
const codeLinksPreference = "pulse-console-code-links";

function enabledPreference(name: string) {
  try { return localStorage.getItem(name) !== "false"; }
  catch { return true; }
}

function rememberPreference(name: string, enabled: boolean) {
  try { localStorage.setItem(name, String(enabled)); }
  catch { /* The setting still applies to the current page. */ }
}

export const useCompilerStore = create<CompilerState>((set, get) => ({
  source: "",
  language: "cpp",
  target: "quake",
  compilerFlags: "",
  autoCompile: enabledPreference(autoCompilePreference),
  codeLinks: enabledPreference(codeLinksPreference),
  selectedExample: "bell_state",

  output: "",
  filteredOutput: "",
  compileTimeMs: null,
  lineMappings: [],
  status: "idle",
  error: null,
  diagnostics: [],
  stageTimes: {},
  cacheHit: false,
  toolchainStatus: {},

  filters: {
    comments: false,
    directives: false,
    blankLines: false,
    labels: false,
  },

  outputView: {},
  setOutputView: (outputView) => set({ outputView }),

  setSource: (source) => set({ source }),
  setLanguage: (language) => set({ language }),
  setTarget: (target) => set({ target }),
  setCompilerFlags: (compilerFlags) => set({ compilerFlags }),
  setAutoCompile: (autoCompile) => {
    rememberPreference(autoCompilePreference, autoCompile);
    set({ autoCompile });
  },
  setCodeLinks: (codeLinks) => {
    rememberPreference(codeLinksPreference, codeLinks);
    set({ codeLinks });
  },
  setSelectedExample: (selectedExample) => set({ selectedExample }),

  setFilter: (key, value) => {
    const filters = { ...get().filters, [key]: value };
    const filteredOutput = applyFilters(get().output, filters);
    set({ filters, filteredOutput });
  },

  setCompiling: () =>
    set({ status: "compiling", error: null, diagnostics: [] }),

  setSuccess: (data) => {
    const filteredOutput = applyFilters(data.output, get().filters);
    set({
      output: data.output,
      filteredOutput,
      compileTimeMs: data.compileTimeMs,
      lineMappings: data.lineMappings,
      status: "success",
      error: null,
      diagnostics: data.diagnostics,
      stageTimes: data.stageTimes,
      cacheHit: data.cacheHit,
      toolchainStatus: data.toolchainStatus,
    });
  },

  setError: (error, diagnostics) =>
    set({
      status: "error",
      error,
      diagnostics: diagnostics ?? get().diagnostics,
    }),
}));
