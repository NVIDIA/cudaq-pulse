import { describe, it, expect, beforeEach } from "vitest";
import { useCompilerStore } from "../../stores/compilerStore";

const store = () => useCompilerStore.getState();

describe("compilerStore", () => {
  beforeEach(() => {
    useCompilerStore.setState({
      source: "",
      language: "cpp",
      target: "quake",
      compilerFlags: "",
      autoCompile: true,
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
      filters: { comments: false, directives: false, blankLines: false, labels: false },
    });
  });

  describe("status transitions", () => {
    it("starts in idle status", () => {
      expect(store().status).toBe("idle");
    });

    it("transitions to compiling on setCompiling", () => {
      store().setCompiling();
      expect(store().status).toBe("compiling");
      expect(store().error).toBeNull();
    });

    it("transitions to success on setSuccess", () => {
      store().setCompiling();
      store().setSuccess({
        output: "test output",
        compileTimeMs: 42,
        lineMappings: [],
        diagnostics: [],
        stageTimes: { source_to_quake: 10 },
        cacheHit: false,
        toolchainStatus: {},
      });
      expect(store().status).toBe("success");
      expect(store().output).toBe("test output");
      expect(store().compileTimeMs).toBe(42);
      expect(store().stageTimes).toEqual({ source_to_quake: 10 });
    });

    it("transitions to error on setError", () => {
      store().setCompiling();
      store().setError("compile failed", ["warning: something"]);
      expect(store().status).toBe("error");
      expect(store().error).toBe("compile failed");
      expect(store().diagnostics).toEqual(["warning: something"]);
    });
  });

  describe("no demo fallback", () => {
    it("does not have isDemoOutput property", () => {
      expect("isDemoOutput" in store()).toBe(false);
    });
  });

  describe("filters", () => {
    it("filters comments from output", () => {
      store().setSuccess({
        output: "// comment\nreal code\n# python comment\nmore code",
        compileTimeMs: 0,
        lineMappings: [],
        diagnostics: [],
        stageTimes: {},
        cacheHit: false,
        toolchainStatus: {},
      });
      store().setFilter("comments", true);
      expect(store().filteredOutput).toBe("real code\nmore code");
    });

    it("filters blank lines from output", () => {
      store().setSuccess({
        output: "line1\n\nline2\n\nline3",
        compileTimeMs: 0,
        lineMappings: [],
        diagnostics: [],
        stageTimes: {},
        cacheHit: false,
        toolchainStatus: {},
      });
      store().setFilter("blankLines", true);
      expect(store().filteredOutput).toBe("line1\nline2\nline3");
    });
  });

  describe("cache metadata", () => {
    it("tracks cache hit status", () => {
      store().setSuccess({
        output: "cached output",
        compileTimeMs: 0,
        lineMappings: [],
        diagnostics: [],
        stageTimes: {},
        cacheHit: true,
        toolchainStatus: { cudaq_quake: true },
      });
      expect(store().cacheHit).toBe(true);
      expect(store().toolchainStatus).toEqual({ cudaq_quake: true });
    });
  });
});
