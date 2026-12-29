import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react(), {
    name: "monaco-highlight-cancellation",
    enforce: "pre",
    transform(source, id) {
      if (!id.endsWith("/monaco-editor/esm/vs/editor/contrib/wordHighlighter/browser/wordHighlighter.js")) return;
      // Monaco disposes the pending cursor/focus query when a source tab changes.
      // Its error handler treats cancellation as expected and reports other failures.
      const code = source.replaceAll(
        /(this\.runDelayer\.trigger\(\(\) => \{ [^\n]+ \}\));/g,
        "$1.catch(onUnexpectedError);",
      );
      return code === source ? null : { code, map: null };
    },
  }],
  base: "/console/",
  server: {
    port: 5173,
  },
  build: {
    target: "es2020",
    rollupOptions: {
      output: {
        // Path-based groups keep shared helpers out of the math chunk, so KaTeX loads only with the Learn panel.
        manualChunks(id) {
          // Monaco uses dynamic imports, so without this the preload helper lands in vendor-monaco and drags it onto every page.
          if (id.includes("vite/preload-helper")) return "vendor-react";
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(react|react-dom|react-router|react-router-dom|scheduler|@remix-run\/router)\//.test(id)) return "vendor-react";
          if (/node_modules\/(recharts|recharts-scale|victory-vendor|d3-[a-z-]+)\//.test(id)) return "vendor-charts";
          if (/node_modules\/(reactflow|@reactflow)\//.test(id)) return "vendor-flow";
          if (/node_modules\/(katex)\//.test(id)) return "vendor-math";
          if (/node_modules\/(monaco-editor|@monaco-editor)\//.test(id)) return "vendor-monaco";
          return undefined;
        },
      },
    },
  },
});
