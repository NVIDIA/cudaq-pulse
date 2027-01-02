import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { serveBrowserStarters } from "./browserStarters.js";
import { setLabBuildEnv } from "./labBuildEnv.js";

const serviceUrl = process.env.PULSE_LAB_URL ?? "http://127.0.0.1:8765";
const LOOPBACK_ORIGIN = /^http:\/\/(?:localhost|127\.0\.0\.1):\d+$/;

setLabBuildEnv();

export default defineConfig({
  plugins: [react(), {
    name: "browser-starters",
    apply: "serve",
    configureServer(server) {
      if (server.config.env.VITE_PULSE_RUNTIME === "browser") serveBrowserStarters(server);
    },
  }, {
    name: "katex-woff2-only",
    enforce: "pre",
    transform(source, id) {
      if (!id.endsWith("/katex/dist/katex.min.css")) return;
      // ES2020 targets have universal WOFF2 support; strip legacy .woff/.ttf fallbacks (~700 KB dead assets).
      const code = source.replace(/src:([^;{}]*url\([^)]+\.woff2\)\s*format\("woff2"\))[^;{}]*/g, "src:$1");
      return code === source ? null : { code, map: null };
    },
  }, {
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
  }, {
    name: "no-gallery-in-build",
    apply: "build",
    generateBundle(_options, bundle) {
      // gallery.html is a development page; fail the build if the app starts to import it.
      for (const item of Object.values(bundle)) {
        if (item.type === "chunk" && item.moduleIds.some(id => id.includes("/src/gallery/"))) {
          this.error(`${item.fileName} contains the component gallery, which is development only.`);
        }
      }
    },
  }, {
    name: "browser-compiler-preload",
    apply: "build",
    transformIndexHtml: {
      order: "post",
      handler(_html, { bundle }) {
        if (process.env.VITE_PULSE_RUNTIME !== "browser" || !bundle) return;
        const chunks = Object.values(bundle);
        const workspaceJs = chunks
          .filter(item => item.type === "chunk" && item.name === "workspace")
          .map(item => `./${item.fileName}`);
        const compilerJs = chunks
          .filter(item => item.type === "chunk" && (item.name === "vendor-monaco" || item.name === "CompilerTab"))
          .map(item => `./${item.fileName}`);
        const preloadCss = chunks
          .filter(item => item.type === "asset" && /(?:vendor-monaco|CompilerTab).*\.css$/.test(item.fileName))
          .map(item => `./${item.fileName}`);
        if (!workspaceJs.length) return;
        // Start fetching the starter workspace in parallel with the shell on Compiler and Run.
        // Limited to the browser artifact so local Lab keeps its strict script policy.
        return [{ tag: "script", injectTo: "head-prepend", children: `
(() => {
  const route = location.hash.slice(1).split(/[?#]/)[0];
  const workspace = new URLSearchParams(location.search).get("workspace") ?? "transmon-rabi";
  const compiler = !route || route === "/" || route === "/compiler";
  if ((!compiler && route !== "/run") || !workspace) return;
  const family = new Map([
    ["transmon-rabi", "transmons"],
    ["neutral-atoms", "neutral-atoms"],
    ["cat-qubits", "cat-qubits"],
  ]).get(workspace);
  if (family) {
    const link = document.createElement("link");
    link.rel = "preload";
    link.as = "fetch";
    link.href = "./starter/packs/" + family + ".json";
    link.crossOrigin = "";
    document.head.append(link);
  }
  const preloadJs = compiler ? ${JSON.stringify([...workspaceJs, ...compilerJs])} : ${JSON.stringify(workspaceJs)};
  for (const href of preloadJs) {
    const link = document.createElement("link");
    link.rel = "modulepreload";
    link.href = href;
    link.crossOrigin = "";
    link.fetchPriority = "low";
    document.head.append(link);
  }
  if (!compiler) return;
  for (const href of ${JSON.stringify(preloadCss)}) {
    const link = document.createElement("link");
    link.rel = "preload";
    link.as = "style";
    link.href = href;
    link.crossOrigin = "";
    link.fetchPriority = "low";
    document.head.append(link);
  }
})();
` }];
      },
    },
  }],
  base: "/console/",
  server: {
    port: 5173,
    // In dev, forward service paths to the local Pulse Lab service so
    // `npm run dev` hot-reloads against it. Set PULSE_LAB_URL when the
    // service runs on another port. The browser edition never calls these.
    // The service only accepts its own loopback origin, so requests from this
    // dev server's loopback page are forwarded with the service's origin.
    proxy: Object.fromEntries(
      ["/api", "/artifact", "/lab", "/pulse-builder.html", "/health"].map((path) => [path, {
        target: serviceUrl,
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on("proxyReq", (request, incoming) => {
            const origin = incoming.headers.origin;
            if (origin && origin === `http://${incoming.headers.host}` && LOOPBACK_ORIGIN.test(origin)) {
              request.setHeader("Origin", new URL(serviceUrl).origin);
            }
          });
        },
      }]),
    ),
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
          if (/node_modules\/(react|react-dom|react-router|react-router-dom|scheduler|@remix-run\/router|clsx|zustand|use-sync-external-store)\//.test(id)) return "vendor-react";
          if (/node_modules\/(recharts|recharts-scale|victory-vendor)\//.test(id)) return "vendor-charts";
          if (/node_modules\/(d3-[a-z-]+|internmap)\//.test(id)) return "vendor-d3";
          if (/node_modules\/(reactflow|@reactflow)\//.test(id)) return "vendor-flow";
          if (/node_modules\/(katex)\//.test(id)) return "vendor-math";
          if (/node_modules\/(monaco-editor|@monaco-editor)\//.test(id)) return "vendor-monaco";
          return undefined;
        },
      },
    },
  },
});
