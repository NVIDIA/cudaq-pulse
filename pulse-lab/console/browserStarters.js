// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readdirSync, readFileSync } from "node:fs";
import { join, relative, sep } from "node:path";

const families = ["transmons", "neutral-atoms", "cat-qubits"];

// Mirror the starter tree in tools/package-browser-lab.py. Only look up
// requests in this index, never resolve a URL against the source tree.
function starterFiles(root) {
  const files = new Map();
  function add(directory, prefix, pattern = /\.(json|mlir|py)$/) {
    for (const entry of readdirSync(directory, { recursive: true, withFileTypes: true })) {
      if (!entry.isFile()) continue;
      const source = join(entry.parentPath, entry.name);
      const path = relative(directory, source).split(sep).join("/");
      if (pattern.test(path)) files.set(prefix + path, source);
    }
  }
  add(join(root, "../browser-starter"), "");
  add(join(root, "src/pulse/browser/examples"), "python-examples/");
  for (const family of families) {
    const native = join(root, "../examples/starters", family);
    add(join(native, "routines"), `sdk-sources/${family}/`, /^[^/]+\.py$/);
    add(join(native, "examples"), `sdk-sources/${family}/examples/`);
    add(join(native, "devices"), `sdk-devices/${family}/`, /^[^/]+\.json$/);
    if (family === "neutral-atoms") {
      for (const path of ["experiments/rydberg-array-transport.lab.json", "routines/rydberg-array-transport.pulse.json"]) {
        files.set(`${family}/${path}`, join(native, path));
      }
    }
  }
  return files;
}

function packFamily(path) {
  const [section, family] = path.split("/");
  if (section === "sdk-sources" || section === "sdk-devices") return family;
  if (["devices", "experiments", "routines", "python-examples"].includes(section)) return "transmons";
  return section;
}

/** @param {import("vite").ViteDevServer} server */
export function serveBrowserStarters(server) {
  const files = starterFiles(server.config.root);
  server.middlewares.use(server.config.base + "starter", (req, res, next) => {
    if (req.method !== "GET" && req.method !== "HEAD") return next();
    const path = req.url.split("?")[0].slice(1);
    const family = families.find(name => path === `packs/${name}.json`);
    if (!family && !files.has(path)) {
      res.statusCode = 404;
      return res.end();
    }
    const type = path.endsWith(".json") ? "application/json" : "text/plain";
    res.setHeader("Content-Type", type + "; charset=utf-8");
    if (!family) return res.end(readFileSync(files.get(path)));
    const pack = {};
    for (const [asset, source] of files) {
      if (packFamily(asset) === family) pack[asset] = readFileSync(source, "utf8");
    }
    res.end(JSON.stringify(pack));
  });
}
