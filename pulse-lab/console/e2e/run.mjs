// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// End-to-end checks for the Pulse Lab console in a real browser.
//
// The suite builds the console (npm run build:pulse), starts the local
// service (python3 -m pulselab serve) against a throwaway state directory
// on a free port, and drives headless Chrome over the DevTools protocol,
// reusing the approach of pulse-lab/tools/pages/smoke-browser-lab.mjs.
// Node builtins only, no added dependencies.
//
// Every page is checked at a desktop and a mobile viewport, in the dark
// and light themes, for:
//   - the expected heading (the page actually rendered),
//   - uncaught exceptions and console errors,
//   - horizontal overflow,
//   - accessibility: accessible names, landmarks, unique ids and, at the
//     desktop viewport, keyboard reachability of key controls (a11y.mjs),
//     minus the tracked allowlist in allowlist.mjs (an entry that stops
//     matching also fails).
//
// Usage: node e2e/run.mjs [--skip-build] [--screenshots <dir>]
// Environment: CHROME_BIN (browser binary), PYTHON (interpreter),
// E2E_SCREENSHOTS (directory for PNG screenshots of every combination).
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { checkAccessibility } from "./a11y.mjs";
import { A11Y_ALLOWLIST, partitionViolations } from "./allowlist.mjs";

const consoleDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const pulseLabDir = resolve(consoleDir, "..");

// keys: controls that must be reachable with Tab, matched against the
// focused element's aria-label or text.
const THEME_TOGGLE = /^Switch to the (dark|light) theme$/;
const WORKSPACE_KEYS = [
  /^Device$/,
  /^Calibration$/,
  /^Compiler$/,
  /^Run$/,
  /^Search workspace/,
  THEME_TOGGLE,
  /^Settings$/,
];
const PAGES = [
  {
    name: "launcher",
    path: "/",
    heading: "Choose a workspace",
    keys: [/^Search workspace/, THEME_TOGGLE, /^(Open|Resume) workspace: Transmons$/],
  },
  { name: "device", path: "/device", heading: "Device", keys: WORKSPACE_KEYS },
  { name: "calibration", path: "/calibration", heading: "Calibration", keys: WORKSPACE_KEYS },
  { name: "compiler", path: "/", heading: "Compiler Explorer", keys: WORKSPACE_KEYS },
  { name: "run", path: "/run", heading: "Run", keys: WORKSPACE_KEYS },
];
const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900, mobile: false },
  { name: "mobile", width: 390, height: 844, mobile: true },
];
// Values of the header theme select (src/components/common/ThemeSwitcher.tsx).
const THEMES = [
  { name: "dark", value: "nvidia" },
  { name: "light", value: "nvidia-light" },
];

function parseArgs(argv) {
  const options = { skipBuild: false, screenshots: process.env.E2E_SCREENSHOTS || "" };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--skip-build") options.skipBuild = true;
    else if (argv[i] === "--screenshots") options.screenshots = argv[++i] ?? "";
    else if (argv[i] === "--help" || argv[i] === "-h") {
      console.log("Usage: node e2e/run.mjs [--skip-build] [--screenshots <dir>]");
      process.exit(0);
    } else throw new Error("Unknown argument: " + argv[i]);
  }
  return options;
}

function findChrome() {
  const fromEnv = process.env.CHROME_BIN || process.env.PUPPETEER_EXECUTABLE_PATH;
  if (fromEnv) return fromEnv;
  const candidates = [
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
  ];
  for (const candidate of candidates) {
    if (candidate.includes("/") && existsSync(candidate)) return candidate;
    const probe = spawnSync(candidate, ["--version"], { stdio: "ignore" });
    if (!probe.error && probe.status === 0) return candidate;
  }
  throw new Error("No Chrome or Chromium binary found. Install Chrome or set CHROME_BIN.");
}

function freePort() {
  return new Promise((resolvePort, reject) => {
    const server = createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      server.close(() => resolvePort(port));
    });
  });
}

function runToCompletion(command, args, options) {
  return new Promise((resolveRun, reject) => {
    const child = spawn(command, args, { stdio: "inherit", ...options });
    child.once("error", reject);
    child.once("exit", (code) =>
      code === 0 ? resolveRun() : reject(new Error(command + " exited with code " + code))
    );
  });
}

async function waitForService(url, service, logTail) {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if (service.exitCode !== null) {
      throw new Error("The pulselab service exited early.\n" + logTail());
    }
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // Not up yet.
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error("Timed out waiting for the pulselab service at " + url + "\n" + logTail());
}

// Minimal DevTools-protocol client over the global WebSocket (Node >= 22),
// following smoke-browser-lab.mjs.
class Cdp {
  constructor(socket) {
    this.socket = socket;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && this.pending.has(message.id)) {
        const { resolve: ok, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(message.error.message));
        else ok(message.result);
      } else if (message.method) {
        for (const listener of this.listeners.get(message.method) ?? []) listener(message.params);
      }
    });
  }

  static async connect(url) {
    const socket = new WebSocket(url);
    await new Promise((resolveOpen, reject) => {
      socket.addEventListener("open", resolveOpen, { once: true });
      socket.addEventListener("error", reject, { once: true });
    });
    return new Cdp(socket);
  }

  send(method, params = {}, sessionId) {
    const id = this.nextId++;
    const message = { id, method, params };
    if (sessionId) message.sessionId = sessionId;
    return new Promise((resolveSend, reject) => {
      // A page that never settles (a modal dialog, a busy main thread)
      // would otherwise stall the whole suite.
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(method + " timed out after 30 s"));
      }, 30_000);
      const settle = (fn) => (value) => {
        clearTimeout(timer);
        fn(value);
      };
      this.pending.set(id, { resolve: settle(resolveSend), reject: settle(reject) });
      this.socket.send(JSON.stringify(message));
    });
  }

  on(method, listener) {
    const listeners = this.listeners.get(method) ?? [];
    listeners.push(listener);
    this.listeners.set(method, listeners);
  }

  close() {
    this.socket.close();
  }
}

async function launchChrome(chromeBin, userDataDir) {
  const chrome = spawn(
    chromeBin,
    [
      "--headless=new",
      "--disable-gpu",
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--hide-scrollbars",
      "--remote-debugging-port=0",
      "--user-data-dir=" + userDataDir,
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] }
  );
  let stderr = "";
  chrome.stderr.on("data", (chunk) => {
    stderr += chunk;
  });
  const portFile = join(userDataDir, "DevToolsActivePort");
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    if (chrome.exitCode !== null) throw new Error("Chrome exited early.\n" + stderr);
    if (existsSync(portFile)) {
      const [port, path] = readFileSync(portFile, "utf8").trim().split("\n");
      return { chrome, wsUrl: "ws://127.0.0.1:" + port + path };
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("Timed out waiting for Chrome DevTools.\n" + stderr);
}

async function evaluate(cdp, sessionId, expression) {
  const result = await cdp.send(
    "Runtime.evaluate",
    {
      expression,
      awaitPromise: true,
      returnByValue: true,
    },
    sessionId
  );
  if (result.exceptionDetails) {
    const detail = result.exceptionDetails.exception?.description ?? result.exceptionDetails.text;
    throw new Error("Page evaluation failed: " + detail);
  }
  return result.result.value;
}

// Runs a function in the page, passing one JSON-serialisable argument.
// Serialising the function avoids hand-quoted expression strings.
function evaluateFn(cdp, sessionId, fn, arg) {
  return evaluate(cdp, sessionId, "(" + fn.toString() + ")(" + JSON.stringify(arg) + ")");
}

async function waitForHeading(cdp, sessionId, heading, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  let seen = "";
  while (Date.now() < deadline) {
    seen = await evaluateFn(cdp, sessionId, () =>
      [...document.querySelectorAll("h1")].map((h) => h.textContent.trim()).join(" | ")
    ).catch(() => "");
    if (seen.split(" | ").includes(heading)) return;
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error('Timed out waiting for heading "' + heading + '" (saw "' + seen + '")');
}

async function setTheme(cdp, sessionId, theme) {
  const applied = await evaluateFn(
    cdp,
    sessionId,
    (value) => {
      const select = document.querySelector("select[aria-label='Select theme']");
      if (!select) return "missing";
      const setter = Object.getOwnPropertyDescriptor(
        window.HTMLSelectElement.prototype,
        "value"
      ).set;
      setter.call(select, value);
      select.dispatchEvent(new Event("input", { bubbles: true }));
      select.dispatchEvent(new Event("change", { bubbles: true }));
      return select.value;
    },
    theme.value
  );
  if (applied !== theme.value) {
    throw new Error(
      "Could not select the " + theme.name + ' theme (select shows "' + applied + '")'
    );
  }
  // Let the new theme paint before the page is checked.
  await evaluateFn(
    cdp,
    sessionId,
    () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
  );
}

async function checkCombination(cdp, sessionId, baseUrl, page, viewport, theme, screenshotsDir) {
  const label = page.name + " / " + viewport.name + " / " + theme.name;
  const problems = [];
  await cdp.send(
    "Emulation.setDeviceMetricsOverride",
    {
      width: viewport.width,
      height: viewport.height,
      deviceScaleFactor: 1,
      mobile: viewport.mobile,
    },
    sessionId
  );
  // The service serves the console only at '/', so reach each workspace
  // the way a user does: open the Transmons starter, then use the
  // section navigation.
  await cdp.send("Page.navigate", { url: baseUrl + "/" }, sessionId);
  await waitForHeading(cdp, sessionId, "Choose a workspace");
  await setTheme(cdp, sessionId, theme);
  if (page.name !== "launcher") {
    const opened = await evaluateFn(cdp, sessionId, () => {
      const button = [...document.querySelectorAll("button")].find((el) =>
        /Transmons/.test(el.getAttribute("aria-label") ?? "")
      );
      if (!button) return false;
      button.click();
      return true;
    });
    if (!opened) throw new Error("No Transmons starter on the launcher");
    await waitForHeading(cdp, sessionId, "Compiler Explorer");
    if (page.name !== "compiler") {
      const clicked = await evaluateFn(
        cdp,
        sessionId,
        (label) => {
          const candidates = [...document.querySelectorAll("nav a")].filter(
            (el) =>
              el.getAttribute("aria-label") === label ||
              el.textContent.trim() === label ||
              el.textContent.trim().startsWith(label + " ")
          );
          const target = candidates.find((el) => el.offsetParent !== null) ?? candidates[0];
          if (!target) return false;
          target.click();
          return true;
          return true;
        },
        page.heading
      );
      if (!clicked) throw new Error("No navigation control labelled " + page.heading);
      try {
        await waitForHeading(cdp, sessionId, page.heading, 3_000);
      } catch {
        // The rail link can be present but inert until the workspace has
        // loaded; fall back to the router history entry it would push.
        await evaluateFn(
          cdp,
          sessionId,
          (path) => {
            location.hash = path;
          },
          page.path
        );
        await waitForHeading(cdp, sessionId, page.heading);
      }
    }
  }
  await evaluateFn(cdp, sessionId, () =>
    Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 2000))])
  );

  const overflow = await evaluateFn(cdp, sessionId, () => {
    const offenders = [...document.querySelectorAll("body *")]
      .map((el) => ({ el, rect: el.getBoundingClientRect() }))
      .filter(({ rect }) => rect.width > 0 && (rect.right > innerWidth + 1 || rect.left < -1))
      .slice(0, 5)
      .map(
        ({ el, rect }) =>
          el.tagName.toLowerCase() +
          "." +
          String(el.className).split(" ")[0] +
          " [" +
          Math.round(rect.left) +
          ", " +
          Math.round(rect.right) +
          "]"
      );
    return { scrollWidth: document.documentElement.scrollWidth, innerWidth, offenders };
  });
  if (overflow.scrollWidth > overflow.innerWidth + 1) {
    problems.push(
      label +
        ": horizontal overflow (scrollWidth " +
        overflow.scrollWidth +
        " > viewport " +
        overflow.innerWidth +
        "); widest elements: " +
        (overflow.offenders.join(", ") || "none identified")
    );
  }

  const violations = await checkAccessibility(
    cdp,
    sessionId,
    evaluateFn,
    viewport.mobile ? [] : page.keys
  );
  const { failures, allowed } = partitionViolations(page.name, violations);
  for (const failure of failures) {
    problems.push(
      label +
        ": " +
        failure.rule +
        ": " +
        failure.help +
        " (" +
        failure.node.target.join(" ") +
        ")" +
        (failure.node.html ? "\n    " + failure.node.html : "")
    );
  }

  if (screenshotsDir) {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" }, sessionId);
    writeFileSync(
      join(screenshotsDir, page.name + "-" + viewport.name + "-" + theme.name + ".png"),
      Buffer.from(shot.data, "base64")
    );
  }
  return { label, problems, allowed };
}

async function main() {
  if (typeof WebSocket === "undefined") {
    throw new Error("This suite needs Node >= 22 for the global WebSocket client.");
  }
  const options = parseArgs(process.argv.slice(2));
  const chromeBin = findChrome();
  const python = process.env.PYTHON || "python3";

  if (!options.skipBuild) {
    console.log("Building the console (npm run build:pulse) ...");
    await runToCompletion(
      process.platform === "win32" ? "npm.cmd" : "npm",
      ["run", "build:pulse"],
      { cwd: consoleDir }
    );
  }

  const workDir = mkdtempSync(join(tmpdir(), "pulse-lab-e2e-"));
  const screenshotsDir = options.screenshots ? resolve(options.screenshots) : "";
  if (screenshotsDir) mkdirSync(screenshotsDir, { recursive: true });

  const port = await freePort();
  const baseUrl = "http://127.0.0.1:" + port;
  let serviceLog = "";
  const service = spawn(
    python,
    ["-m", "pulselab", "serve", "--state", join(workDir, "state"), "--port", String(port)],
    { cwd: pulseLabDir, stdio: ["ignore", "pipe", "pipe"] }
  );
  service.stdout.on("data", (chunk) => {
    serviceLog += chunk;
  });
  service.stderr.on("data", (chunk) => {
    serviceLog += chunk;
  });

  let chrome;
  let cdp;
  const problems = [];
  const usedAllowlistIssues = new Set();
  try {
    await waitForService(baseUrl + "/", service, () => serviceLog);
    console.log("Service up at " + baseUrl + "; launching " + chromeBin + " ...");
    const launched = await launchChrome(chromeBin, join(workDir, "chrome-profile"));
    chrome = launched.chrome;
    cdp = await Cdp.connect(launched.wsUrl);
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Log.enable", {}, sessionId);
    await cdp.send("DOM.enable", {}, sessionId);
    await cdp.send("Accessibility.enable", {}, sessionId);
    // A leave-page prompt (unsaved edits) would block the next navigation.
    cdp.on("Page.javascriptDialogOpening", () => {
      cdp.send("Page.handleJavaScriptDialog", { accept: true }, sessionId).catch(() => {});
    });
    await cdp.send(
      "Emulation.setEmulatedMedia",
      {
        features: [{ name: "prefers-reduced-motion", value: "reduce" }],
      },
      sessionId
    );

    let currentLabel = "startup";
    cdp.on("Runtime.exceptionThrown", (params) => {
      const detail = params.exceptionDetails.exception?.description ?? params.exceptionDetails.text;
      problems.push(currentLabel + ": uncaught exception: " + detail);
    });
    cdp.on("Log.entryAdded", (params) => {
      const entry = params.entry;
      if (entry.level === "error" && !String(entry.url ?? "").includes("favicon")) {
        problems.push(currentLabel + ": console error: " + entry.text);
      }
    });

    for (const viewport of VIEWPORTS) {
      for (const theme of THEMES) {
        for (const page of PAGES) {
          currentLabel = page.name + " / " + viewport.name + " / " + theme.name;
          try {
            const result = await checkCombination(
              cdp,
              sessionId,
              baseUrl,
              page,
              viewport,
              theme,
              screenshotsDir
            );
            problems.push(...result.problems);
            for (const allowed of result.allowed) usedAllowlistIssues.add(allowed.issue);
            console.log(
              (result.problems.length === 0 ? "ok   " : "FAIL ") +
                result.label +
                (result.allowed.length
                  ? " (" + result.allowed.length + " allowlisted node(s))"
                  : "")
            );
          } catch (error) {
            problems.push(currentLabel + ": " + error.message);
            console.log("FAIL " + currentLabel + ": " + error.message);
          }
        }
      }
    }
  } finally {
    cdp?.close();
    chrome?.kill("SIGTERM");
    service.kill("SIGTERM");
    // Chrome can still be writing its profile just after SIGTERM.
    rmSync(workDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }

  for (const entry of A11Y_ALLOWLIST) {
    if (!usedAllowlistIssues.has(entry.issue)) {
      problems.push(
        "Stale accessibility allowlist entry: " +
          entry.rule +
          " tracked in #" +
          entry.issue +
          " no longer matches any node. Remove it from e2e/allowlist.mjs."
      );
    }
  }

  if (problems.length > 0) {
    console.error("\n" + problems.length + " problem(s):");
    for (const problem of problems) console.error("  - " + problem);
    process.exit(1);
  }
  console.log("\nAll console e2e checks passed.");
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
