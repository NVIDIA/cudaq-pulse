# Console end-to-end tests

Drives the built console in headless Chrome against the local
`python3 -m pulselab serve` service, following the DevTools-protocol
approach of `pulse-lab/tools/pages/smoke-browser-lab.mjs`. Node builtins
only; `axe-core` is the single added dependency.

## Run

```sh
cd pulse-lab/console
npm ci
npm run test:e2e
```

The suite builds the console (`npm run build:pulse`), starts the service
against a throwaway state directory on a free port, and checks the
launcher, Device, Calibration, Compiler and Run pages at 1440x900 and 390x844, in
the dark and light themes. Each combination must render its heading,
produce no uncaught exceptions or console errors, not overflow
horizontally, and pass axe WCAG 2.1 A/AA checks.

Requirements: Node >= 22, Python >= 3.11, and a Chrome or Chromium
binary. Set `CHROME_BIN` if it is not on the path as `google-chrome`,
`google-chrome-stable`, `chromium` or `chromium-browser`; set `PYTHON`
to choose the interpreter.

## Options

- `node e2e/run.mjs --skip-build` reuses the existing build.
- `node e2e/run.mjs --screenshots <dir>` (or `E2E_SCREENSHOTS=<dir>`)
  writes a PNG of every page, viewport and theme combination.

## Axe allowlist

`allowlist.mjs` lists known violations that are tracked by their own
issues. An entry only covers a node when the rule, the page and the node
HTML all match, and an entry that stops matching fails the suite, so
exemptions cannot outlive their fix. Add an entry only with a tracking
issue, and remove it when that issue is fixed.
