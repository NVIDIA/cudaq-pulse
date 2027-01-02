# Console end-to-end tests

Drives the built console in headless Chrome against the local
`python3 -m pulselab serve` service, following the DevTools-protocol
approach of `pulse-lab/tools/pages/smoke-browser-lab.mjs`. Node builtins
only, no added dependencies.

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
horizontally, and pass the accessibility checks in `a11y.mjs`.

Requirements: Node >= 22, Python >= 3.11, and a Chrome or Chromium
binary. Set `CHROME_BIN` if it is not on the path as `google-chrome`,
`google-chrome-stable`, `chromium` or `chromium-browser`; set `PYTHON`
to choose the interpreter.

## Options

- `node e2e/run.mjs --skip-build` reuses the existing build.
- `node e2e/run.mjs --screenshots <dir>` (or `E2E_SCREENSHOTS=<dir>`)
  writes a PNG of every page, viewport and theme combination.

## Accessibility checks

`a11y.mjs` reads Chrome's accessibility tree (the one assistive
technology and role-based locators use) and the DOM, and checks that:

- buttons, links, form fields and other interactive roles have an
  accessible name, images have a text alternative and dialogs a name;
- the page has one main landmark, and landmarks sharing a role have
  distinct names;
- element ids are unique, and `aria-labelledby` / `aria-describedby`
  reference ids that exist;
- the page has a title and a `lang` attribute;
- at the desktop viewport, each page's key controls (section navigation,
  search, theme toggle, settings, the launcher's starter) can be reached
  with Tab, and every element that takes focus on the way is on screen.

Colour contrast is covered by the Vitest WCAG contrast test in
`src/design/tokens.test.ts`.

## Allowlist

`allowlist.mjs` lists known accessibility violations that are tracked by
their own issues. An entry only covers a node when the check, the page
and the node HTML all match, and an entry that stops matching fails the
suite, so exemptions cannot outlive their fix. Add an entry only with a
tracking issue, and remove it when that issue is fixed.
