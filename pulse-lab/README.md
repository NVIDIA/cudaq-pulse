# CUDA-Q Pulse Lab

Pulse Lab opens a project directory as a workspace for pulse programming and calibration. It connects visual programs and source files to typed sweep recipes, compiler output, channel timelines, and immutable run records. The local browser UI, CLI, and MCP tools share a service. The [static browser edition](tools/pages/README.md) runs the shared Pulse C ABI in WebAssembly and stores its workspaces in the browser.

## Build the local console

The local service requires Python 3.11 or later on macOS or Linux and uses only the Python standard library.
With Node.js 22 or 24, build the console once from the repository root.

```sh
cd pulse-lab
npm ci --prefix console
npm --prefix console run build:pulse
```

To explore the starter workspaces without installing the CUDA-Q Pulse toolchain, [start the workspace hub](#pulse-lab-console-and-workspaces).

## Start with the transmon example

The example uses an installed CUDA-Q Pulse C ABI library. The Python route additionally needs a project interpreter with `cudaq_pulse` installed.

From this directory:

```sh
python3 -m pulselab example /path/to/transmon-project --capi /path/to/libcudaq_pulse_c.dylib
python3 -m pulselab serve /path/to/transmon-project --open
```

Linux installations use `libcudaq_pulse_c.so`. The service binds to [`http://127.0.0.1:8765`](http://127.0.0.1:8765) by default. Pass `--port` to select another port and `--state` to place run data outside the project's ignored `.pulse-lab/` directory.

To run the Python example, supply `--python /path/to/venv/bin/python` when creating the project. An existing project can select its interpreter in `pulse-lab.json`. The native worker also recognizes `CUDAQ_PULSE_CAPI_LIBRARY`.

1. In **Compiler**, open **Rabi chevron · Pulse MLIR** from workspace search. Use **Edit experiment** to inspect the inputs and the 17 × 9 sweep. Choose **Open in Run**, then **Run experiment**. Select a cell in **Results** to inspect that point’s parameters and recorded outputs.
2. Open **Rabi chevron · Python** in **Compiler** to run the same pulse through the Python frontend. In **Run**, select a recording and use **Compare run** to compare matching sweep coordinates.
3. Open **Assistant** and enter “Set detuning from -5 to 5 with 7 points.” Review the recipe diff and choose **Apply reviewed change**. **Simulate updated recipe** then starts a job bound to the saved revision. The original run retains its pinned inputs.
4. In **Calibration → Run calibration**, select the saved routine, set the sweep axes, and run the calibration. Fit the amplitude slice on resonance and create a calibration proposal from the fit. A promoted calibration is a new record with its source run, backend, and fit. It does not change a device or rerun an experiment.

**Compiler** opens the Compiler Explorer. Open a source file from **Workspace files** and use the editor tabs to switch between open files. With a visual graph open, use Pulse Builder on the left and **Timeline** or **JSON** on the right. Drag the split handles to resize the panes. Choose a sweep point and use **Compile** or Ctrl+Enter (Command+Enter on Mac). **Output** shows compiler artifacts such as scheduled MLIR, schedule JSON, and controller output when available.

Python and Pulse MLIR edits can compile from the editor before saving. Each compile records its own source snapshot and uses the saved experiment and its registered dependencies. **Auto** is on by default and compiles eligible inputs after a pause in editing. Use **Save** in the source editor to update the project file for subsequent simulation or hardware runs. **Save MLIR source** copies scheduled output into an editable project file. For a new Pulse MLIR recipe using that file, enable **Concrete scheduled input**.

Open a file from `visuals/` in the Pulse Builder to edit a multi-channel program and generate Python or Pulse MLIR. Review the source diff before writing a generated file, or use **Use in editor** to try a fresh preview against an existing source file as a draft. The preview links operation IDs to generated source ranges. Opening a run made from a materialized visual program restores its recorded graph and source map.

**Drive waveform** uses the `drive_waveform` operation kind in version 2 graphs. Pulse Builder opens older graphs that use `play` or `drive` for this operation, including inside reusable blocks, and writes `drive_waveform` when you save the graph. The **Tone state** palette groups frequency and phase changes.

To select a named physical readout, choose **CUDA-Q Pulse 0.35+ features** in Pulse Builder, then enter the name from the system or target file under **Edit channels**. The compiler preserves the target's physical line ID and transition.

With **CUDA-Q Pulse 0.35+ features**, add **Expectation** to the main pulse sequence to record Number or Parity on a physical qudit. Give each expectation its own metric name and set **Shots per point** to 1 for exact CPU simulation. Choose that metric in **Calibration** to plot it against the recipe's parameters.

The CLI uses the same running service:

```sh
python3 -m pulselab compile experiments/rabi.lab.json --point 76
python3 -m pulselab run experiments/rabi.lab.json --detach
python3 -m pulselab list-runs
python3 -m pulselab get-run RUN_ID --point 76
python3 -m pulselab visual-emit /path/to/project/visuals/rabi-chevron.pulse.json --language python
```

## Pulse Lab console and workspaces

The Pulse Lab browser interface uses the original NVQConsole React app at `df1f8be` in `console/`. Open workspaces have primary navigation and a contextual row of section links. On narrow screens, open **Sections** to jump within a view. Choose Compact, Standard, or Large from **Settings → Text size**. The NVIDIA Dark, Light, and Retro themes are available. Compiler Explorer loads offline Monaco when you open the tab. Drag the handles or focus one and use the arrow keys to resize workspace files, the editor, and the output. The file tree remembers its width. The panes stack in narrow windows, where **View output** jumps to the compiler result.

To change the interface itself, see [Working on the Pulse Lab UI](#working-on-the-pulse-lab-ui).

After you [build the local console](#build-the-local-console), start the workspace hub from `pulse-lab/` without specifying a project.

```sh
python3 -m pulselab serve --state ~/.pulse-lab-hub --open
```

Open your project folder in the local launcher or initialize one there. In **Compiler → Workspace files**, choose **New file** and enter a project-relative filename with its extension, such as `routines/my_pulse.py` or `routines/my_pulse.mlir`. To import an existing UTF-8 file, drop it onto a workspace folder. The file tree groups starter source under **Examples**, with Python listed first. **Profiles, graphs and project files** opens the remaining files. Use workspace search to open an experiment by name. In **Compiler**, use **Set up run** to register your source as an experiment or **Edit experiment** to review its inputs, sweep axes, and adapter options. Jobs, source revisions, artifact downloads, and calibration records belong to the selected project. Run `pulselab serve PROJECT` to use a specific default project. CLI and MCP clients can select a hub project with `--workspace ID` or `PULSE_LAB_WORKSPACE`.

To get started with a simulator, choose **Transmons**, **Neutral Atoms**, or **Cat Qubits** on the launcher. Workspaces open in **Compiler** from the launcher. Switching workspaces from an open project keeps the current tab. Device and Calibration show the full 17-qubit Surface-17 chip, 16-site Rydberg chain, or five-storage-mode cat chain with its buffers and parity ancillas. The bundled single-qudit sweeps evolve only D1, A0, or C0, respectively. Each starter includes editable Python, Pulse MLIR, and visual examples. Python has the largest set of examples. The first click copies the workspace into the hub’s `starters/` directory. Reopening a managed starter upgrades unmodified example recipes and preserves edits and run history. Launch with `--starter-profile /path/to/pulse-lab.json` or set `PULSE_LAB_STARTER_PROFILE` to give new starters an installed Pulse toolchain profile. By default they use the server’s Python environment.

Python kernels use the project's Python extension. Direct Pulse MLIR uses the project’s C ABI library. Compiler, Calibration, and Run check the selected recipe’s interpreter or library and link to its Project environment field.

The primary navigation is ordered **Device → Calibration → Compiler → Run**.

- **Device** opens an overview with **Quantum** above **Control System**. Quantum contains device profiles, qudit topology, and calibration links. Control System contains wiring, device lines, controllers, and local hardware adapters. Select a category to focus it, or use its section menu to jump within the overview. **Show both** restores the full view.
- **Calibration** opens the **Calibration database** for inspecting MLIR definitions by qudit. Use **Run calibration** to sweep a saved routine, then fit results and save calibration revisions.
- **Compiler** edits workspace source, configures experiments, and displays compiler output. Attach a saved device profile in the experiment editor.
- **Run** executes the experiment selected in Compiler. **Results** shows plots for sweeps. Open **Recorded outputs** to inspect point metrics and any captured readout, waveform envelopes, density matrices, or downloads.

Register a Pulse Builder graph as a `visual` routine with the saved `.pulse.json` as its source and `routine.options.language` set to `python` or `mlir`. Select the target and toolchain options for your project. The runner captures the graph, lowers it inside the run snapshot, and records the generated source and node map. Use **Compiler** to configure the experiment and **Run** to execute it and inspect the results. **Calibration** runs and fits separate calibration sweeps. The working project only needs the graph and any declared dependencies. Draft compilation captures the unsaved graph without updating its saved file.

With a Pulse Builder graph open, select **Timeline** on the right. Drag an operation to change its start or use its duration handle to resize it. The view snaps to the selected target clock. You can also type a time or use arrow keys for one-cycle adjustments. Timing expressions use their existing graph bindings. The browser can lower sampled waveforms with their explicit clock ratios, captured alternate drive tones, and repeat regions that export their final measurement for feedback.

A visual motion channel binds a move line index. Each move sets the qudits, their source and destination sites, and the move duration. Compile shows move intervals, motion-line waits, and retained control flow. Stationary sequences with motion-line waits can run in both Labs. Simulating a reachable move requires a transport model, so direct MLIR runs with reachable moves return a diagnostic in both Labs.

## Working on the Pulse Lab UI

This section is for web developers changing the browser interface in `console/`. It needs no physics, Python or C++ knowledge. The interface is a React 18 and TypeScript app, built with Vite and Tailwind CSS and tested with Vitest.

### Prerequisites

- Node.js 22 or 24. The console's CI workflow uses Node 24. If `npm ci` prints an `EBADENGINE` warning, your terminal is using another version; switch, for example with `nvm use 22`, before you go on.
- Python 3.11 or later, only to run the local service. The service uses just the Python standard library, so there is nothing to install.
- Not the CUDA-Q Pulse toolchain. Without it, compiling or running an experiment shows a **Project toolchain needs setup** notice, and Compiler output reports `ModuleNotFoundError: No module named 'cudaq_pulse'`. That is expected and does not get in the way of UI work.

Fork the repository, clone your fork and install the dependencies:

```sh
git clone https://github.com/<your-user>/cudaq-pulse.git
cd cudaq-pulse/pulse-lab/console
npm ci
```

`npm ci` prints deprecation and `npm audit` warnings from the current dependencies; you can ignore them. Do not run `npm audit fix`, which rewrites `package-lock.json`.

### Run the UI

There are three ways to run it. Commands run from `pulse-lab/console/` unless they say otherwise.

| Way | Use it for | Needs Python | Reloads on save |
| --- | --- | --- | --- |
| Browser edition | Most UI work | No | Yes |
| Service and dev server | Work that needs the service, such as the launcher or a local project | Yes | Yes |
| Service and built UI | Checking the production build before a pull request | Yes | No: rebuild and reload |

**Browser edition.** Run the in-browser edition, which keeps workspaces in the browser:

```sh
VITE_PULSE_RUNTIME=browser npm run dev
```

Open <http://localhost:5173/console/>. It starts in **Compiler** with the Transmons sample. Vite serves the sample files from the source tree. The browser keeps its own copies of the samples. If a sample file shows HTML (it starts with `<!DOCTYPE html>`), the copy was saved during an earlier dev session: open the page in a private window, or clear the site data for `localhost:5173` (browser developer tools → **Application** → **Storage** → **Clear site data**) and reload. **Compile** and **Run** need the WebAssembly engine, which this dev server does not provide.

**Service and dev server.** Start the service in one terminal, from `pulse-lab/`:

```sh
python3 -m pulselab serve --state /tmp/pulse-lab-hub
```

Then start the dev server in a second terminal, from `pulse-lab/console/`:

```sh
npm run dev
```

The dev server proxies `/api` and the other service paths to the service, so edits in `console/src/` reload in place at <http://localhost:5173/console/>. If the service runs on another port (`--port`), point the proxy at it with `PULSE_LAB_URL`, for example `PULSE_LAB_URL=http://127.0.0.1:9000 npm run dev`. If the service is not running, the dev server logs `http proxy error: /api` with `ECONNREFUSED 127.0.0.1:8765`: start the service, or use the browser edition instead. Work at `localhost:5173` in this setup: `127.0.0.1:8765` serves the last `npm run build:pulse` output, not your edits.

**Service and built UI.** Build the interface, then serve it:

```sh
npm run build:pulse       # writes the built UI to pulse-lab/web/console/
cd .. && python3 -m pulselab serve --state /tmp/pulse-lab-hub --open
```

This opens <http://127.0.0.1:8765>. Run `npm run build:pulse` again and reload after each change. `--open` needs a browser on the same system: under WSL, open the address in your Windows browser instead.

On the launcher, choose **Transmons**. It opens in **Compiler**, and the side navigation has **Device**, **Calibration**, **Compiler** and **Run**. Transmons, Neutral Atoms and Cat Qubits are three kinds of simulated quantum hardware; treat them as sample projects.

To see the design tokens and shared components in every theme, run the browser edition (`VITE_PULSE_RUNTIME=browser npm run dev`) and open the component gallery at <http://localhost:5173/console/gallery.html>. The gallery needs no service. The gallery is for development only: the production build fails if the app imports it.

### Where things live

Paths are under `console/src/`. Tests sit next to the code they cover, as `*.test.ts` or `*.test.tsx`.

| Path | What it holds |
| --- | --- |
| `main.tsx` | The entry point that mounts the app. |
| `App.tsx` | The shell: header, side navigation, the routes for the four views, and an error boundary around each view. Compiler is served at `/`; once opened, it stays mounted, hidden, while you switch views. |
| `config/navigation.ts` | The four views (`NAV_TABS`) and the section links inside them, such as Device's **Quantum** and **Control System** categories. |
| `design/` | Shared look and feel: `tokens.css` defines colours, spacing and type for each theme (`nvidia` is Dark, `nvidia-light` is Light, `nvidia-retro` is Retro). `base.css`, `components.css` and `shell.css` hold the shared `pl-` classes, and the rest are shared components such as the command palette, copy button and toasts. |
| `pulse/rpc.ts` | Every call to the local service. `rpc()` posts to `/api`, or in the browser edition hands the call to `pulse/browser/`. |
| `pulse/` | The views and their parts: the launcher (`WorkspacePicker.tsx`), Device, Calibration and Run (`DeviceWorkspace.tsx`, `CalibrationWorkspace.tsx`, `RunWorkspace.tsx`), the Assistant, and the toolchain notice. |
| `components/` | Larger panels the views use: Compiler Explorer (`compiler/`), sweeps, topology, controller and history panels. |
| `pulse/browser/` | The in-browser edition: its engine workers, workspaces stored in the browser, and sharing. |
| `gallery/` | The development-only component gallery. |
| `test/setup.ts` | Vitest setup shared by every test. |

### Checks

Run these from `pulse-lab/console/` before opening a pull request:

```sh
npm run test:run                    # the Vitest suite
npx tsc --noEmit                    # type-check
npx eslint <the files you changed>
```

CI runs `npm ci`, the type-check, the Vitest suite and the production build on Node 24 for every change under `pulse-lab/console/`. `npm run lint` over the whole app still reports older errors, so lint only the files you changed. ESLint also prints a warning that your TypeScript version is not officially supported by `@typescript-eslint`; it still lints correctly. If a test fails in the full suite but passes when you run its file on its own (`npx vitest run <file>`), it is timing-sensitive: mention it in the pull request rather than changing the test. Many existing files are not formatted by Prettier yet, so `npm run format` would rewrite the whole app: format only what you change, and keep the diff to your change.

### UI conventions

- **Colours come from the theme.** Use the CSS variables in `design/tokens.css` (`var(--pl-...)`) or the status colours in `tailwind.config.js`: `text-danger`, `text-warning`, `text-success`, `bg-danger-soft`, `bg-warning-soft`, `border-warning-line` and the like. Do not use raw Tailwind palette colours such as `text-red-500`: each theme supplies its own contrast-safe value, and a raw colour looks the same in all three.
- **Tailwind builds its CSS from every `.ts` and `.tsx` file under `src/`**, including files the app never imports, so classes in an unused file still ship.
- **Check new or changed UI for accessibility** with the [axe DevTools](https://www.deque.com/axe/devtools/) browser extension. The Vitest suite has no axe check; `npm run test:e2e` runs axe in headless Chrome on the launcher and each view (`console/e2e/README.md`), and CI runs it nightly rather than for each pull request.
- **Show visual changes.** Add before and after screenshots in the Dark and Light themes to the pull request, and Retro too when colours change.

### Open a pull request

Follow [CONTRIBUTING.md](../CONTRIBUTING.md): take the issue with `/take` ([Taking an issue](../CONTRIBUTING.md#taking-an-issue)), branch from `main`, sign off each commit with `git commit -s` ([Developer Certificate of Origin](../CONTRIBUTING.md#developer-certificate-of-origin)), and give the pull request a title that says what changes for users. A pull request does not edit `CHANGELOG.md`.

### Words you will see in the UI

For full definitions, see the [CUDA-Q Pulse documentation](https://nvidia.github.io/cudaq-pulse/) and its glossary.

- **Qudit**: one unit of quantum information on the device, like a qubit but able to use more than two levels. Charts and chip views show one entry per qudit, such as D1 or X2.
- **Coupling**: a link between two qudits that lets them interact, drawn as a line between them in topology views.
- **Experiment** or **recipe**: a saved `*.lab.json` file that names the program to run, its fixed inputs and the values to sweep. The UI says experiment; files and code say recipe.
- **Sweep** and **sweep point**: a sweep runs the same program many times while changing one or more inputs, such as a drive amplitude, across a range. A sweep point is one combination of those values; **Point** in Compiler chooses which one to compile.
- **Compile**: turn a pulse program into a timed form a controller can run. Compiler output shows the result or the errors.
- **Pulse MLIR**: the text form of a pulse program that the compiler works on. Python and visual programs are translated into it, and Compiler output can display it.
- **Schedule**: when each pulse, readout and wait starts on each line (a control channel that drives or reads a qudit), counted in clock cycles and shown as a timeline.
- **Readout**: measuring a qudit's state during or at the end of a program. Run shows the results.
- **Calibration**: the measured settings that make pulses work on a particular device, such as each qudit's frequency and pulse amplitude. The **Calibration database** keeps them.

## Use a project you already have

Run `python3 -m pulselab init /path/to/project` or create `pulse-lab.json` at the project root. Opening a workspace indexes file metadata. A routine is loaded or executed when you request compilation or a run.

```json
{
  "version": 1,
  "name": "Transmon control",
  "default_recipe": "experiments/rabi.lab.json",
  "environment": {
    "python": ".venv/bin/python",
    "capi_library": "/opt/cudaq-pulse/lib/libcudaq_pulse_c.so"
  }
}
```

Create a recipe from the current source file or save a `*.lab.json` in the project. A recipe names a routine, its target, fixed inputs, typed sweep axes, and its optional calibration and shot count. An axis such as `detuning_hz` with `unit: "MHz"` displays values in MHz and passes Hz to the routine. Axes can use linear or logarithmic spacing or an explicit list, including integer, Boolean, and text points for routines that accept them. Several axes create a Cartesian grid. Higher dimensions appear as selectable slices. Results from supported workers appear as points finish. Fixed parameters can carry structured JSON for compatible adapters.

Pulse Lab checks for newer source revisions when refreshing the workspace. Edits in the built-in editor use revision checks, so they cannot silently overwrite an external edit. The visual editor saves `*.pulse.json` graphs and materializes ordinary Python or Pulse MLIR files. Keep the graph for visual edits and use the source diff to review regeneration. Existing handwritten routines may be registered directly. The experiment editor provides typed fixed parameters and a workspace dependency picker alongside the advanced JSON. Each run records the recipe, registered source and dependencies, resolved parameters, environment selection, and returned artifacts. Use **Run experiment** for the current saved recipe or **Reproduce simulation** on a finished recorded simulation to queue its verified captured inputs. A reproduced run records its parent and uses the toolchain paths from the captured profile. Runtime binaries and external services at those paths remain workstation dependencies.

Set **Waveform sample rate** in a recipe and open **Run → Waveform envelopes** to inspect the exported I/Q envelope. The viewer displays the recorded samples, carrier frequency, phase, and available branch conditions. An artifact with a waveform definition only shows that definition.

Edit **Controller format** under **Bindings, sweep axes, and adapter options**. Controller v1 supports partitioned targets through **Controller partition**. Set `"controller": {"controller": 1}` in `routine.options` to select partition 1. Compact controller v2 retains supported loops and is available for eligible single-controller targets. SDK exporters can add target metadata to v2. Run presents the original export and its available waveform samples. A controller export error leaves the scheduled program available for inspection.

**Run → Readout → Acquisition windows** shows first-round end times and retained loop shifts from the C ABI when a compiled program contains acquisition windows. The downloadable acquisition metadata and physical line places accompany the scheduled program. Controller artifacts retain the bytes from the SDK exporter.

| Source | How it runs |
| --- | --- |
| Python kernel | `kind: "python"` calls the registered `@pulse.kernel` using the selected interpreter and its native CUDA-Q Pulse extension. Set `options.qudits`, `options.system`, `options.system_file`, or a captured `options.system_factory` (`module:constructor`) for an in-memory system profile. |
| Python experiment script | Set `options.mode: "protocol"` and register a callable that accepts the worker request and returns the response. This supports projects with their own orchestration and analysis. |
| Project command | `kind: "command"` runs the project-declared argv command using the versioned worker protocol. Use this route for project-specific scripts and integrations. |
| Pulse MLIR or packed input | `kind: "mlir"` or `"packed"` reads input through the selected C ABI. The [native worker notes](native/README.md) describe the supported binding, scheduling, and simulation formats. |

The v1 worker reads one JSON request on stdin and writes one JSON response on stdout. Use stderr for logs. The request carries `action` (`describe`, `compile`, or `run`), `routine`, `project_root`, `point`, ordered `points`, `artifacts_dir`, and execution context such as `backend`, `target`, `shots`, and `calibration`. `project_root` is a working copy of the captured source and declared `routine.dependencies`. Workers may report progress by atomically writing `{"completed_points": N}` to `progress_path` and append finished point previews as newline-delimited `{"index": N, "metrics": {...}}` to `partial_results_path`.

A successful run returns `{"version": 1, "ok": true, "results": [...]}`. Return one result per input point, in the same order, with `point` and numeric `metrics`. Optional per-point `schedule` and `artifacts` feed the inspector. Artifact values are paths relative to `artifacts_dir`. An error uses `{"version": 1, "ok": false, "error": "message"}` and may include diagnostics. For `kind: "command"`, argv supports exact element replacements for `{source}`, `{entry}`, `{project_root}`, and `{artifacts_dir}`. The service invokes a worker only on a run request. Register routines and commands you trust in the selected environment.

## Verify the stock decoder from the command line

The check exercises the CUDA-Q QEC `single_error_lut` decoder on detectable single-qubit faults for the stock code matrices.

To verify this path on Linux with CPython 3.12, use the official `cudaq-qec-cu13==0.9.1` wheel and the hash-locked CPU dependencies. The environment needs the system OpenMP, GMP, and MPFR libraries.

```sh
PULSE_QEC_TEST_ENV=$(mktemp -d)
python3.12 -m venv "$PULSE_QEC_TEST_ENV"
"$PULSE_QEC_TEST_ENV/bin/python" -m pip install --no-deps --require-hashes -r tools/stock-qec-cu13-py312.txt
PULSE_QEC_SITE=$("$PULSE_QEC_TEST_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
LD_LIBRARY_PATH="$PULSE_QEC_SITE/nvidia/cu13/lib:$PULSE_QEC_SITE/cuquantum/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$PULSE_QEC_TEST_ENV/bin/python" -I -B tools/check-stock-qec-sdk.py
```

Use `--flavor cu12` in an environment with `cudaq-qec-cu12==0.9.1`. The check uses the installed native decoder with GPU devices hidden and emits JSON for both bases of the rotated surface and Steane codes and the Cat X-basis repetition preset. It checks the stock parity supports, detectable faults, and stabilizer-equivalent corrections for degenerate surface-code syndromes.

## Connect an agent

In the local Lab, open **Assistant** from the top bar to review scoped sweep changes and MCP proposals. On wide screens it docks next to the current tab. On smaller screens it opens as a drawer. MCP proposal tools return a `review_url` that opens the exact proposal in its workspace. Applying a proposal saves the reviewed change. A simulator recipe can then run at that saved revision, and hardware recipes use the normal Run review. For a model-driven agent, add an MCP stdio server to your client and point it at the running workspace:

```json
{
  "command": "python3",
  "args": ["-m", "pulselab", "--url", "http://127.0.0.1:8765", "mcp"],
  "cwd": "/path/to/pulse-lab"
}
```

Agent tools can inspect saved or recorded visual programs, source, schedules, points, and run comparisons. They can prepare visual, source, or recipe changes, apply reviewed revisions, submit compilation and simulation, and propose calibrations. Preparing a change returns a proposal ID that can be opened in the agent panel. Applying a proposal and running the resulting experiment are separate operations. The GUI and MCP clients both use the same revision checks and job records.

### Codex and managed sign-in

Install Codex on the local Lab host and sign in with ChatGPT through Codex. To use an external Codex client, register the Lab's MCP server. Include `--workspace ID` when connecting to a specific workspace in the hub. Use an interactive Codex session when your organization requires confirmation for an MCP proposal.

```sh
codex mcp add pulse-lab -- python3 -m pulselab --url http://127.0.0.1:8765 --workspace ID mcp
```

In the local GUI, open **Assistant → Codex chat**, select an experiment, and choose **Connect Codex**. Pulse Lab starts Codex App Server over a local pipe. If a sign-in is needed, follow the OpenAI link shown in the panel. OpenAI manages identity, account verification, credentials, and usage. Inference uses the connected ChatGPT account's individual or organization plan. Use this integration on your own Lab host.

Chat sends messages and tool results from the selected experiment and linked run to OpenAI as needed. Its tools can inspect that scope and ask to prepare a reviewed draft. Approving a draft creates a proposal. Applying it and starting a simulation are separate Lab actions. Hardware execution uses the operator review in Run. Keep the Lab server on the operator's loopback interface, since chat uses the account signed into Codex on that machine.

The standalone browser release displays an Under construction notice when you open Assistant.

## Connect a lab adapter

Add a `hardware_backends` entry in `pulse-lab.json` for a site-owned command adapter. Give it an explicit `command` array, allowed `targets`, `max_points`, and `max_shots` per point. Optional `max_total_shots`, `timeout_seconds`, and `dependencies` refine the profile. Set a recipe's `backend` to `hardware:<adapter-name>`.

The operator preview shows the selected backend, target, point count, and shot budget. The execution ticket is single-use and bound to the exact recipe, source, and adapter profile. Compile uses the routine's compiler adapter. The hardware command receives an approved `run` request and owns controller transport, the instrument reservation, and safe cancellation. Pulse Lab includes no vendor driver and the hardware adapter boundary was exercised with a mock instrument only.

An existing Python integration can register an adapter command using its own virtualenv or installed entry point. The command reads a version 1 request from stdin and returns a JSON object with one result per point in request order. The request includes the captured project, routine, target, ordered points, shots, calibration and artifact directory. Under **Review hardware run**, open **Adapter request preview** to see and download an example with the resolved routine and the first three points in adapter units. The worker launches after **Confirm hardware run**. Return metrics and relative artifact paths so Pulse Lab can display the results under the same experiment. Set instrument credentials in the Lab host's environment and list their names under **Host environment variable names** or `host_environment` on the adapter. The approval and captured project record the names. The worker receives the values from the host when it starts. A local lab host can serve the GUI directly from the partner's private checkout.

When the command names a workspace Python script directly, such as `["python", "adapters/site.py"]`, the Lab checks the script during adapter setup, links it in Compiler Explorer, and captures it with the run. List any other project files the adapter reads under **Additional workspace files**.

To plot a point's I/Q in **Run → Readout**, return an `iq_samples` artifact in `pulse-lab.readout-iq/1` format. Its `measurements` describe the `readout`, `qudit`, `iteration`, `start_ns`, and `end_ns` of each acquisition. Each row in `shots` contains an `[I, Q, level]` sample or `null` for each acquisition in that order. To retain classified levels with a run, return `shot_records` with the same `measurements` and per-shot `records`.

From **Device → Control System → Hardware adapters**, enter an adapter name and choose **Create Python adapter script**. Save the adapter, then choose **Open Python source** to connect `acquire_point()` to your existing integration in Compiler Explorer. Pulse Lab captures the script with the experiment and runs it with the workspace Python interpreter. The generated adapter reports completed points during execution and unwinds Python cleanup on cancellation. Release instrument reservations and stop acquisition through your site's SDK in that cleanup.

## Compose control electronics

Open **Device → Control System**. The simulated Transmons, Neutral Atoms, and Cat Qubits workspaces each open with a saved, editable signal diagram. Use **+ Add control unit** to select a Pulse constructor and set its fields. A DAC has a sample rate, sample grid and minimum pulse size. Assign converters, tone banks, memories and a reference clock to endpoints by connecting compatible ports or selecting existing parts. A reference to the same part preserves sharing. Route drive, probe and return paths through ordered stages, add feedback wires and enter measured delays in nanoseconds.

**Derive control system** shows signal paths, clock and sample grids, pulse bounds, memory and tone constraints, and the timing calculations behind line and feedback latency. The local Lab uses the workspace's CUDA-Q Pulse Python package and compiles an empty kernel to display the selected device's **Pulse MLIR**. Compile the experiment to inspect its full schedule, waveforms and controller export.

Save a `devices/*.electronics.json` file and attach it to a Python experiment, including a visual program lowered through Python. The recipe records `routine.options.control_composition`. Compilation applies the derived electronics to the selected quantum system and validates its wiring and limits. Each job captures the composition alongside the source and device. A partner adapter can read the captured document and construct the device passed to its existing integration. The site's adapter provides controller transport and instrument access.

The browser Lab derives the rack with the bundled CUDA-Q Pulse Python electronics SDK. **Checked Pulse MLIR** shows the attributes accepted by the browser's C ABI scheduler. Save and attach the rack to a schedulable Pulse Builder or Pulse MLIR experiment. Each simulated QPU workspace has a Pulse Builder companion to its precompiled starter. Control System offers a shortcut to the companion when the selected routine is already scheduled. Runs capture the rack revision for replay, and **Share** bundles the rack with the experiment.

The browser scheduler applies the sample grid and rate of each controller. For experiments that use several controllers, set **Controller partition** in the experiment editor to inspect one controller’s export. Compile and simulation still use the full schedule. The expanded controller format samples an envelope when the DAC rate is a whole multiple of the selected controller’s clock. For fractional ratios in a mixed-rate rack, Run retains the unsampled controller instructions and reports why the sampled preview is unavailable.

For an independent shared drive, route multiple qudit drive ports through the same **Output** and set its **Tones** and **Memory**. For shared readout, connect two probes to the same output and route their returns into the same input. **Load shared readout example** opens a wiring draft with both. Control System shows each physical group and the readout return delays by qudit. Compile checks tone overlap, distinct frequencies, and shared waveform memory. Fixed repeats use their expanded controller timing, and mutually exclusive branch arms can reuse a tone slot. Run displays the recorded slots and the input window ends for raw acquisitions. Shared lines with runtime timing, raw probes inside runtime control flow, or branches inside retained loops use the host SDK.

## Drive a group of qudits

In Pulse Builder, add a **Broadcast drive** channel and enter its member qudit IDs. Attach a captured system or target profile with the corresponding broadcast line. The optional target line name selects the saved line. The browser and direct Pulse MLIR lowerers can schedule a visual broadcast graph with one physical drive line on one controller and no extra line timing or limits. For targets with more complex wiring, choose the Python lowering supported by the target. Run shows every addressed qudit on the same recorded drive instruction.

## Use a measured drive response

Select a qudit in the **Calibration database** graph for a visual Pulse MLIR experiment and open **Measured Rabi response**. Enter the measured amplitude and rate pairs, review the plot, and save the curve to the experiment. The table starts at zero, amplitudes increase, and rates are nondecreasing in rad/ns. The experiment editor offers the same settings for a physical qudit ID.

Gaussian rotations use the curve to solve the peak for a fixed duration, amplitude ceiling, or automatic duration with a calibrated peak. The rotation must be known at compile time. The compiler emits a Gaussian waveform with the solved parameters. The simulator evolves that waveform using the recipe's Hamiltonian settings.

For bounded classical feedback in a Pulse MLIR simulation, open **Edit experiment → Classical handlers**. Add the callable by name and choose **Look up a reply** to map its scalar inputs to calibrated replies. A missing input produces an explicit diagnostic. The controller timing and hardware implementation of the callable come from the experiment's control system.

## Move a simulation to the browser

The simulated browser starters open in **Compiler** from the launcher with a bundled experiment selected. Open it in **Run** to generate its plot. Switching to another starter while in Run opens that starter’s results and previews the bundled sweep when its inputs are unchanged. Use **Import an existing workspace** to bring a compatible project into the browser. **Create workspace** displays an Under construction notice. The Transmons workspace also includes a read-only **Simulated I/Q recording** in **Compiler → Examples**. Open it to inspect archived samples from a CUDA-Q Pulse CPU simulation.

In a browser package built with Python capture, open a Python kernel under **Compiler → Examples**. **Compile** captures and schedules the current draft, then displays the Pulse MLIR in Output. Use **Python settings** in the workspace pane to choose a device or bind fixed parameters. **Open Python experiment** opens the capture in Run. Choose **Run Python script** for Python scripts that coordinate the simulator or work with multiple files. [Build the browser Python package](tools/pages/README.md)

For Python host code, use **Run Python script** in Compiler Explorer. The script can read workspace Pulse MLIR, bind parameters, run sweeps, and read recorded artifacts through the browser engine. The recorded run keeps the exact script draft and MLIR. [Browser Python scripts](tools/pages/README.md#include-the-optional-browser-python-runtime)

Open **Captured source inputs** in a recorded browser run to see the exact authoring files used for the generated Pulse MLIR. Each path opens read-only in Compiler Explorer. When the working file exists, **Use captured text as draft** brings that revision into the editor for another pass. The browser retains the working file until you save the draft. Portable experiment links and downloads carry the generated program and its simulation recipe.

Open a compatible direct Pulse MLIR simulation or a visual simulation lowered to Pulse MLIR using **Run → Recorded outputs → Recorded run**. In its details, use **Download browser experiment**. Import the result as an experiment bundle in the browser workspace picker. The bundle includes the exact captured source, sweep bindings, shot settings, and compatible device data.

Direct Pulse MLIR bundles carry captured exchange, static ZZ, sampled flux tuning, and two-photon coupling settings when they match the browser CPU simulator’s model inputs.

For Python, select a recorded point with **Scheduled MLIR** and use **Download browser point**. Supported captures include independent pulses on multiple qudits, ideal readout, probe acquisition, and built-in feedback. The bundle retains the qudit selected for the population result and resolved CPU settings, including final density capture. Use **All branches** when preparing a Python browser replay.

For a Python drive and wait routine, **Compiler Explorer → Download Python browser point** exports the selected compiled point directly. It uses the exact recipe and source captured at compile time, including an editor draft. For measurement routines, download a recorded simulation point from Run history.

For an eligible single-qudit Python transmon sweep, **Download Python browser sweep** captures the symbolic Pulse MLIR emitted by the local SDK before scheduling. Import the bundle via **Share → Open bundle**. The browser specializes and schedules the recorded float grid locally, then runs the CPU simulation. Axis values, units, fixed parameters, and device settings travel with the capture. An axis that changes the Python trace, such as an integer loop count or structural pulse length, uses the compiled-point workflow.

For a local compile with neutral-atom motion, select its recorded point and choose **Download browser motion capture**. Open the bundle in the browser and choose **Compile** to inspect its recorded motion timeline, including the qudit, source and destination sites, and exact cycle range. The bundle is marked compile-only because the CPU model uses stationary sites.

The Neutral Atoms workspace includes **Atom transport · Schedule inspection** in both Labs. Compile the editable Pulse Builder graph to inspect A0's route to and from the vacant parking site. The pinned CUDA-Q Pulse SDK schedules transport and uses stationary sites for simulation, so this experiment is marked compile-only. A local Python project with a motion-aware SDK can use its own transport model through the Python experiment path and record routes when the SDK exposes the scheduled site tree.

In **Edit experiment → Simulator interactions** for a Pulse MLIR experiment, configure exchange, static ZZ, two-photon exchange, and sampled flux response. The fields are stored as routine options and captured with the run.

In **Edit experiment**, choose exact or sampled readout branches for SDK simulations and set a shot seed for reproducible sampling. An optional maximum integration step controls the CPU solver. Enable **Record final density matrix** to inspect the complex final state at each sweep point in Run. The real, imaginary, and magnitude views identify basis states by physical qudit and offer the underlying JSON. Capture supports dense results with up to 81 basis states.

For calibrated SDK readout on the local Lab, enable **Edit experiment → Simulator readout → Record simulated I/Q samples**. Run records per-shot I/Q for each executed measurement. Open a recorded point in **Run → Readout** to inspect its clusters and download `iq-samples.json`. Use **Download browser I/Q recording** on an eligible Python simulation point, then **Share → Open bundle** in the browser Lab to inspect the archived samples.

## Parity and current coverage

`python -m tests.check_visual_parity --profile /path/to/pulse-lab.json` checks visual programs with the configured Python SDK and Pulse C ABI. `tools/check-pinned-native-sdk.py` builds the exact browser-pinned revision for those checks. The visual program checks cover multi-channel overlap, retained rounds, complex waveforms, acquisition windows, measurement and external classical feedback, and scheduled neutral-atom motion. The browser release checks compare the two visual lowerers and replay an edited 17 × 9 Rabi chevron against the pinned native C ABI. [Browser release checks](tools/pages/README.md)
