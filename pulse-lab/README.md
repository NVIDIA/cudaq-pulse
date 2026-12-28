# CUDA-Q Pulse Lab

Pulse Lab opens a project directory as a workspace for pulse programming and calibration. It connects visual programs and source files to typed sweep recipes, compiler output, channel timelines, and immutable run records. The local browser UI, CLI, and MCP tools share a service. The [static browser edition](tools/pages/README.md) runs the shared Pulse C ABI in WebAssembly and stores its workspaces in the browser.

## Start with the transmon example

Pulse Lab needs Python 3.11 or later on macOS or Linux. The local service uses the Python standard library and serves a bundled frontend. The example uses an installed CUDA-Q Pulse C ABI library. The Python route additionally needs a project interpreter with `cudaq_pulse` installed. The Rust route needs the CUDA-Q Pulse Rust crate, a compatible C ABI installation, and the selected Cargo toolchain and dependency cache.

From this directory:

```sh
python3 -m pulselab example /path/to/transmon-project --capi /path/to/libcudaq_pulse_c.dylib
python3 -m pulselab serve /path/to/transmon-project --open
```

Linux installations use `libcudaq_pulse_c.so`. The service binds to [`http://127.0.0.1:8765`](http://127.0.0.1:8765) by default. Pass `--port` to select another port and `--state` to place run data outside the project's ignored `.pulse-lab/` directory.

To enable all three example recipes, supply `--python /path/to/venv/bin/python` and `--rust-crate /path/to/checkout/rust/cudaq-pulse` when creating the example. `--cargo`, `--cargo-home`, and `--cargo-target-dir` select a nondefault toolchain and its caches. An existing project can set these paths in `pulse-lab.json` instead. The native worker also recognizes `CUDAQ_PULSE_CAPI_LIBRARY`.

1. In **Run**, open **Rabi chevron · Pulse MLIR**. Validate and simulate the 17 × 9 experiment. In **Calibration**, click a sweep cell to inspect its parameters, result, schedule, and artifacts.
2. Open the Python or Rust recipe to run the same pulse through a different frontend. Open a run from the history and use **Compare** to compare matching coordinates.
3. Open **Assistant** and enter “Set detuning from -5 to 5 with 7 points.” Review the recipe diff and choose **Apply reviewed change**. **Simulate updated recipe** then starts a job bound to the saved revision. The original run retains its pinned inputs.
4. Fit the amplitude slice on resonance and create a calibration proposal from the fit. A promoted calibration is a new record with its source run, backend, and fit. It does not change a device or rerun an experiment.

If the Rust profile is configured, open **Measurement-conditioned active reset · Rust** for a routine with real controller-time feedback. The selected result records the modeled branch outcomes and two measurements, with the sampled shot records available for inspection.

**Compiler** opens the Compiler Explorer. Open a project file from the collapsible **Workspace files** tree and switch among your open files with editor tabs. The Pulse Builder sits above the source editor. Drag the split handles to resize those panels and the output pane. Choose an experiment and sweep point, then use **Compile** or Ctrl+Enter (Command+Enter on Mac). The output selector opens the artifacts produced by the compiler, including scheduled MLIR, schedule JSON, and controller output when available.

Python, Rust, and Pulse MLIR edits can compile from the editor before saving. Each compile records its own source snapshot and uses the saved experiment and its registered dependencies. **Auto** compiles after a pause in editing. Use **Save** in the source editor to update the project file for subsequent simulation or hardware runs. **Save MLIR source** copies scheduled output into an editable project file. For a new Pulse MLIR recipe using that file, enable **Concrete scheduled input**.

Open a file from `visuals/` in the Pulse Builder to edit a multi-channel program and generate Python or Rust. Review the source diff before writing a generated file, or use **Use in editor** to try a fresh preview against an existing source file as a draft. The preview links operation IDs to generated source ranges. Opening a run made from a materialized visual program restores its recorded graph and source map.

**Drive waveform** uses the `drive_waveform` operation kind in version 2 graphs. Pulse Builder opens older graphs that use `play` or `drive` for this operation, including inside reusable blocks, and writes `drive_waveform` when you save the graph. The **Tone state** palette groups frequency and phase changes.

To select a named physical readout, choose **CUDA-Q Pulse 0.35+ features** in Pulse Builder, then enter the name from the system or target file under **Edit channels**. Rust previews use the public `#[kernel]` syntax and require a crate with `readout_line_named`. The compiler preserves the target's physical line ID and transition.

With **CUDA-Q Pulse 0.35+ features**, add **Expectation** to the main pulse sequence to record Number or Parity on a physical carrier. Give each expectation its own metric name and set **Shots per point** to 1 for exact CPU simulation. Choose that metric in **Calibration** to plot it against the recipe's parameters. Rust can read carrier dimensions from the system file or the recipe's `level_counts`.

The CLI uses the same running service:

```sh
python3 -m pulselab compile experiments/rabi.lab.json --point 76
python3 -m pulselab run experiments/rabi.lab.json --detach
python3 -m pulselab list-runs
python3 -m pulselab get-run RUN_ID --point 76
python3 -m pulselab visual-emit /path/to/project/visuals/rabi-chevron.pulse.json --language rust
```

## Pulse Lab console and workspaces

The Pulse Lab browser interface uses the original NVQConsole React app at `df1f8be` in `console/`. Open workspaces have primary navigation and a contextual row of section links. On narrow screens, open **Sections** to jump within a view. Choose Compact, Standard, or Large from **Settings → Text size**. The NVIDIA Dark, Light, and Retro themes are available. Compiler Explorer loads offline Monaco when you open the tab. Drag the handles or focus one and use the arrow keys to resize workspace files, the editor, and the output. The file tree remembers its width. The panes stack in narrow windows, where **View output** jumps to the compiler result.

Start the project-neutral workspace hub.

```sh
python3 -m pulselab serve --state /path/to/pulse-lab-hub --open
```

Open your project folder in the launcher or initialize one there. In Compiler Explorer, **New file → Import a local file** copies a UTF-8 source file into the current project and opens it for editing. The file tree shows source first and groups starter programs under **Examples**. Python appears first, with readable titles and language extensions. **Profiles, graphs and project files** opens the remaining files. Use workspace search to open an experiment by name, or use **Edit experiment** beside the selected source to review its input bindings. Jobs, source revisions, artifact downloads, and calibration records belong to the selected project. Run `pulselab serve PROJECT` to use a specific default project. CLI and MCP clients can select a hub project with `--workspace ID` or `PULSE_LAB_WORKSPACE`.

To get started with a simulator, choose **Transmons**, **Neutral Atoms**, or **Cat Qubits** on the launcher. Device and Calibration show the full 17-qubit Surface-17 chip, 16-site Rydberg chain, or five-storage-mode cat chain with its buffers and parity ancillas. The bundled single-carrier sweeps evolve only D1, A0, or C0, respectively. Each starter includes editable Python, Rust, Pulse MLIR, and visual examples. Python has the largest set of examples. Fresh native starters open the first Python experiment. The first click copies the workspace into the hub’s `starters/` directory. Reopening a managed starter upgrades unmodified example recipes and preserves edits and run history. Launch with `--starter-profile /path/to/pulse-lab.json` or set `PULSE_LAB_STARTER_PROFILE` to give new starters an installed Pulse toolchain profile. By default they use the server’s Python environment.

Python kernels use the project's Python extension. Rust kernels and compatible Pulse MLIR use the project compiler and C ABI profile. Compiler, Run, and Calibration check the relevant interpreter, crate, Cargo, and library paths for the selected recipe and link to the corresponding Project environment field.

- **Compiler** edits workspace source, binds routines to experiments, and displays compiled MLIR and controller output. Set **System file** or **Rust target JSON** in the experiment dialog to attach a saved device profile.
- **Run** executes the selected recipe and displays the recorded schedule, readouts, and artifacts. Local Python and Rust CPU runs can retain simulated readout IQ for plotting and download. **Analyze in Calibration** opens a completed run's results.
- **Calibration** combines sweep setup, results, fits, and revision history with a qubit-by-qubit view of MLIR calibration definitions.
- **Device** shows topology and control resources. Use it to compose electronics, connect control paths, and configure hardware adapters.
- **QEC** runs seeded noisy memory circuits for the rotated surface code, Steane code, and X-basis repetition code. Change CNOT and readout error rates, then inspect detector counts by check and round and logical flips before and after the local single-fault decoder. The starter examples show individual fault paths and link to the CUDA-Q QEC check definitions. The tab also opens recorded decoder evidence from native, command, and hardware adapters at specific runs and points.

Register a Pulse Builder graph as a `visual` routine with the saved `.pulse.json` as its source and `routine.options.language` set to `rust`, `python`, or `mlir`. Select the target and toolchain options for your project. The runner captures the graph, lowers it inside the run snapshot, and records the generated source and node map. **Run** executes and inspects the recipe, and **Calibration** configures and analyzes its sweep. The working project only needs the graph and any declared dependencies. Draft compilation captures the unsaved graph without updating its saved file.

In **Pulse Builder → Timing**, drag an operation to change its start or use its duration handle to resize it. The view snaps to the selected target clock. You can also type a time or use arrow keys for one-cycle adjustments. Timing expressions use their existing graph bindings. The browser can lower sampled waveforms with their explicit clock ratios, captured alternate drive tones, and repeat regions that export their final measurement for feedback.

A visual motion channel binds a move line index. Each move sets the carriers, their source and destination sites, and the move duration. Compile shows move intervals, motion-line waits, and retained control flow. Stationary sequences with motion-line waits can run in both Labs. Simulating a reachable move requires a transport model, so direct MLIR runs with reachable moves return a diagnostic in both Labs.

To rebuild the frontend, run the following in the project checkout.

```sh
cd console
npm ci
npm run build:pulse
```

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

Pulse Lab checks for newer source revisions when refreshing the workspace. Edits in the built-in editor use revision checks, so they cannot silently overwrite an external edit. The visual editor saves `*.pulse.json` graphs and materializes ordinary Python or Rust files. Keep the graph for visual edits and use the source diff to review regeneration. Existing handwritten routines may be registered directly. The experiment editor provides typed fixed parameters and a workspace dependency picker alongside the advanced JSON. Each run records the recipe, registered source and dependencies, resolved parameters, environment selection, and returned artifacts. Use **Run experiment** for the current saved recipe or **Reproduce simulation** on a finished recorded simulation to queue its verified captured inputs. A reproduced run records its parent and uses the toolchain paths from the captured profile. Runtime binaries and external services at those paths remain workstation dependencies.

Set **Waveform sample rate** in a recipe and open the controller artifact to inspect its exported I/Q envelope. The viewer displays the recorded samples, frequency, phase, and available branch conditions. An artifact with a waveform definition only shows that definition.

Edit **Controller format** under **Bindings, sweep axes, and adapter options**. Controller v1 supports partitioned targets through **Controller partition**. Set `"controller": {"controller": 1}` in `routine.options` to select partition 1. Compact controller v2 retains supported loops and is available for eligible single-controller targets. SDK exporters can add target metadata to v2. Run presents the original export and its available waveform samples. A controller export error leaves the scheduled program available for inspection.

**Measurements → Acquisition windows** shows first-round end times and retained loop shifts from the C ABI when a compiled program contains acquisition windows. The downloadable acquisition metadata and physical line places accompany the scheduled program. Controller artifacts retain the bytes from the SDK exporter.

| Source | How it runs |
| --- | --- |
| Python kernel | `kind: "python"` calls the registered `@pulse.kernel` using the selected interpreter and its native CUDA-Q Pulse extension. Set `options.qudits`, `options.system`, `options.system_file`, or a captured `options.system_factory` (`module:constructor`) for an in-memory system profile. |
| Python experiment script | Set `options.mode: "protocol"` and register a callable that accepts the worker request and returns the response. This supports projects with their own orchestration and analysis. |
| Rust pulse kernel | `kind: "rust"` compiles a registered entry `pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError>` with the selected Cargo profile. Set `options.target_json` to the project's Pulse target or use `options.system_file` on a profile that can resolve a full quantum system, including its rotation-area calibration. Captured dependencies may include modules used by the entry. |
| Existing Rust program or another language | `kind: "command"` runs the project-declared argv command using the versioned worker protocol. Use this route for an existing Cargo workspace, project-specific scripts, and other languages. |
| Pulse MLIR or packed input | `kind: "mlir"` or `"packed"` reads input through the selected C ABI. The [native worker notes](native/README.md) describe the supported binding, scheduling, and simulation formats. |

The v1 worker reads one JSON request on stdin and writes one JSON response on stdout. Use stderr for logs. The request carries `action` (`describe`, `compile`, or `run`), `routine`, `project_root`, `point`, ordered `points`, `artifacts_dir`, and execution context such as `backend`, `target`, `shots`, and `calibration`. `project_root` is a working copy of the captured source and declared `routine.dependencies`. Workers may report progress by atomically writing `{"completed_points": N}` to `progress_path` and append finished point previews as newline-delimited `{"index": N, "metrics": {...}}` to `partial_results_path`.

A successful run returns `{"version": 1, "ok": true, "results": [...]}`. Return one result per input point, in the same order, with `point` and numeric `metrics`. Optional per-point `schedule` and `artifacts` feed the inspector. Artifact values are paths relative to `artifacts_dir`. An error uses `{"version": 1, "ok": false, "error": "message"}` and may include diagnostics. For `kind: "command"`, argv supports exact element replacements for `{source}`, `{entry}`, `{project_root}`, and `{artifacts_dir}`. The service invokes a worker only on a run request. Register routines and commands you trust in the selected environment.

**Decoder health** shows recorded decoder calls and named `decoder_`, `decode_`, or `qec_` metrics for the selected point. A command or hardware adapter can register a per-point `decoder_diagnostics` JSON artifact with `version: 1`, optional `decoder` and `status` strings, a `metrics` object of finite numbers, and a `calls` array. Each call uses `function`, with optional `start_ns`, `end_ns`, `latency_ns`, `deadline_ns`, `in_time`, `inputs`, and `answer`. Supply timing in nanoseconds on the same clock. If the artifact omits calls, the view also recognizes explicitly named decoder calls in native branch records. The point inspector labels branch probabilities and uses measured timestamps or reported latency when available.

When the selected point includes retained shots and acquisition identities, open **Map recorded readouts** in QEC and assign an acquisition to each check and round. Choose **Save readout mapping**, then run the saved experiment to capture it. **Recorded detector changes** computes the XOR between rounds from that point's measured bits and identifies skipped or nonbinary shots. This works with native shot matrices and partner `shot_records` artifacts that include measurement metadata.

## Configure detector simulation

To use your own CSS stabilizers in **QEC → Memory simulation**, create `qec/memory.json` in the workspace. Use zero-based data-qubit indices. The logical operators must commute with every check and anticommute with each other. This circuit-level Pauli model uses the selected error rates. Use recorded decoder telemetry to inspect results from an SDK or hardware run.

```json
{
  "version": 1,
  "name": "Three-qubit phase memory",
  "qubits": 3,
  "memory_basis": "X",
  "checks": [
    { "id": "X01", "basis": "X", "support": [0, 1] },
    { "id": "X12", "basis": "X", "support": [1, 2] }
  ],
  "logical": { "X": [0], "Z": [0, 1, 2] }
}
```

The native Lab’s **CUDA-Q QEC SDK check** exercises the stock `single_error_lut` decoder on each detectable single-qubit fault using the selected code’s parity checks. Select the workspace code to pass its saved CSS check matrix to the same decoder. The parity table identifies the saved checks, and the fault list flags residual logical flips even when a correction matches the syndrome. It uses the workspace Python by default. To use a separate environment with CUDA-Q QEC and NumPy, select **QEC Python settings** and set **CUDA-Q QEC interpreter**. The workspace saves the path as `environment.qec_python` in `pulse-lab.json`. Clear the field to return to the workspace Python.

To verify this path on Linux with CPython 3.12, use the official `cudaq-qec-cu13==0.9.1` wheel and the hash-locked CPU dependencies. The environment needs the system OpenMP, GMP, and MPFR libraries.

```sh
PULSE_QEC_TEST_ENV=$(mktemp -d)
python3.12 -m venv "$PULSE_QEC_TEST_ENV"
"$PULSE_QEC_TEST_ENV/bin/python" -m pip install --no-deps --require-hashes -r tools/stock-qec-cu13-py312.txt
PULSE_QEC_SITE=$("$PULSE_QEC_TEST_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
LD_LIBRARY_PATH="$PULSE_QEC_SITE/nvidia/cu13/lib:$PULSE_QEC_SITE/cuquantum/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$PULSE_QEC_TEST_ENV/bin/python" -I -B tools/check-stock-qec-sdk.py
```

Use **QEC → QEC Python settings** to select `$PULSE_QEC_TEST_ENV/bin/python` for a workspace. The Lab locates the CUDA runtime and stabilizer libraries installed alongside that interpreter's wheels.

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

To plot a point's I/Q in **Run → Readout**, return an `iq_samples` artifact in `pulse-lab.readout-iq/1` format. Its `measurements` describe the `readout`, `qudit`, `iteration`, `start_ns`, and `end_ns` of each acquisition. Each row in `shots` contains an `[I, Q, level]` sample or `null` for each acquisition in that order. To inspect detectors in **QEC**, return `shot_records` with the same `measurements` and per-shot `records` of classified levels. Use `decoder_diagnostics` for decoder call timing and metrics.

From **Device → Hardware adapters**, enter an adapter name and choose **Create Python adapter script**. Save the adapter, then choose **Open Python source** to connect `acquire_point()` to your existing integration in Compiler Explorer. Pulse Lab captures the script with the experiment and runs it with the workspace Python interpreter. The generated adapter reports completed points during execution and unwinds Python cleanup on cancellation. Release instrument reservations and stop acquisition through your site's SDK in that cleanup.

## Compose control electronics

Open **Device → Control electronics**. Use **+ Add control unit** to select a Pulse constructor and set its fields. A DAC has a sample rate, sample grid and minimum pulse size. Assign converters, tone banks, memories and a reference clock to endpoints by selecting existing parts. A reference to the same part preserves sharing. Route drive, probe and return paths through ordered stages, add feedback wires and enter measured delays in nanoseconds. The one-carrier example is an editable starting point.

**Derive control system** shows signal paths, clock and sample grids, pulse bounds, memory and tone constraints, and the timing calculations behind line and feedback latency. The local Lab uses the workspace's CUDA-Q Pulse Python package and compiles an empty kernel to display the selected device's **Pulse MLIR**. Compile the experiment to inspect its full schedule, waveforms and controller export.

Save a `devices/*.electronics.json` file and attach it to a Python or Rust experiment, including a visual program lowered through either frontend. A Rust experiment needs a saved quantum system file for SDK derivation. The recipe records `routine.options.control_composition`. Compilation applies the derived electronics to the selected quantum system and validates its wiring and limits. Each job captures the composition alongside the source and device. A partner adapter can read the captured document and construct the device passed to its existing integration. The site's adapter provides controller transport and instrument access.

The browser Lab derives the rack with the pinned CUDA-Q Pulse electronics SDK compiled to WebAssembly. **Checked Pulse MLIR** shows the attributes accepted by the browser's C ABI scheduler. Save and attach the rack to a schedulable Pulse Builder or Pulse MLIR experiment. Each simulated QPU workspace has a Pulse Builder companion to its precompiled starter. Device offers a shortcut to the companion when the selected routine is already scheduled. Runs capture the rack revision for replay, and **Share** bundles the rack with the experiment.

The browser scheduler applies the sample grid and rate of each controller. For experiments that use several controllers, set **Controller partition** in the experiment editor to inspect one controller’s export. Compile and simulation still use the full schedule. The expanded controller format samples an envelope when the DAC rate is a whole multiple of the selected controller’s clock. For fractional ratios in a mixed-rate rack, Run retains the unsampled controller instructions and reports why the sampled preview is unavailable.

For an independent shared drive, route multiple carrier drive ports through the same **Output** and set its **Tones** and **Memory**. For shared readout, connect two probes to the same output and route their returns into the same input. **Load shared readout example** opens a wiring draft with both. Device shows each physical group and the readout return delays by carrier. Compile checks tone overlap, distinct frequencies, and shared waveform memory. Fixed repeats use their expanded controller timing, and mutually exclusive branch arms can reuse a tone slot. Run displays the recorded slots and the input window ends for raw acquisitions. Shared lines with runtime timing, raw probes inside runtime control flow, or branches inside retained loops use the host SDK.

## Drive a group of carriers

In Pulse Builder, add a **Broadcast drive** channel and enter its member carrier IDs. Attach a captured system or target profile with the corresponding broadcast line. The optional target line name selects the saved line. The browser and direct Pulse MLIR lowerers can schedule a visual broadcast graph with one physical drive line on one controller and no extra line timing or limits. For targets with more complex wiring, choose the Python or Rust lowering supported by the target. Run shows every addressed carrier on the same recorded drive instruction.

## Use a measured drive response

Select a carrier on the **Calibration** graph for a visual Pulse MLIR experiment and open **Measured Rabi response**. Enter the measured amplitude and rate pairs, review the plot, and save the curve to the experiment. The table starts at zero, amplitudes increase, and rates are nondecreasing in rad/ns. The experiment editor offers the same settings for a physical carrier ID.

Gaussian rotations use the curve to solve the peak for a fixed duration, amplitude ceiling, or automatic duration with a calibrated peak. The rotation must be known at compile time. The compiler emits a Gaussian waveform with the solved parameters. The simulator evolves that waveform using the recipe's Hamiltonian settings.

For bounded classical feedback in a Pulse MLIR simulation, open **Edit experiment → Classical handlers**. Add the callable by name and choose **Look up a reply** to map its scalar inputs to calibrated replies. A missing input produces an explicit diagnostic. The controller timing and hardware implementation of the callable come from the experiment's control system.

## Move a simulation to the browser

In a browser package built with Python capture, open a Python kernel under **Compiler → Examples**. **Compile** captures and schedules the current draft, then displays the Pulse MLIR in Output. Use **Python settings** in the workspace pane to choose a device or bind fixed parameters. **Open Python experiment** opens the capture in Run. Choose **Run Python script** for Python scripts that coordinate the simulator or work with multiple files. [Build the browser Python package](tools/pages/README.md)

For Python host code, use **Run Python script** in Compiler Explorer. The script can read workspace Pulse MLIR, bind parameters, run sweeps, and read recorded artifacts through the browser engine. The recorded run keeps the exact script draft and MLIR. [Browser Python scripts](tools/pages/README.md#include-the-optional-browser-python-runtime)

With the browser Rust runtime included, use **Rust source → Open editable recorder example**, then **Build and import**. The recorder uses the current Rust editor draft and saves its captured program as an experiment. [Browser Rust compiler](tools/pages/README.md#include-the-optional-browser-rust-compiler)

Open **Captured source inputs** in a recorded browser run to see the exact authoring files used for the generated Pulse MLIR. Each path opens read-only in Compiler Explorer. When the working file exists, **Use captured text as draft** brings that revision into the editor for another pass. The browser retains the working file until you save the draft. Portable experiment links and downloads carry the generated program and its simulation recipe.

Open a compatible direct Pulse MLIR simulation or a visual simulation lowered to Pulse MLIR in **Run → Recorded runs**. In its details, use **Download browser experiment**. Import the result as an experiment bundle in the browser workspace picker. The bundle includes the exact captured source, sweep bindings, shot settings, and compatible device data.

Direct Pulse MLIR bundles carry captured exchange, static ZZ, sampled flux tuning, and two-photon coupling settings when they match the browser CPU simulator’s model inputs.

For Python or Rust, select a recorded point with **Scheduled MLIR** and use **Download browser point**. Supported captures include independent multi-carrier pulses, ideal readout, probe acquisition, and built-in feedback. The bundle retains the recorded population carrier and resolved CPU settings, including final density capture. Supported Rust captures with a shot seed replay their exact or sampled shot records. Use **All branches** when preparing a Python browser replay.

For a Python drive and wait routine, **Compiler Explorer → Download Python browser point** exports the selected compiled point directly. It uses the exact recipe and source captured at compile time, including an editor draft. For measurement routines, download a recorded simulation point from Run history.

For an eligible single-carrier Python transmon sweep, **Download Python browser sweep** captures the symbolic Pulse MLIR emitted by the local SDK before scheduling. Import the bundle via **Share → Open bundle**. The browser specializes and schedules the recorded float grid locally, then runs the CPU simulation. Axis values, units, fixed parameters, and device settings travel with the capture. An axis that changes the Python trace, such as an integer loop count or structural pulse length, uses the compiled-point workflow.

For a local compile with neutral-atom motion, select its recorded point and choose **Download browser motion capture**. Open the bundle in the browser and choose **Compile** to inspect its recorded motion timeline, including the carrier, source and destination sites, and exact cycle range. The bundle is marked compile-only because the CPU model uses stationary sites.

The Neutral Atoms workspace includes **Atom transport · Schedule inspection** in both Labs. Compile the editable Pulse Builder graph to inspect A0's route to and from the vacant parking site. The pinned CUDA-Q Pulse SDK schedules transport and uses stationary sites for simulation, so this experiment is marked compile-only. A local Python project with a motion-aware SDK can use its own transport model through the Python experiment path and record routes when the SDK exposes the scheduled site tree.

In the local Lab, **Compiler Explorer → Rust recorder** opens the editable example and builds the saved source with a registered offline Rust toolchain. Download its Wasm or a reproducible archive, then use **Import Rust recorder** from the browser command palette to capture an editable Pulse MLIR experiment. [Precompiled Rust recorders](tools/pages/rust-recorder.md)

In **Edit experiment → Simulator interactions** for a Pulse MLIR experiment, configure exchange, static ZZ, two-photon exchange, and sampled flux response. The fields are stored as routine options and captured with the run.

In **Edit experiment**, choose exact or sampled readout branches for SDK simulations and set a shot seed for reproducible sampling. An optional maximum integration step controls the CPU solver. Enable **Record final density matrix** to inspect the complex final state at each sweep point in Run. The real, imaginary, and magnitude views identify basis states by physical carrier and offer the underlying JSON. Capture supports dense results with up to 81 basis states.

For calibrated SDK readout on the local Lab, enable **Edit experiment → Simulator readout → Record simulated I/Q samples**. Run records per-shot I/Q for each executed measurement. Open the selected point in Run to inspect its clusters and download `iq-samples.json`. Rust requires a captured system file with a supported dispersive readout model and ideal level assignment.

A seeded Rust I/Q run with fixed envelopes and receiver settings also offers **Download browser I/Q experiment**. Import it through **Share → Open bundle** and run it to regenerate the recorded analog measurements. The original compiled Pulse MLIR and shot seed define the replay. The Measurements view preserves branch-skipped shots.

## Parity and current coverage

`python -m tests.check_visual_parity --profile /path/to/pulse-lab.json` compares Python and Rust using the configured SDKs. `tools/check-pinned-native-sdk.py` builds the exact browser-pinned revision for those checks. The visual program checks cover multi-channel overlap, retained rounds, complex waveforms, acquisition windows, measurement and external classical feedback, and scheduled neutral-atom motion. Each frontend can also register routines authored in its own source language. The browser release checks compare the two visual lowerers and replay an edited 17 × 9 Rabi chevron against the pinned native C ABI. [Browser release checks](tools/pages/README.md)
