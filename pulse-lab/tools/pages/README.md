# Build and serve the Pulse Lab preview

The Pulse Lab preview workflow builds the browser Lab on Ubuntu, exercises it in Chrome with the bundled Python SDK, and uploads the `pulse-lab-preview` Actions artifact. The Lab-only ZIP contains a static site at `cudaq-pulse/pulse-lab/` and a root `README.txt` with local serving instructions. The preview workflow runs with read-only repository permissions. Its artifact uses the same base path as the project Pages site.

## Build and check the lab

Use Python 3.12, Node 24 LTS, CMake 3.30 or later, Ninja, Git, curl, tar with xz support, a C/C++ toolchain, and Chrome. On Linux, the workflow uses Ubuntu 24.04 and the runner’s preinstalled CMake, Ninja, and Google Chrome. The engine script uses the checked-in CUDA-Q Pulse SDK revision and C ABI. It verifies the SDK’s browser build script and the pinned LLVM/MLIR 22.1.8 and Emscripten SDK 4.0.21 source archives. It builds the native TableGen tools and the Pulse C ABI for WebAssembly, installs the engine and its license notices, and runs the SDK smoke test. A fresh LLVM build takes substantially longer than building the React application.

From the Pulse Lab source directory:

```sh
npm ci --prefix console
PULSE_RELEASE_WORK=$(mktemp -d)
bash tools/pages/build-browser-engine.sh "$PULSE_RELEASE_WORK/engine"
python3 tools/pages/prepare-browser-python.py --fetch \
  --pulse-repo "$PULSE_RELEASE_WORK/engine/cudaq-pulse" \
  --output "$PULSE_RELEASE_WORK/browser-python"
python3 tools/pages/stage-browser-lab.py \
  --engine-install "$PULSE_RELEASE_WORK/engine/install" \
  --python-runtime "$PULSE_RELEASE_WORK/browser-python" \
  --docs-html "$PULSE_RELEASE_WORK/site" \
  --require-provenance
node tools/pages/smoke-browser-lab.mjs "$PULSE_RELEASE_WORK/site/pulse-lab" \
  --require-provenance --require-python
```

If the browser engine is already built, pass its CMake install prefix to `--engine-install`. It needs `lib/pulse_engine.mjs`, `lib/pulse_engine.wasm`, and `share/licenses/cudaq-pulse-c/` from the CMake install. Use `--notices` if the notices were saved separately. For the browser release, `release.json` records engine checksums and paths to the engine, npm, and font notices under `licenses/`. Set `CHROME_BIN` if Chrome is installed outside its standard macOS or Linux location.

The packaged smoke test opens a shared 153-point Rabi chevron in a fresh Chrome profile, changes the drive from 32 ns to 40 ns in the source editor, saves, compiles, and runs it. It compares every population and the SHA-256 of every complete scheduled Pulse MLIR artifact against `native-edited-chevron.json`, captured from the native C ABI at the same pinned Pulse revision. The static server supplies the packaged files and the smoke test rejects host API requests. It also verifies persistence after a reload, **Ideal storage oscillator · Number and Parity**, seeded classical feedback, adaptive delays, compile-only transport, and a calibrated Pulse Builder graph. It exercises the Device overview and its category and section controls. It visits Compiler, Device, Calibration, and Run with all three QPU families.

To regenerate the fixture after changing the starter or the Pulse pin, build the pinned Pulse source as a native C library and set `PULSE_SDK_REVISION` to that commit.

```sh
python3 tools/pages/make-native-chevron-fixture.py \
  --library /absolute/path/to/libcudaq_pulse_c.so \
  --pulse-revision "$PULSE_SDK_REVISION"
```

Open a starter or import a workspace in the browser to compile Pulse MLIR and visual programs and simulate them locally. The CPU engine supports ideal level-resolving readout, exact and seeded sampled branches, bounded classical handlers, explicit exchange and ZZ interactions, sampled flux, two-photon terms, and single-carrier Number and Parity expectations. Each starter includes editable Python examples in Compiler Explorer. Use the local Lab for native Python SDK execution and hardware adapters. Use **Download browser experiment** or **Download browser point** to transfer supported runs or compiled points from local Run history.

## Include the optional browser Python runtime

The preparer fetches the official [Pyodide 0.27.7 npm tarball](https://registry.npmjs.org/pyodide/-/pyodide-0.27.7.tgz) and the upstream licenses, verifies pinned SHA-256 digests, and archives the SDK frontend from the same Git revision used by the browser engine.

```sh
python3 tools/pages/prepare-browser-python.py --fetch \
  --pulse-repo "$PULSE_RELEASE_WORK/engine/cudaq-pulse" \
  --output "$PULSE_RELEASE_WORK/browser-python"
```

To prepare the runtime offline, replace `--fetch` with `--pyodide /path/to/pyodide-0.27.7.tgz --notices /path/to/runtime-license-files`. Save the upstream notices under these filenames.

- `PYODIDE-LICENSE` [Pyodide source license](https://raw.githubusercontent.com/pyodide/pyodide/8250fdc3dc7bfd587fd8f4cc267e173095c58445/LICENSE)
- `CPYTHON-LICENSE` [CPython 3.12.7 license](https://raw.githubusercontent.com/python/cpython/v3.12.7/LICENSE)
- `EMSCRIPTEN-LICENSE` [Emscripten 3.1.58 license](https://raw.githubusercontent.com/emscripten-core/emscripten/3.1.58/LICENSE)

Add `--python-runtime "$PULSE_RELEASE_WORK/browser-python"` when invoking `stage-browser-lab.py` or `package-browser-lab.py`. The additional assets are about 15 MiB uncompressed. The static site loads Python when a Python example compiles, you choose **Run Python script**, or you derive control wiring. `release.json` records the SDK revision and runtime checksums. License files are under `licenses/browser-python/`.

In Compiler Explorer, open a Python kernel under **Examples** or select a workspace `.py` file. **Compile** captures the current editor draft through CPython and the pinned SDK's bytecode tracer. Choose **Captured Pulse MLIR** to inspect the operations emitted by Python with their source links, or **Scheduled MLIR** to inspect timing. The **Run** tab and **Open Python experiment** can open the compiled draft for simulation. The built-in single carrier has a 2 GHz clock and a 5 GHz default drive tone. Parameters remain symbolic in the captured MLIR, so the experiment can bind new values or sweep them.

- Use `@pulse.kernel` or `@pulse.kernel(schedule="asap")`. Assign the drive line with `port = get_drive_line(q)` at the start of the kernel. Use `drive(port, square(cycles, amplitude))` or `drive(port, gaussian(cycles, amplitude, sigma_cycles))`. Both accept the optional `tone=port.tone` argument.
- Shift the default tone using `shift_frequency(port.tone, delta_hz)` or `shift_phase(port.tone, delta_rad)`. Drive amplitudes and tone shifts accept inline expressions such as `gain * amplitude + bias`. Use parentheses, addition, subtraction, multiplication, and unary minus, with up to 16 operators per expression. The operands are finite real literals, imported calibration constants, or declared `float` parameters with literal defaults. Capture accepts up to eight parameters. Each operand used in a phase or amplitude expression can have a magnitude up to 1,000,000, or up to 1 THz in a frequency shift. The SDK preserves the expression when the experiment binds or sweeps its parameters.
- Use positive integer literal durations in cycles for drives and `wait(port, cycles)`. Gaussian sigma is a positive real literal in cycles. Drives, waits, and sigma are each bounded at 4,096 cycles. Use `for _ in range(count)` with a literal count from 1 to 128 and no more than three nested loops. A capture can expand to 256 operations and 65,536 cycles.

```python
import cudaq_pulse as pulse


@pulse.kernel(schedule="asap")
def ramsey(
    q: pulse.Qudit, amplitude: float = 0.125, detuning_hz: float = 0.0, phase_rad: float = 0.125
):
    port = get_drive_line(q)
    shift_frequency(port.tone, detuning_hz)
    drive(port, gaussian(16, amplitude, 4))
    wait(port, 11)
    shift_phase(port.tone, phase_rad)
    drive(port, gaussian(16, amplitude, 4))
```

**Run Python script** executes the current editor draft with top-level `await`. Import `read_text`, `compile_mlir`, `simulate_mlir`, and `read_artifact` from `pulse_lab` to work with saved workspace files and the existing browser compiler and CPU simulator. The script receives the regular run record and can read its artifacts by name. **Inspect Python compile** and **Inspect Python simulation** open those same records in Run. Each record captures the exact Python draft and its Pulse MLIR input. Run scripts you trust.

Use `await compile_experiment(path, point=1)` or `await simulate_experiment(path)` to use a saved `.lab.json` experiment directly. The saved visual graph or Pulse MLIR, device, and sweep settings drive the normal Lab run. Pass `revision=` to require a specific saved recipe revision. Use `await read_point(run["id"], point=1)` to analyze a result from the script's run. The run captures the Python script alongside those experiment inputs.

Import `compare_runs` from `pulse_lab` and use `await compare_runs(first["id"], second["id"])` to compare two simulations completed by the current script.
The result counts shared coordinates in `matched_points`. Each entry in `points` includes the first run's index and coordinates, with the second run's metrics subtracted from the first in `delta`.
If the population measurements are incompatible, the result omits the population delta and includes `population_warning`.

Use the local Lab toolchain for native SDK execution and hardware.

In **Examples**, **Independent pair** uses a saved `cudaq-pulse.system/1` device profile. **Python settings → Python device profile** also accepts an existing workspace system profile with one to four independent transmons. Set the program clock, physical carrier frequencies, positive drive scales, and a layout listing each physical carrier in parameter order. The example has a 2.5 GHz clock, physical frequencies of 4.8 and 5.3 GHz, and a layout of `[1, 0]`. Its first qudit parameter drives physical carrier 1. Annotate each leading parameter as `pulse.Qudit` and assign and drive its own line. The experiment preserves the selected profile, and Run shows all basis populations with the all-excited state as the default scalar metric.

To reuse a calibration, save a Python file containing numeric literal assignments such as `GAIN = 1.25`. After the SDK import and before the kernel, use `from calibrations.current import GAIN` to load `calibrations/current.py`. The Lab looks beside the kernel first and then at the workspace root. **Compile** uses the kernel draft and each module's saved revision. The generated Pulse MLIR includes the path and SHA-256 of each imported revision. Imported values are fixed at capture. Edit and save the module and capture again to change them. Put values you plan to sweep in the kernel signature.

**Waveform envelopes** includes one kernel with DRAG, cosine, Gaussian-square, tanh ramp, a complex derivative envelope, and literal samples. Use explicit constructor arguments in program cycles. Assign envelopes to names outside loops and combine equal-duration waveforms with `+`, `-` or `*`. A waveform can be multiplied or divided by a scalar. Use `derivative(waveform)` on analytic envelopes, including an expression such as `envelope + 1j * beta * derivative(envelope)`. The controller preview records real and imaginary samples at the program clock. Use `custom_samples([...])` with up to 252 real literals at that clock. To sweep the gain of a sampled shape, scale the whole waveform with a declared parameter.

**Synchronized pair** uses the same device profile. Use a literal number of cycles or a clock-aligned time such as `4.8 * pulse.ns` for drive and wait durations. Use `sync(left_port, right_port)` to align multiple declared lines after pulses of different lengths. Call `set_phase` or `set_frequency` on a drive line's default tone to replace its value, and `shift_phase` or `shift_frequency` to add an offset. All four operations accept sweep parameters. Run shows the synchronized timing and the resulting frequency and phase in the controller artifact.

**Flux-tuned pair** uses a two-transmon system with static exchange and an SDK frequency table for a physical flux line. The kernel uses `get_coupling_line(tuned)` for the calibrated carrier and a `float` parameter for the square waveform's duration in program cycles. The recorder preserves the selected layout and line timing. Sweep the duration from 1 to 4,096 cycles and inspect the recorded populations and density matrix in Run. This profile uses one controller on the program clock and the CPU simulator. Driven pair couplers and controller export for coupling lines require other tooling.

This device path supports two-level transmons with physical indices starting at zero, the default control system, and zero relaxation and dephasing. It uses the supplied clock, independent drive frequencies, and amplitude scales. Use the native toolchain for coupled carriers, custom controllers and calibration definitions.

**Terminal readout**, **Terminal probe**, and **Active reset** are available under **Examples**. A measurement kernel allocates its drive and readout lines at the start with `get_drive_line(q)` and `get_readout_line(q)`. Use top-level `sync(drive_line, readout_line)` to align preparation and readout. Call `readout(readout_line, square(cycles, amplitude))`, or assign one `probe(readout_line, square(cycles, amplitude))` and end with `acquire(probe_pulse, offset, square(window_cycles, weight))`. The integration window uses a nonnegative integer offset and a literal square weight and fits within the probe pulse. You can supply two discriminator rows of three real literals as an optional fourth argument.

Use a dispersive readout with an explicit resonator frequency and zero depletion for each measured carrier. Run records exact outcome probabilities with the native SDK's ideal level-readout convention. Probe captures retain the integration weights and discriminator in Pulse MLIR and show the acquisition window in Run. For an active reset, assign the readout result, sync the two lines, and end the kernel with `if measured:` around one square drive. Use `if not measured:` to drive on the ground-state outcome. To drive on both outcomes, add a single square drive in an `else` arm. Open `routines/browser-python-two-arm-feedback.py` from the staged examples to inspect the two condition paths and their probabilities. Use the local Lab for additional feedback constructs, modeled readout errors, or analog I/Q simulation.

The staged `routines/browser-python-joint-readout-feedback.py` kernel aligns two independent readouts on the same clock and applies a correction on one carrier based on the other carrier's result. Each readout keeps its physical carrier, frequency, and window in Run. The joint readout artifact shows the probability of each ordered outcome, and a shot run retains the outcome bits in that same measurement order.

The staged inverted-reply kernel declares one classical bit inverter with `@pulse.classical(max_latency_ns=0)`, a `pulse.Bits` argument, a `bool` return annotation, and the exact body `return not bit[0]`. After syncing, submit the single measured bit with `answer = invert.submit([measured]).result()` and condition the final square drive on `if answer:`. The SDK's actual specialized callable is compiled into MLIR. The portable recipe registers that callable with the existing `not_bit` simulator handler, and Run records the submitted bit, returned bit, and call time.

The staged retained reset kernels use `@pulse.kernel(schedule="asap", unroll_threshold=0)` and one top-level `for _ in range(count)` after the line assignments. Each round prepares the carrier, reads out or acquires one probe window, syncs both lines, conditionally applies one square drive, and syncs again. Use a literal count from two to six for exact ideal branches. Scheduled Pulse MLIR retains the loop and branch. Readout captures include a structured controller loop, and probe captures show the retained acquisition-window count and per-round shift in Run.

Add `--require-python` to the packaged smoke command for an opt-in build. The release smoke derives control wiring using the packaged Python SDK, tests mixed controller rates, and inspects shared drive and readout outputs. Chrome edits and captures the square, Gaussian Ramsey, two-carrier, readout, probe, conditioned-drive, inverted-reply, retained-reset, and symbolic calibration drafts in Monaco. It compares timing, branch polarity, and outcomes with the native references and verifies source, profile, and calibration module digests. It exercises a calibrated Ramsey grid with fixed and swept parameters, then stages a missing calibration module and matches the 16 basis populations of a four-carrier drive sweep. The smoke also checks that opening or editing an example without auto compile leaves the interpreter idle until you compile it. The default-build smoke verifies that the runtime, capture code, and Python actions are absent.

## Serve a standalone local build

Use the installed engine and prepared Python runtime to serve the browser Lab at a local root URL.

```sh
python3 tools/package-browser-lab.py \
  --engine "$PULSE_RELEASE_WORK/engine/install/lib" \
  --python-runtime "$PULSE_RELEASE_WORK/browser-python" \
  --output "$PULSE_RELEASE_WORK/standalone" \
  --base / --require-provenance
python3 -m http.server 8850 --bind 127.0.0.1 --directory "$PULSE_RELEASE_WORK/standalone"
```

Open [Pulse Lab](http://127.0.0.1:8850/).

## Verification status

The ABI 0.58 browser engine was built with LLVM/MLIR 22.1.8 and Emscripten 4.0.21 on macOS arm64 and passed the C ABI smoke. Active-reset and retained-readout feedback matched native branch results. Number and Parity fixtures agreed with native Python within `8e-14`. Chrome verified local source editing, simulation, persistence, share-link import, and navigation through the four workspace views.

Run **Pulse Lab branch preview** manually to upload **pulse-lab-preview** after the packaged Chrome and native checks pass. The **docs** workflow stages the browser build at `/cudaq-pulse/pulse-lab/` and deploys the complete site from `main` on the first Pulse Lab merge and every night at 08:37 UTC. Maintainers can publish on demand from **Actions → docs → Run workflow** by selecting `main`. Select a topic branch to build and download the combined `github-pages` artifact for inspection. [Docs workflow](https://github.com/NVIDIA/cudaq-pulse/actions/workflows/docs.yml)
