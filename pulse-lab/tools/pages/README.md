# Build and serve the Pulse Lab preview

In `NVIDIA/cudaq-pulse`, pushes to `pulse-lab-preview` build the browser Lab on Ubuntu, exercise it in Chrome with both bundled language toolchains, and upload the `pulse-lab-preview` Actions artifact. The Lab-only ZIP contains a static site at `cudaq-pulse/pulse-lab/` and a root `README.txt` with local serving instructions. The preview workflow runs with read-only repository permissions. Its artifact uses the same base path as the project Pages site.

GitHub Pages provides one deployment per repository. A separate public Pages URL needs a separate Pages project. The branch artifact can be tested without a Pages deployment.

The reusable `pulse-lab-build.yml` builds a `pulse-browser-lab` artifact for a docs workflow. Add its contents under `pulse-lab/` in the Pages artifact. Vite builds its URLs for `/cudaq-pulse/pulse-lab/`.

## Build and check the lab

Use Python 3.12, Node 24 LTS, CMake 3.30 or later, Ninja, Git, curl, tar with xz support, a C/C++ toolchain, and Chrome. On Linux, the workflow uses Ubuntu 24.04 and the runner’s preinstalled CMake, Ninja, and Google Chrome. The engine script checks out CUDA-Q Pulse at `c73f26a78189ca23f666441edecb620a77d4a4fd`, the Pulse Lab SDK draft with C ABI 0.58. It verifies the SDK’s browser build script and the pinned LLVM/MLIR 22.1.8 and Emscripten SDK 4.0.21 source archives. It builds the native TableGen tools and the Pulse C ABI for WebAssembly, installs the engine and its license notices, and runs the SDK smoke test. A fresh LLVM build takes substantially longer than building the React application.

The control electronics module and browser Rust recorder use the independently pinned Rust SDK at `e7914ef0f00f59905473a3ab37752ac662b3abff`. The browser engine compiles and simulates the Rust recorder's packed programs through C ABI 0.58. Electronics builds use Rust 1.101.0, a portability patch, and the checked Cargo lockfile. The compiler remaps source paths and uses stable local crate identifiers so the build directory does not affect Wasm bytes. A Node ABI smoke runs before staging. The build records the Rust SDK revision, compiler version, and digests for the build script, sources, patch, and Wasm.

From the Pulse Lab source directory:

```sh
npm ci --prefix console
PULSE_RELEASE_WORK=$(mktemp -d)
bash tools/pages/build-browser-engine.sh "$PULSE_RELEASE_WORK/engine"
rustup toolchain install 1.101.0 --profile minimal --target wasm32-unknown-unknown
RUSTUP_TOOLCHAIN=1.101.0 bash tools/pages/build-electronics-wasm.sh \
  "$PULSE_RELEASE_WORK/electronics"
python3 tools/pages/stage-browser-lab.py \
  --engine-install "$PULSE_RELEASE_WORK/engine/install" \
  --electronics-install "$PULSE_RELEASE_WORK/electronics/install" \
  --docs-html "$PULSE_RELEASE_WORK/site" \
  --require-provenance
node tools/pages/smoke-browser-lab.mjs "$PULSE_RELEASE_WORK/site/pulse-lab" \
  --require-provenance --require-electronics
```

If the browser engine is already built, pass its CMake install prefix to `--engine-install`. It needs `lib/pulse_engine.mjs`, `lib/pulse_engine.wasm`, and `share/licenses/cudaq-pulse-c/` from the CMake install. Use `--notices` if the notices were saved separately. For the browser release, `release.json` records engine checksums and paths to the engine, npm, and font notices under `licenses/`. Set `CHROME_BIN` if Chrome is installed outside its standard macOS or Linux location.

Pass the electronics install prefix to `--electronics-install` to include `engine/pulse_electronics.wasm`. Staging verifies the module against its build manifest and the pinned SDK source, then records the manifest in `release.json`. The separate engine source manifest is `engine/electronics-source.json`. The Rust standard-library and Cargo dependency notices are under `licenses/pulse-electronics/`.

The packaged smoke test opens a shared 153-point Rabi chevron in a fresh Chrome profile, changes the drive from 32 ns to 40 ns in the source editor, saves, compiles, and runs it. It compares every population and the SHA-256 of every complete scheduled Pulse MLIR artifact against `native-edited-chevron.json`, captured from the native C ABI at the same pinned Pulse revision. The static server supplies the packaged files and the smoke test rejects host API requests. It also verifies persistence after a reload, **Ideal storage oscillator · Number and Parity**, seeded classical feedback, adaptive delays, compile-only transport, a calibrated Pulse Builder graph, Device setup, and simulated detector examples for all three QPU families.

To regenerate the fixture after changing the starter or the Pulse pin, build the pinned Pulse source as a native C library and run:

```sh
python3 tools/pages/make-native-chevron-fixture.py \
  --library /absolute/path/to/libcudaq_pulse_c.so \
  --pulse-revision c73f26a78189ca23f666441edecb620a77d4a4fd
```

Open a starter or import a workspace in the browser to compile Pulse MLIR and visual programs and simulate them locally. The CPU engine supports ideal level-resolving readout, exact and seeded sampled branches, bounded classical handlers, explicit exchange and ZZ interactions, sampled flux, two-photon terms, and single-carrier Number and Parity expectations. Each starter includes editable Python and Rust examples in Compiler Explorer. Use the local Lab for full Python and Rust SDK execution and hardware adapters. Use **Download browser experiment** or **Download browser point** to transfer supported runs or compiled points from local Run history.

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

Add `--python-runtime "$PULSE_RELEASE_WORK/browser-python"` when invoking `stage-browser-lab.py` or `package-browser-lab.py`. The additional assets are about 15 MiB uncompressed. The static site loads Python when it compiles a Python example or you choose **Run Python script**. `release.json` records the SDK revision and runtime checksums. License files are under `licenses/browser-python/`.

In Compiler Explorer, open a Python kernel under **Examples** or select a workspace `.py` file. **Compile** captures the current editor draft through CPython and the pinned SDK's bytecode tracer, then shows scheduled Pulse MLIR in Output. **Open Python experiment** opens the captured kernel for simulation. The built-in single carrier has a 2 GHz clock and a 5 GHz default drive tone. Parameters remain symbolic in the MLIR, so the captured experiment can bind new values or sweep them.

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

In the Transmons workspace, **Run Pulse MLIR from Python** under **Examples** opens a script that reads `routines/chevron.mlir`, compiles one point, and runs a three-point amplitude sweep. **Run Python script** executes the current editor draft with top-level `await`. Import `read_text`, `compile_mlir`, `simulate_mlir`, and `read_artifact` from `pulse_lab` to work with saved workspace files and the existing browser compiler and CPU simulator. The script receives the regular run record and can read its artifacts by name. **Inspect Python compile** and **Inspect Python simulation** open those same records in Run. Each record captures the exact Python draft and its Pulse MLIR input. Run scripts you trust.

Use `await compile_experiment(path, point=1)` or `await simulate_experiment(path)` to use a saved `.lab.json` experiment directly. The saved visual graph or Pulse MLIR, device, and sweep settings drive the normal Lab run. Pass `revision=` to require a specific saved recipe revision. Use `await read_point(run["id"], point=1)` to analyze a result from the script's run. The run captures the Python script alongside those experiment inputs.

Use the local Lab toolchain for native SDK execution and hardware.

In **Examples**, **Independent drive on two transmons** uses a saved `cudaq-pulse.system/1` device profile. **Python settings → Python device profile** also accepts an existing workspace system profile with one to four independent transmons. Set the program clock, physical carrier frequencies, positive drive scales, and a layout listing each physical carrier in parameter order. The example has a 2.5 GHz clock, physical frequencies of 4.8 and 5.3 GHz, and a layout of `[1, 0]`. Its first qudit parameter drives physical carrier 1. Annotate each leading parameter as `pulse.Qudit` and assign and drive its own line. The experiment preserves the selected profile, and Run shows all basis populations with the all-excited state as the default scalar metric.

To reuse a calibration, save a Python file containing numeric literal assignments such as `GAIN = 1.25`. After the SDK import and before the kernel, use `from calibrations.current import GAIN` to load `calibrations/current.py`. The Lab looks beside the kernel first and then at the workspace root. **Compile** uses the kernel draft and each module's saved revision. The generated Pulse MLIR includes the path and SHA-256 of each imported revision. Imported values are fixed at capture. Edit and save the module and capture again to change them. Put values you plan to sweep in the kernel signature.

**Waveform envelopes** includes one kernel with DRAG, cosine, Gaussian-square, tanh ramp, a complex derivative envelope, and literal samples. Use explicit constructor arguments in program cycles. Assign envelopes to names outside loops and combine equal-duration waveforms with `+`, `-` or `*`. A waveform can be multiplied or divided by a scalar. Use `derivative(waveform)` on analytic envelopes, including an expression such as `envelope + 1j * beta * derivative(envelope)`. The controller preview records real and imaginary samples at the program clock. Use `custom_samples([...])` with up to 252 real literals at that clock. To sweep the gain of a sampled shape, scale the whole waveform with a declared parameter.

**Synchronized drive on two transmons** uses the same device profile. Use a literal number of cycles or a clock-aligned time such as `4.8 * pulse.ns` for drive and wait durations. Use `sync(left_port, right_port)` to align multiple declared lines after pulses of different lengths. Call `set_phase` or `set_frequency` on a drive line's default tone to replace its value, and `shift_phase` or `shift_frequency` to add an offset. All four operations accept sweep parameters. Run shows the synchronized timing and the resulting frequency and phase in the controller artifact.

**Flux tuning on a transmon pair** uses a two-transmon system with static exchange and an SDK frequency table for a physical flux line. The kernel uses `get_coupling_line(tuned)` for the calibrated carrier and a `float` parameter for the square waveform's duration in program cycles. The recorder preserves the selected layout and line timing. Sweep the duration from 1 to 4,096 cycles and inspect the recorded populations and density matrix in Run. This profile uses one controller on the program clock and the CPU simulator. Driven pair couplers and controller export for coupling lines require other tooling.

This device path supports two-level transmons with physical indices starting at zero, the default control system, and zero relaxation and dephasing. It uses the supplied clock, independent drive frequencies, and amplitude scales. Use the native toolchain for coupled carriers, custom controllers and calibration definitions.

**Terminal readout**, **Terminal probe**, and **Active reset from readout** are available under **Examples**. A measurement kernel allocates its drive and readout lines at the start with `get_drive_line(q)` and `get_readout_line(q)`. Use top-level `sync(drive_line, readout_line)` to align preparation and readout. Call `readout(readout_line, square(cycles, amplitude))`, or assign one `probe(readout_line, square(cycles, amplitude))` and end with `acquire(probe_pulse, offset, square(window_cycles, weight))`. The integration window uses a nonnegative integer offset and a literal square weight and fits within the probe pulse. You can supply two discriminator rows of three real literals as an optional fourth argument.

Use a dispersive readout with an explicit resonator frequency and zero depletion for each measured carrier. Run records exact outcome probabilities with the native SDK's ideal level-readout convention. Probe captures retain the integration weights and discriminator in Pulse MLIR and show the acquisition window in Run. For an active reset, assign the readout result, sync the two lines, and end the kernel with `if measured:` around one square drive. Use `if not measured:` to drive on the ground-state outcome. To drive on both outcomes, add a single square drive in an `else` arm. Open `routines/browser-python-two-arm-feedback.py` from the staged examples to inspect the two condition paths and their probabilities. Use the local Lab for additional feedback constructs, modeled readout errors, or analog I/Q simulation.

The staged `routines/browser-python-joint-readout-feedback.py` kernel aligns two independent readouts on the same clock and applies a correction on one carrier based on the other carrier's result. Each readout keeps its physical carrier, frequency, and window in Run. The joint readout artifact shows the probability of each ordered outcome, and a shot run retains the outcome bits in that same measurement order.

The staged inverted-reply kernel declares one classical bit inverter with `@pulse.classical(max_latency_ns=0)`, a `pulse.Bits` argument, a `bool` return annotation, and the exact body `return not bit[0]`. After syncing, submit the single measured bit with `answer = invert.submit([measured]).result()` and condition the final square drive on `if answer:`. The SDK's actual specialized callable is compiled into MLIR. The portable recipe registers that callable with the existing `not_bit` simulator handler, and Run records the submitted bit, returned bit, and call time.

The staged retained reset kernels use `@pulse.kernel(schedule="asap", unroll_threshold=0)` and one top-level `for _ in range(count)` after the line assignments. Each round prepares the carrier, reads out or acquires one probe window, syncs both lines, conditionally applies one square drive, and syncs again. Use a literal count from two to six for exact ideal branches. Scheduled Pulse MLIR retains the loop and branch. Readout captures include a structured controller loop, and probe captures show the retained acquisition-window count and per-round shift in Run.

Add `--require-python` to the packaged smoke command for an opt-in build. Chrome edits and captures the square, Gaussian Ramsey, two-carrier, readout, probe, conditioned-drive, inverted-reply, retained-reset, and symbolic calibration drafts in Monaco. It compares timing, branch polarity, and outcomes with the native references and verifies source, profile, and calibration module digests. It exercises a calibrated Ramsey grid with fixed and swept parameters, then stages a missing calibration module and matches the 16 basis populations of a four-carrier drive sweep. The smoke also checks that interpreter assets load only after the explicit compile. The default-build smoke verifies that the runtime, capture code, and Python actions are absent.

## Include the optional browser Rust compiler

Pass `--rust-runtime /path/to/prepared-runtime` to `stage-browser-lab.py` or `package-browser-lab.py` to add **Rust source** to Compiler Explorer. Open the editable recorder example or select a `.rs` file and target JSON, then choose **Build and import**. The selected source uses the active editor draft when it is open. For a standalone source file, the Lab stages saved `.rs` files in the same folder and its subdirectories.

Open either Rust routine in Transmons, Neutral Atoms, or Cat Qubits and choose **Rust source → Build and import**. The Lab calls the starter's `lab_kernel` and imports the calibration axes and simulator settings with the captured MLIR. The sweep evolves one carrier, while Device displays the complete saved system. The run retains the Rust source, target JSON, and device inventory revisions.

With a saved `Cargo.toml`, select the library source or a module in its package. The nearest manifest selects the package name, edition, and library entry (`src/lib.rs` by default, or `[lib].path`). The Lab stages UTF-8 package files and preserves their relative paths for `mod`, `include!`, `include_str!`, and `include_bytes!`. It provides `CARGO_MANIFEST_DIR`, `CARGO_MANIFEST_PATH`, `CARGO_PKG_NAME`, and `CARGO_PKG_VERSION` and its components at compile time. The chosen saved target is available as `target.json` at the package root. Other files use their saved revisions. A build accepts up to 32 source and data files, up to 1 MiB per input, and up to 4 MiB before the target.

The Lab compiles with rustc in a network-disabled Linux guest. It accepts the bundled `cudaq-pulse` and `serde_json` packages and up to eight saved workspace libraries, including the recorder. Use Cargo path dependencies to link sibling or nested crates. `package = "library-name"` sets the package for a renamed dependency. Each crate uses its own manifest, library name, edition, and saved assets. The same file and size limits apply across the graph. Use local Cargo for registry or Git dependencies, build scripts, and custom features. Generated Pulse MLIR records the SHA-256 of the draft, every saved package input, and the target. The first build downloads the toolchain from the same site. The worker can reuse that guest during the Compiler Explorer session.

The guest includes Rust 1.101.0, the pinned CUDA-Q Pulse Rust SDK and its procedural macros, `serde_json`, and the `wasm32-unknown-unknown` standard library. For custom recorders, use the [Rust recorder contract](rust-recorder.md#recorder-contract). Compile requires a secure browser context such as HTTPS or `http://localhost` and enough memory for the 1 GiB emulated guest.

To prepare a runtime, start with the [recorder build crate](rust-recorder.md#build-with-cargo). Apply `cudaq-pulse-electronics-wasm.patch` to the SDK checkout at `e7914ef0f00f59905473a3ab37752ac662b3abff`. Use the Linux i686 Rust 1.101.0 toolchain with the matching Wasm target and an offline cache corresponding to `rust-recorder/Cargo.lock`. The lockfile records the registry archive checksums. Rust loads the Linux i686 `.so` procedural macros while compiling the user's source. Build the dependency closure with object code so each browser compile only needs to compile the recorder and link it against precompiled objects.

```sh
CUDAQ_PULSE_SYS_NO_LINK=1 cargo +1.101.0-i686-unknown-linux-gnu --config 'profile.release.lto="off"' rustc \
  --offline --locked --release --target wasm32-unknown-unknown -- \
  -C link-arg=--max-memory=67108864
mkdir -p linked-deps/host linked-deps/wasm
cp target/release/build/*/*/out/*.so linked-deps/host/
cp target/wasm32-unknown-unknown/release/build/*/*/out/*.rlib linked-deps/wasm/
tar -cf recorder-dependencies.tar -C linked-deps .
```

If the closure was built with the recorder crate's default LTO profile, prelink its Wasm bitcode with `rust-lld` from Rust 1.101.0 and `llvm-ar` from the Emscripten SDK 4.0.21. The preparer accepts either closure. Prelinking keeps the original Rust crate metadata and i686 procedural macros.

```sh
python3 tools/pages/prelink-browser-rust-dependencies.py \
  --dependencies recorder-dependencies.tar \
  --rust-lld /path/to/rust-1.101.0/rust-lld \
  --llvm-ar /path/to/emsdk/upstream/bin/llvm-ar \
  --output recorder-dependencies-with-objects.tar
```

`prepare-browser-rust.py` combines the closure with the pinned v86 0.5.530 npm archive, BIOS binaries, Buildroot image, and Rust compiler and target archives listed in its `INPUTS`. Provide a `guest-runtime.tar` rooted at the extracted Debian i386 `libc6`, `libgcc-s1`, and `zlib1g` packages. The program copies the required libraries under `lib/i386-linux-gnu/`. Supply the vendor and guest licenses, source provenance, and Cargo lockfile in the notices directory.

```sh
python3 tools/pages/prepare-browser-rust.py \
  --inputs /path/to/pinned-inputs \
  --dependencies /path/to/recorder-dependencies.tar \
  --notices /path/to/runtime-notices \
  --output "$PULSE_RELEASE_WORK/browser-rust"
```

The release records `rust_source_compiler` in `release.json`. The opt-in runtime assets are served under `rust-runtime/`, and that directory's manifest records asset and license hashes. Serve the optional build over a host that can deliver its large runtime archive as a regular same-origin file.

The branch workflow builds the Rust dependency closure in a pinned Debian i386 container using `build-browser-rust.sh`. The script verifies the distribution archives, vendors the locked Cargo dependencies, compiles Wasm objects and i686 procedural macros, and packages their notices with the browser compiler. It takes a fresh build directory and the same local SDK repository used by the Wasm engine. The GitHub artifact includes its installed runtime, and the Chrome gate edits an unsaved Rust draft, verifies both input digests, and simulates the imported experiment.

Pass `--require-rust-source` to `smoke-browser-lab.mjs` to verify the archive and capture an unsaved Monaco draft in Chrome. The smoke compares the recorded source and target SHA-256 digests, verifies the saved source is intact, and checks the simulated pulse schedule and population. The browser runs the toolchain in the guest, so this check runs on a normal Chrome host without system i686 libraries.

## Serve a temporary standalone site

Use the installed engine and control electronics modules above to build for the root of a temporary HTTPS hostname.

```sh
python3 tools/package-browser-lab.py \
  --engine "$PULSE_RELEASE_WORK/engine/install/lib" \
  --electronics "$PULSE_RELEASE_WORK/electronics/install/lib" \
  --output "$PULSE_RELEASE_WORK/standalone" \
  --base / --require-provenance
```

Upload the output directory as a static site. The host must serve `.wasm` as `application/wasm` and the `.mjs` files as JavaScript. Cloudflare Pages Direct Upload can assign a `pages.dev` subdomain. For a custom domain, attach a domain you control to that Pages project. [Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/) · [Custom domains](https://developers.cloudflare.com/pages/configuration/custom-domains/)

## Opt in to serving a verified Lab build with the docs

The optional integration draft targets the docs workflow at main revision `2208e06da3904cef9be2690ef1946e89eead06c9`. Verify it in a disposable checkout of that revision.

```sh
git apply --check /absolute/path/to/docs-pages-integration.patch
git apply /absolute/path/to/docs-pages-integration.patch
```

After approval of the workflow change and the Lab artifact for publication, set the repository Actions variable `PULSE_LAB_PREVIEW_RUN_ID` to the numeric ID of a successful `pulse-lab-preview.yml` push run from the `pulse-lab-preview` branch. Use the number after `/actions/runs/` on the run URL. A push to main or a manual docs run on main can then include that exact Lab build. The docs workflow is the sole Pages deployer. The patch adds a fetch step and verification helper, and the Lab source stays on the preview branch.

The docs workflow verifies the selected run, the GitHub ZIP digest, the Lab-only layout, and the packaged Wasm checksums and source manifest. Choose an artifact that includes `engine/engine-source.json`. The workflow stages a verified site at `build/docs/docs/html/pulse-lab` before the regular Pages upload. Unset the variable to disable the import. An unavailable, expired, or invalid artifact leaves the next eligible Pages deployment with the regular docs content and a warning in the build log. Because Actions artifacts follow the repository's retention setting, point the variable at another approved run before the current artifact expires.

## Verification status

The browser runtime patch was built with LLVM/MLIR 22.1.8 and Emscripten 4.0.21 on macOS arm64 and passed the C ABI smoke. Active-reset and retained-readout feedback matched native branch results. Number and Parity fixtures agreed with the native, Python, and Rust references within `8e-14`. Chrome verified local source editing, simulation, persistence, share-link import, and simulated QEC round selection.

The branch workflow uploads the downloadable **pulse-lab-preview** Lab-only ZIP after it passes the packaged Chrome checks. [Branch builds](https://github.com/NVIDIA/cudaq-pulse/actions/workflows/pulse-lab-preview.yml?query=branch%3Apulse-lab-preview)
