# Pulse Lab native adapters

Pulse Lab starts these workers as separate processes. A worker reads one JSON request from stdin and writes one JSON response to stdout. The workspace service prepares a source snapshot and a run artifact directory before it launches the worker. The worker does not execute on a physical controller.

## Pulse MLIR and packed input

The default `mlir`, `packed`, and `native` routine kinds use `worker.py`, which loads the selected CUDA-Q Pulse C library directly. Configure `environment.capi_library` or `CUDAQ_PULSE_CAPI_LIBRARY` with the absolute library path. The adapter accepts public ABI 0.33 through 0.58. The loaded library checks MLIR dialects and rejects incompatible bytecode or packed schema. Use assembly for portable fixtures and preserve the bytecode and runtime build stamp with runs.

For MLIR, name the desired function in `routine.entry` and the numeric inputs in the module's `pulse.param_names`. The default worker binds named `f64` and `i64` scalars, places runtime qudits, specializes each point, schedules it, and checks the native program limits. Configure hardware-independent target facts in `routine.options`: `clock_ghz`, `carriers`, `drive_frequencies_hz`, `readout_frequencies_hz`, and optional native scheduler and CPU simulation settings. Numeric bindings are in Hz and nanoseconds where the name includes those units. Set `concrete: true` when importing an already scheduled physical program, such as a Pulse Lab `schedule.mlirbc` artifact, and use an empty parameter object. Retained waveform inputs use the language frontend workers.

A packed JSON source carries a recording in the shared native format. It includes `schema_major`, `schema_minor`, `parameter_names`, `parameter_types`, and `words`. Optional fields are `name` and `slot_count`. Serialize 64-bit words as decimal strings when the file passes through JavaScript to preserve every bit. The adapter checks parameter names, passes the recording to `cqp_module_build_packed`, binds parameters, and specializes and schedules the result. Callee definition resolution and rich target descriptions belong in the frontend that produced the recording. The `native` kind selects packed input for `.json` files and MLIR for other sources.

The simulation adapter reports the configured basis-state `population_level` and the final density diagonal. On a C ABI with the measurement walker, it evolves an exact ensemble of ideal, level-resolving readouts and follows their conditional pulse operations. Set `modes` to the physical carriers in register order and `level_counts` to the counts indexed by physical carrier. Readout windows and branch probabilities are recorded. Shots per point above one also record sampled outcomes, with optional `seed` for repeatability. The native path supports up to 81 register levels and limits ensemble size and the sampled shot table. Recent libraries also support exact single-carrier Number and Parity checkpoints and deterministic scalar `identity` and `not_bit` replies on bounded classical feedback paths. The run records the input and answer for each call and reports the longest realized duration across its branches. Custom callback code, IQ, and modeled readout assignment use a language worker. Schedules carry operations, timing in cycles and ns, channel IDs, and retained loop and call ranges exposed by the event walker. Source jumps for unique input operations are hints.

Compiler Explorer's **Save MLIR source** copies the captured Scheduled MLIR into the project. Register the new file as a **Pulse MLIR** experiment with **Concrete scheduled input** enabled and configure its simulation register. The acceptance check `python3 -m tests.check_native_feedback --profile /path/to/pulse-lab.json` compares that native path with the Rust active-reset run using the same compiled program.

## A Rust kernel in a project

Register an ordinary Rust source file with `kind: "rust"`. Its public entry accepts a `&cudaq_pulse::Target` and returns a `Result<cudaq_pulse::Kernel<'_>, E>` where `E` implements the standard Rust error trait. The entry can call the user's own `#[kernel]` functions or use the builder API. `routine.options.target_json` points to a project-relative CUDA-Q Pulse target document. `routine.options.runtime_carriers` supplies the carrier order for kernels with runtime qudit parameters.

Set `environment.rust_crate` to the selected `cudaq-pulse` Cargo package directory. The crate and library must be compatible. When Rust needs its own C library, set `environment.rust_capi_library` to its absolute path in Project environment or pass `--rust-capi` to `pulselab example` or `pulselab init`. Rust otherwise uses the workspace's C library. Optionally set `environment.cargo`, `cargo_home`, `cargo_target_dir`, and `rustup_toolchain` to use the project's toolchain and cache. Cargo runs offline by default. Set `environment.offline: false` only when the developer's environment should resolve missing packages. Existing multi-crate project binaries and Rust dependencies can be kept in their own Cargo project and registered as a command worker implementing the same JSON protocol.

The stock Rust worker generates a harness in a temporary Cargo project and loads the captured Rust file as a module. It records and compiles once through the Rust frontend, lowers each point, and simulates the resulting Rust program. It captures traced generic Pulse MLIR, each concrete schedule, scheduled MLIR and bytecode, and controller JSON when the exporter supports that program. Set `routine.options.packed_schema` to the selected crate's `[major, minor]` packed schema tuple to also retain the raw recording for simple kernels. This recording needs compatible target options when imported. The worker forwards the project's logs to stderr and includes Cargo diagnostics in a failed response.

Rust source generated for calibrated named readout uses `serde_json` to resolve each line's transition from its target. Pulse Lab provides this dependency in its Rust toolchains. Add it to the manifest when moving that source to a separate Cargo project.

## Recorded readout IQ

Set `routine.options.simulation.iq` to `true` in a Python or Rust experiment using the local CPU simulator. Set **Shots per point** to the number of samples. The worker accepts up to 32,768 shot and measurement combinations per point. Set `routine.options.simulation.seed` for a reproducible run. A supported Python SDK uses the configured system's dispersive readout model and simulation options.

The Rust worker uses a captured `system_file` and a crate with `SimOptions::iq` and `SimulationResult::iq`. Each dispersive readout in the simulation register needs explicit `dispersive_shift_hz`, `linewidth_hz`, and `photons_at_unit_amplitude`. This path uses ideal level assignment and supports the configured dispersive receiver frequency, phase, delay, loss, and efficiency. It requires a system without an electronics composition or an amplifier chain. For an acquisition with custom weights, omit the carrier's readout calibration `integration_ns` so the window comes from its weights. For ordinary readouts, the receiver uses `integration_ns` when supplied.

Select a run point in **Run** and inspect **IQ samples**. Use **Measurement** to choose a readout window and inspect counts by reported level. The `pulse-lab.readout-iq/1` download lists measurement coordinates followed by shot rows. Each cell is `[I, Q, reported_level]` or `null` for a skipped measurement. These samples come from the simulator's modeled readout. Controller waveform I/Q is available separately from the controller program.

Run `python3 -m tests.check_readout_iq --profile /path/to/pulse-lab.json` to verify both SDK paths, including conditional readout, calibrated integration, seeded repeatability, and shot alignment.

## Rabi reference

`rabi.mlir` and `rust-example/chevron.rs` describe the same Surface-17 D1 drive, a 32 ns Gaussian with 8 ns sigma on a 2 GHz clock. `rust-example/target.json` is the CUDA-Q Pulse Surface-17 tutorial target. For a three-level model, the example options are:

```json
{
  "clock_ghz": 2,
  "carriers": [0],
  "modes": [0],
  "level_counts": [3],
  "drive_frequencies_hz": [3884968867.2938495],
  "anharmonicity_hz": [-183995398.73549747],
  "t1_ns": [29100],
  "t2_ns": [35000],
  "thermal_populations": [0.021],
  "dt_ns": 0.025
}
```

For the Rust routine, add `"target_json": "rust-example/target.json"` when the worker project root is this directory. Sweep amplitudes 0 to 0.32 in steps of 0.02 and detunings −20 MHz to +20 MHz in steps of 5 MHz. The `amplitude = 0.16`, `detuning_hz = 0` point gives `P(1) = 0.9728894835546423`. Across all 153 ordered points, the direct C worker and Rust worker agreed to within `3.4e-16` on the tested ABI, and both emitted the 32 ns drive. The workers report progress as completed points when the runtime supplies `progress_path`.

`rust-example/active_reset.rs` uses the same target and a measurement-conditioned drive. Set `points: [{}]` for an exact ensemble or supply `shots` to include shot records. Use `population_level: 0` to report ground-state population after reset. Runs retain a measurement and branch summary plus a separate shot-record artifact when sampling was requested. Point results report full counts and include the first 64 branches and shot records for inspection.
