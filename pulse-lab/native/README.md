# Pulse Lab native adapters

Pulse Lab starts these workers as separate processes. A worker reads one JSON request from stdin and writes one JSON response to stdout. The workspace service prepares a source snapshot and a run artifact directory before it launches the worker. The worker does not execute on a physical controller.

## Pulse MLIR and packed input

The default `mlir`, `packed`, and `native` routine kinds use `worker.py`, which loads the selected CUDA-Q Pulse C library directly. Configure `environment.capi_library` or `CUDAQ_PULSE_CAPI_LIBRARY` with the absolute library path. The adapter accepts public ABI 0.33 through 0.59. Imported spectra require ABI 0.59. The loaded library checks MLIR dialects and rejects incompatible bytecode or packed schema. Use assembly for portable fixtures and preserve the bytecode and runtime build stamp with runs.

Attach an exported system or target profile and set `use_target_profile` to carry
the selected physical carriers' energies, adjacent drive elements, and supported
scalar model settings into CPU simulation. Run models with explicit operator
couplings, drift, or level-specific decay through the native Python adapter.
From a compatible completed run, **Download browser experiment** or
**Download browser point** includes the resolved simulation settings. Replaying
imported spectra needs a browser engine that advertises `cpu_qudit_spectra`.

For MLIR, name the desired function in `routine.entry` and the numeric inputs in the module's `pulse.param_names`. The default worker binds named `f64` and `i64` scalars, places runtime qudits, specializes each point, schedules it, and checks the native program limits. Configure hardware-independent target facts in `routine.options`: `clock_ghz`, `carriers`, `drive_frequencies_hz`, `readout_frequencies_hz`, and optional native scheduler and CPU simulation settings. Numeric bindings are in Hz and nanoseconds where the name includes those units. Set `concrete: true` when importing an already scheduled physical program, such as a Pulse Lab `schedule.mlirbc` artifact, and use an empty parameter object. Retained waveform inputs use the language frontend workers.

A packed JSON source carries a recording in the shared native format. It includes `schema_major`, `schema_minor`, `parameter_names`, `parameter_types`, and `words`. Optional fields are `name` and `slot_count`. Serialize 64-bit words as decimal strings when the file passes through JavaScript to preserve every bit. The adapter checks parameter names, passes the recording to `cqp_module_build_packed`, binds parameters, and specializes and schedules the result. Callee definition resolution and rich target descriptions belong in the frontend that produced the recording. The `native` kind selects packed input for `.json` files and MLIR for other sources.

The simulation adapter reports the configured basis-state `population_level` and the final density diagonal. On a C ABI with the measurement walker, it evolves an exact ensemble of ideal, level-resolving readouts and follows their conditional pulse operations. Set `modes` to the physical carriers in register order and `level_counts` to the counts indexed by physical carrier. Readout windows and branch probabilities are recorded. Shots per point above one also record sampled outcomes, with optional `seed` for repeatability. The native path supports up to 81 register levels and limits ensemble size and the sampled shot table. Recent libraries also support exact single-carrier Number and Parity checkpoints and deterministic scalar `identity` and `not_bit` replies on bounded classical feedback paths. The run records the input and answer for each call and reports the longest realized duration across its branches. Custom callback code, IQ, and modeled readout assignment use a language worker. Schedules carry operations, timing in cycles and ns, channel IDs, and retained loop and call ranges exposed by the event walker. Source jumps for unique input operations are hints.

Compiler Explorer's **Save MLIR source** copies the captured Scheduled MLIR into the project. Register the new file as a **Pulse MLIR** experiment with **Concrete scheduled input** enabled and configure its simulation register.

## Recorded readout IQ

Set `routine.options.simulation.iq` to `true` in a Python experiment using the local CPU simulator. Set **Shots per point** to the number of samples. The worker accepts up to 32,768 shot and measurement combinations per point. Set `routine.options.simulation.seed` for a reproducible run. The SDK uses the configured system's dispersive readout model and simulation options.

Select a run point in **Run** and inspect **IQ samples**. Use **Measurement** to choose a readout window and inspect counts by reported level. The `pulse-lab.readout-iq/1` download lists measurement coordinates followed by shot rows. Each cell is `[I, Q, reported_level]` or `null` for a skipped measurement. These samples come from the simulator's modeled readout. Controller waveform I/Q is available separately from the controller program.

Run `python3 -m tests.check_readout_iq --profile /path/to/pulse-lab.json` to verify conditional readout, calibrated integration, seeded repeatability, and shot alignment.

## Rabi reference

`rabi.mlir` describes a Surface-17 D1 drive with a 32 ns Gaussian, 8 ns sigma, and a 2 GHz clock. The three-level model uses these options.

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

Sweep amplitudes 0 to 0.32 in steps of 0.02 and detunings −20 MHz to +20 MHz in steps of 5 MHz. The `amplitude = 0.16`, `detuning_hz = 0` point gives `P(1) = 0.9728894835546423`. The worker reports progress as completed points when the runtime supplies `progress_path`.
