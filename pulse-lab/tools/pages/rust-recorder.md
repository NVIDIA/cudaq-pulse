# Precompiled Rust recorders

The browser can execute a locally built Rust recorder and import its captured Pulse MLIR as an experiment. Compile the recorder with the pinned Rust SDK and use **Import Rust recorder** from the browser workspace's command palette. Set a recording duration, import the experiment, then use the normal Run and Compiler views to bind parameters and inspect or reproduce results.

## Build in the local Lab

Choose **Compiler Explorer → Rust recorder → Open editable recorder example**. The Lab adds the source and target to the current workspace and opens the source. It preserves files already at those paths. Edit and save the files, then reopen **Rust recorder** to build the selected source and target.

Use **Open workspace profile** to register the local toolchain in `pulse-lab.json` under `environment.rust_recorder`. Supply paths to the Rust and Cargo 1.101.0 executables, a populated local Cargo cache, and a local CUDA-Q Pulse Git repository containing the commit pinned in [build-browser-engine.sh](build-browser-engine.sh). Register `sysroot` if the `wasm32-unknown-unknown` target lives in a separate sysroot.

```json
{
  "cargo": "/local/rust-toolchain/bin/cargo",
  "rustc": "/local/rust-toolchain/bin/rustc",
  "cargo_home": "/local/cargo-cache",
  "sdk_repository": "/local/cudaq-pulse"
}
```

**Build recorder** compiles the saved revisions with offline Cargo and the checked [dependency lockfile](rust-recorder/Cargo.lock). Download the `.wasm` to import it into the browser Lab. The optional ZIP contains the same Wasm, exact source and target, build instructions, SDK and toolchain provenance, checksums, and dependency notices. Build trusted workspace source with the local toolchain. The static Lab runs the resulting recorder in its local Wasm worker.

## Build with Cargo

Use the pinned SDK revision and Rust 1.101.0 with the `wasm32-unknown-unknown` target. Apply [the Wasm portability patch](cudaq-pulse-electronics-wasm.patch) to a disposable SDK checkout. Copy [Cargo.toml](rust-recorder/Cargo.toml) and [Cargo.lock](rust-recorder/Cargo.lock) into a new crate beside `cudaq-pulse`. Copy [rust-browser-recorder.rs](../../examples/rust-browser-recorder.rs) to `src/lib.rs` and [chevron-target.json](../../browser-starter/devices/chevron-target.json) to `target.json` beside the manifest.

```sh
rustup toolchain install 1.101.0 --profile minimal --target wasm32-unknown-unknown
CUDAQ_PULSE_SYS_NO_LINK=1 cargo +1.101.0 rustc --locked --release --target wasm32-unknown-unknown -- \
  -C link-arg=--max-memory=67108864
```

Import the resulting `.wasm` file from `target/wasm32-unknown-unknown/release/`. The example places two runtime qudit slots on carriers 0 and 1. Sweep the first drive's `amplitude` as a float and the second drive's `width_cycles` as an integer. To use a parameter as a sweep axis, replace its fixed value with that axis in the experiment editor. The population metric selects the joint basis state `|11⟩`.

## Recorder contract

The module has no imports and exports `memory` and `record_pulse(i32) -> i64`. The numeric input is the requested recording duration in cycles. The return value packs the UTF-8 response address into the high 32 bits and its length into the low 32 bits. The response contains either `{"result": ...}` with the fields in the example or `{"error": "…"}`. Packed words are signed i64 values written as decimal strings.

Use packed schema 1.1. Version 2 (`cudaq-pulse.lab.rust-recorder/2`) accepts one to six carrier settings in physical ID order starting at 0. Each `carriers` row supplies `frequency_hz`, `drive_scale_rad_per_ns`, `level_count`, and an optional `readout_frequency_hz`. The product of the level counts must be at most 81. `population_index` selects an index in the combined basis and defaults to 1. All populations remain available in the run point.

- For physical carriers, set `qudit_count` to the carrier count and `slot_count` to 0. Parameters can be `f64`.
- For runtime qudit slots, set `qudit_count` to 0 and `slot_count` to the carrier count. The browser places slot `i` on carrier `i`. Parameters can be `f64` or `i64`. Use JavaScript-safe integers for `i64` defaults and integer sweep values.

Use up to 32 distinct parameter names with aligned `parameter_types` and `parameter_defaults` arrays. Version 1 recorders still use their original single physical carrier, scalar frequency and drive settings, and `f64` parameters.

Recorder files are capped at 1 MiB, Wasm memory at 64 MiB, and the capture worker at 20 seconds. Run snapshots retain the imported Pulse MLIR, the recorded settings, and the usual simulation artifacts. The MLIR records the recorder file's SHA-256 and the supplied recording duration.
