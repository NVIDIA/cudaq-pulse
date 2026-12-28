# Rebuild the Rust recorder

`pulse-recorder.wasm` is ready for **Import Rust recorder** in the browser Lab's command palette. `recorder-source.json` records the original workspace revisions, compiler versions, pinned SDK commit, and hashes. The SHA-256 shown in the browser's imported Pulse MLIR matches `wasm_sha256`.

To rebuild, place an SDK checkout named `cudaq-pulse` beside the `recorder` directory. Check out the Rust SDK commit recorded in the `core_revision` field of `recorder-source.json` and apply `sdk-portability.patch` to that checkout. Use the recorded Rust toolchain with the `wasm32-unknown-unknown` target and a local Cargo cache containing the packages in `recorder/Cargo.lock`.

From the directory containing this README, point `CARGO_HOME`, `RUSTC`, and the `cargo` command at those registered tools. With the normal Rust toolchain sysroot installed, run:

```sh
chmod +x recorder/rustc-wrapper.py
export PULSE_RECORDER_BUILD="$PWD"
export RUSTC_WRAPPER="$PWD/recorder/rustc-wrapper.py"
export CUDAQ_PULSE_SYS_NO_LINK=1
cargo rustc --offline --locked --release --target wasm32-unknown-unknown \
  --manifest-path recorder/Cargo.toml -- -C link-arg=--max-memory=67108864
```

If the wasm32 target lives in a separate sysroot, set `PULSE_RECORDER_SYSROOT` to its absolute path before building. Compare the resulting `recorder/target/wasm32-unknown-unknown/release/pulse_lab_browser_recorder.wasm` with the recorded digest. The archive includes the SDK and compiled dependency notices.
