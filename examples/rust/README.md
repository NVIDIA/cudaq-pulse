<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA-Q Pulse Rust examples

Set up the Rust frontend and its native library using
[Getting Started](https://nvidia.github.io/cudaq-pulse/getting_started.html?lang=rust).
Run the examples from the repository root.

```bash
cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-examples \
    --example 02_two_qubit_cross_resonance
```

| Example | What it shows |
| --- | --- |
| [`02_two_qubit_cross_resonance`](02_two_qubit_cross_resonance.rs) | Echoed cross-resonance with a shared tone |
| [`04_hahn_echo`](04_hahn_echo.rs) | Hahn and CPMG echo durations |
| [`05_waveform_gallery`](05_waveform_gallery.rs) | Waveform constructors, algebra and derivative samples |
| [`06_phase_frequency_control`](06_phase_frequency_control.rs) | Absolute and relative phase and frequency changes |
| [`07_multi_qubit_sync`](07_multi_qubit_sync.rs) | Parallel drives, parameter binding and sync barriers |
| [`09_compilation_pipeline`](09_compilation_pipeline.rs) | Passes, scheduling and lowering to LLVM |
| [`13_dynamical_decoupling`](13_dynamical_decoupling.rs) | XY4, Uhrig, CPMG and Knill refocusing |
| [`17_ghz_state_prep`](17_ghz_state_prep.rs) | Cross-resonance and counted gate loops |
| [`transmon_surface17_rabi`](transmon/transmon_surface17_rabi.rs) | Published D5 calibration and operator lowering |

Each example checks its timing or operator count against the Python program.
Run the full suite with Cargo.

```bash
cargo test --manifest-path rust/Cargo.toml -p cudaq-pulse-examples --examples
```
