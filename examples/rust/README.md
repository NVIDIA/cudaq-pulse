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
| [`10_scheduling_comparison`](10_scheduling_comparison.rs) | Compare the ASAP, ALAP and two-lane RCP scheduling policies |
| [`12_error_detection`](12_error_detection.rs) | Invalid pulses, loop periods and controller duration limits |
| [`13_dynamical_decoupling`](13_dynamical_decoupling.rs) | XY4, Uhrig, CPMG and Knill refocusing |
| [`16_visualization`](16_visualization.rs) | Print schedule timelines and optionally write the ALAP timeline to an SVG path |
| [`17_ghz_state_prep`](17_ghz_state_prep.rs) | Cross-resonance and counted gate loops |
| [`18_per_kernel_schedules`](18_per_kernel_schedules.rs) | Grouped ASAP and ALAP schedules beside flattened ALAP |
| [`19_classical_calls`](19_classical_calls.rs) | Decode with a timeout, track T1 within a shot, and emulate the decoder link in virtual time |
| [`22_runtime_qudits`](22_runtime_qudits.rs) | One compiled kernel placed on four carriers with their tones in /2 exports |
| [`20_adaptive_calibration`](20_adaptive_calibration.rs) | Adjust Ramsey waits within a shot and track a drifting qudit across 6,000 shots |
| [`23_define_a_qpu`](23_define_a_qpu.rs) | Cross-controller feedback scheduling, single-controller /2 export, and inline wiring validation |
| [`24_pipelined_calibration`](24_pipelined_calibration.rs) | Overlap Gaussian-process calibration suggestions and worker preparation with a CPU QPU stand-in |
| [`25_precompiled_branches`](25_precompiled_branches.rs) | Prepare 15 calibration branches and check a simulated drift against Python |
| [`26_drift_following`](26_drift_following.rs) | Track a drifting transmon and swap compiled calibrations between batches |
| [`27_realtime_decoding`](27_realtime_decoding.rs) | Extract a repetition-code syndrome and compare late, on-time and uncorrected rounds |
| [`28_t_state_injection`](28_t_state_injection.rs) | Herald a physical T state, calibrate two cross-resonance gates, and measure the encoded state |
| [`29_waveform_envelopes`](29_waveform_envelopes.rs) | Sample and plot the eight compiled I/Q envelopes, with an optional SVG path |
| [`30_control_systems_compared`](30_control_systems_compared.rs) | Compare active reset, syndrome-round timing, and idle error on five control systems |
| [`31_pair_level_shift`](31_pair_level_shift.rs) | Compare a level-selective shift with the usual residual ZZ interaction in two qutrits |
| [`35_compose_control_hardware`](35_compose_control_hardware.rs) | Derive controller timing and line delays from a rack, then compile cross-instrument active reset |
| [`transmon_surface17_memory_gadgets`](transmon/transmon_surface17_memory_gadgets.rs) | Reset, syndrome extraction and final measurement at distance 3 |
| [`transmon_surface17_rabi`](transmon/transmon_surface17_rabi.rs) | Published D5 calibration and operator lowering |
| [`transmon_surface17_flux_cz_call`](transmon/transmon_surface17_flux_cz_call.rs) | Compile the authored and shipped flux CZ and compare their schedules |
| [`transmon_surface17_flux_cz`](transmon/transmon_surface17_flux_cz.rs) | Compare authored and shipped flux CZ schedules and states, then measure their gate error |
| [`transmon_surface17_full_pipeline`](transmon/transmon_surface17_full_pipeline.rs) | Follow a calibrated X1–D2 schedule through Pulse, QOp, cuDensityMat and LLVM |
| [`transmon_surface17_evolve_gpu`](transmon/transmon_surface17_evolve_gpu.rs) | Evolve a calibrated X1–D2 schedule on an NVIDIA GPU. Pass `-- --cpu` to run on the CPU |
| [`transmon_surface17_multiplexed_readout`](transmon/transmon_surface17_multiplexed_readout.rs) | One feedline, four tone slots, and /2 export |
| [`transmon_surface17_surface_code_cycle`](transmon/transmon_surface17_surface_code_cycle.rs) | Eight CZ slots and six calibrated single-qubit layers |
| [`neutral_atom_drive_line_slew`](neutral_atom/drive_line_slew.rs) | Compare a square and Gaussian envelope against an optical drive slew limit |
| [`neutral_atom_decay_per_transition`](neutral_atom/decay_per_transition.rs) | Evolve qutrit populations and coherences with transition-specific collapse operators |
| [`neutral_atom_transition_carriers`](neutral_atom/transition_carriers.rs) | Select an independent carrier for each qutrit transition and compare CPU populations with Python |
| [`neutral_atom_rydberg_blockade`](neutral_atom/rydberg_blockade.rs) | Drive two qutrits on their Rydberg tones and compare the blockaded and independent populations |
| [`neutral_atom_van_der_waals_blockade`](neutral_atom/van_der_waals_blockade.rs) | Compare the simultaneous drive and distance-dependent blockade of two atoms |
| [`cat_dispersive_shift`](cat/dispersive_shift.rs) | Measure the dispersive shift created by exchange between a transmon and a storage mode |
| [`cat_storage_mode_displacement`](cat/storage_mode_displacement.rs) | Drive a 30-level storage mode into a coherent state and read out its Poisson photon counts |
| [`cat_storage_mode_loss`](cat/storage_mode_loss.rs) | Sweep an idle interval and check the photon number, amplitude, and purity of a decaying coherent state |
| [`cat_photon_number_parity`](cat/photon_number_parity.rs) | Read the parity of cat and coherent states through an ancilla and reverse a storage displacement with a tone phase change |
| [`isa_lowering_toy_isa`](isa_lowering/toy_isa.rs) | Lower feedback and repeated play operations through a toy backend |
| [`custom_passes_schedule`](custom_passes/python_pass.rs) | Inspect a compiled schedule for concurrent-drive violations |
| [`text_backend`](controller_backend/text_backend.rs) | Compile a flat program, replay pulse instructions, and check the Python validation corpus |
| [`sequencer_backend`](controller_backend/sequencer_backend.rs) | Emit per-channel sequencer instructions and check their waveform memory and read-back timing |

The examples check schedules, operator counts, or simulation results against
the corresponding Python programs or closed forms.
Run the full suite with Cargo.

```bash
cargo test --manifest-path rust/Cargo.toml -p cudaq-pulse-examples --examples
```

## Query a CUDA-Q QEC decoder

Example 27 runs its CPU simulations with a local decoder for the distance-3
code. To send its host queries to a CUDA-Q QEC decoding server, configure
decoder 0 for two syndrome bits and three correction bits and pass its
listening address to `--decoder IP:PORT`.

## Python-only examples

- `21_calibration_protocol.py` uses controller usage reports.
- `neutral_atom/control_electronics.py` composes neutral-atom control electronics.
- The installable `controller_backend/toy_controller` package uses Python entry points.
- `cat/stabilized_cat.py` uses idle replacement.
