<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust performance twins

The lowering harness exercises cached bind, a new bind value, and wait
specialization. It compiles one wait kernel per setup and warms the same
range of arguments as the Python cases. The benchmark times the full batch
of repetitions, including the schedule read for specialization. The Python
fixture test checks the target, repetition counts, and program sizes against
the live registry. The Rust tests check the same sizes and the cache behavior.

The two controller /2 cases export the 64-round feedback program and the
16-round feedback program sampled at twice its clock. The Rust shape check
compares every byte with the Python writer, including the sample data.
The format /1 benchmarks cover the same structured and sampled workloads and
a 1,000-drive detuned train. The emulator export benchmark covers 64 calls on
four links. The shape checks compare canonical output digests and verify the
detuned phase values numerically to allow platform rounding.

The amplitude cases specialize and print Pulse MLIR for a new amplitude,
with the second case alternating between two lengths. The shape checks
compare the printed size and the resulting controller program with Python.

The steady workloads cover Bell, echoed cross-resonance, QAOA4, syndrome,
CPMG-8, VQE, repeated tones, nested feedback, and distance-five surface-code
compilation. Each repetition records and compiles a fresh kernel. The shape
checks compare the packed size, operation count, and canonical controller
export with Python.
Callgrind also measures the first Bell compile in its own process,
including the full recording and compilation of the kernel.

The loader benchmarks cover bytecode, named calibration calls under ASAP and
RCP, delayed calibration calls, and a 1,000-trip retained loop. The text
cases check loaded operation counts and schedules. Python's separate named-parameter export
metadata is recorded in their fixtures.
The rebind cases reuse the placed schedule for an amplitude change or a
definition of the same timing, and reschedule a replacement of a new length.
The host submission case runs a typed six-argument callback and takes its
ready result.
The definition replacement case builds three Rust kernels and installs their
calibrations on a registered system. Its parity check loads the definitions
and compares controller output against the Python-authored versions.
Callgrind measures the first idle replacement once in its own process. The
measurement includes the two-qudit system, kernel, idle fill, and format /1
export. Both drives use their calibrated 0–1 transition, with two levels
declared in Rust to build the complete target tone table.

With the C library already built, run from `rust/` with `CUDAQ_PULSE_C_DIR`
set to its install prefix.

```sh
cargo test --locked -p cudaq-pulse-bench --lib
cargo bench --locked -p cudaq-pulse-bench --bench wall
```

On the Linux x86-64 performance runner, use Valgrind and
`iai-callgrind-runner` 0.16.2 from the runner environment.

```sh
cargo bench --locked -p cudaq-pulse-bench --bench instructions
```

The wall results are informational. The instruction harness emits raw
measurements. The standalone Rust Callgrind workflow runs on hosted Linux
x86-64 using the Python gate's pinned image and uploads the shape check,
instruction counts, and Callgrind reports. The ledger records the source of
every hosted instruction measurement. On push, the gate compares against
the latest successful `staging/rust-frontend` measurement artifact. CI also
requires the gate for Rust-affecting changes and uses a successful main
artifact for main once one exists. When dispatching the workflow, set
`baseline_run_id` to compare with a specific successful run or leave it empty
to collect measurements. The gate fails when evidence is missing or invalid
or when an instruction count rises by more than 0.4%.
The job summary and uploaded artifact include the comparison.
The native-floor report uses the measured inclusive costs of Callgrind
edges from the Rust benchmark executable into `cqp_*` functions. It shows
the instruction overhead against the floor and the applicable budget.
The language comparison measures the Python registry in the same hosted
environment. It eagerly materializes Python's lazy bind, load and rebind
results and serializes Python's export dictionaries to canonical JSON where
the Rust operation returns bytes. The summary reports each workload's ratio
alongside raw Python profiles from three starting states.
The workflow also checks clean and one-line incremental builds of a small
external crate using the builder alone or the default `macros` feature. The
gate enforces the 30-second clean, 2-second edit, and 12-second additional
macro build budgets. The artifact includes Cargo's timing reports for all
four builds.
An instrumented build counts C API crossings and Rust allocation requests
for five warmed compiles of syndrome and distance-five surface-code kernels.
The `count-ffi` feature is enabled for this instrumented executable only.
The Rust-native budget report measures recording Bell, syndrome and
distance-five surface-code kernels, and looking up calibrated X pulses on
Surface-17. It also reports the cached bind's cost per call from the twins.
Compare extracted CI artifacts from the repository root. Use the full head
commit shown by GitHub Actions for each run.

```sh
python tools/perf-gate-rust.py --compare "$baseline_dir" "$candidate_dir" \
  --base-commit "$baseline_sha" --head-commit "$candidate_sha" --strict
```

The comparison verifies the instruction counts against the textual report,
Iai JSON, and raw Callgrind profiles. Strict mode requires complete and valid
measurements for the measured twins. Use `--max-regression-percent` to apply
an explicit candidate-over-baseline regression limit. Each row includes the
instruction totals, the exact change, and its percentage.
