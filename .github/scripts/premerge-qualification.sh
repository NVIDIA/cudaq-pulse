#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${QUALIFICATION_SHA:?Exact candidate commit required}"
: "${QUALIFICATION_SEED:?Qualification run seed required}"
: "${QUALIFICATION_EVIDENCE_DIR:?Qualification evidence directory required}"
test "$(git rev-parse HEAD)" = "$QUALIFICATION_SHA"
mkdir -p "$QUALIFICATION_EVIDENCE_DIR"

uv run --no-sync cmake --preset dev -DCUDAQ_PULSE_BUILD_CAPI=ON
uv run --no-sync cmake --build --preset dev
export PYTHONPATH="$PWD/build/dev/python"
export CUDAQ_PULSE_BUILD_DIR="$PWD/build/dev"

export CUDAQ_PULSE_NIGHTLY_SYSTEM_CASES="$QUALIFICATION_EVIDENCE_DIR/system-oracle.json"
uv run --no-sync python -m tests.parity.make_system_nightly --seed "$QUALIFICATION_SEED" \
  "$CUDAQ_PULSE_NIGHTLY_SYSTEM_CASES"
(
  cd rust
  cargo test --locked -p cudaq-pulse --test system_corpus nightly_inline_systems_match_python \
    -- --exact --ignored
) | tee "$QUALIFICATION_EVIDENCE_DIR/system-reader.log"
grep -Fxq 'test nightly_inline_systems_match_python ... ok' \
  "$QUALIFICATION_EVIDENCE_DIR/system-reader.log"
printf '%s\n' '- Seeded Python and Rust system reader comparisons passed.' >> "$GITHUB_STEP_SUMMARY"

kernel_oracle="$QUALIFICATION_EVIDENCE_DIR/kernels"
export CUDAQ_PULSE_NIGHTLY_KERNEL_SOURCE="$kernel_oracle/kernels.rs"
export CUDAQ_PULSE_NIGHTLY_KERNEL_CASES="$kernel_oracle/cases.json"
uv run --no-sync python -m tests.parity.make_kernel_nightly --seed "$QUALIFICATION_SEED" \
  "$kernel_oracle"
generated_test=rust/cudaq-pulse/tests/nightly_generated_kernel_spec.rs
test ! -e "$generated_test"
trap 'rm -f "$generated_test"' EXIT
cp rust/cudaq-pulse/tests/fixtures/nightly_kernel_spec.rs "$generated_test"
(
  cd rust
  cargo test --locked -p cudaq-pulse --test nightly_generated_kernel_spec
) | tee "$QUALIFICATION_EVIDENCE_DIR/kernel-export-runtime.log"
grep -Fxq 'test seeded_kernel_language_export_and_runtime_match_python ... ok' \
  "$QUALIFICATION_EVIDENCE_DIR/kernel-export-runtime.log"
printf '%s\n' '- Seeded Rust and Python kernel specs, controller format /1 and CPU results passed.' \
  >> "$GITHUB_STEP_SUMMARY"

uv run --no-sync python -m pytest -p tests.export_v2.plugin --export-v2-mode=compare \
  --run-nightly -q -rA tests/export_v2/test_generated.py::test_generated_controller_v2 \
  | tee "$QUALIFICATION_EVIDENCE_DIR/controller-v2.log"
grep -Fq 'PASSED tests/export_v2/test_generated.py::test_generated_controller_v2' \
  "$QUALIFICATION_EVIDENCE_DIR/controller-v2.log"
printf '%s\n' '- Seeded Python and native controller format /2 comparisons passed.' \
  >> "$GITHUB_STEP_SUMMARY"
