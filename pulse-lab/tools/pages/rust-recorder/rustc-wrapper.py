#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stabilize target crate metadata across isolated Cargo build directories."""

import os
import sys

compiler, *args = sys.argv[1:]
if "wasm32-unknown-unknown" in args:
    crate = args[args.index("--crate-name") + 1]
    if crate in ("cudaq_pulse", "cudaq_pulse_sys", "pulse_lab_browser_recorder"):
        args = [
            f"metadata=pulse_lab_recorder_{crate}" if arg.startswith("metadata=") else arg
            for arg in args
        ]
    args += [
        f"--remap-path-prefix={os.environ['PULSE_RECORDER_BUILD']}=/pulse-lab-recorder",
        f"--remap-path-prefix={os.environ['CARGO_HOME']}=/cargo-home",
    ]
    if sysroot := os.environ.get("PULSE_RECORDER_SYSROOT"):
        args.append(f"--sysroot={sysroot}")
os.execv(compiler, [compiler, *args])
