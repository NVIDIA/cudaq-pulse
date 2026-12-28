# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Pulse Lab runs this script with top-level await enabled.
# ruff: noqa: F704

import json

from pulse_lab import compile_mlir, read_artifact, read_text, simulate_mlir

source = await read_text("routines/chevron.mlir")
options = {
    "clock_ghz": 2,
    "carriers": [0],
    "modes": [0],
    "level_counts": [2],
    "qudit_frequency_hz": [3884968867.2938495],
    "drive_frequencies_hz": [3884968867.2938495],
    "controller": {"version": 2, "sample_rate_ghz": 4},
    "simulation": {"record_density_matrix": True},
}
compile_run = await compile_mlir(
    source,
    entry="chevron",
    options=options,
    parameters={"amplitude": 0.115, "detuning_hz": 3.5e6},
)
controller = json.loads(await read_artifact(compile_run["id"], "controller"))
print(controller["format"], controller["sample_rate_ghz"], "GSa/s")

run = await simulate_mlir(
    source,
    entry="chevron",
    options=options,
    parameters={"detuning_hz": 3.5e6},
    axes=[{"name": "amplitude", "spacing": "values", "values": [0.08, 0.115, 0.16]}],
)
for result in run["results"]:
    print(result["display_point"], result["metrics"]["population"])
