# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture the original adaptive calibration example and its seeded shots."""

import contextlib
import io
import json
import os
import runpy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_frequencies

from tests.parity.make_goldens import UPDATE_VAR

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("adaptive_example.json")


def model(system, qudit, drive_scale):
    return {
        "frequency_hz": layout_frequencies(system._description, [0])[0],
        "anharmonicity_hz": qudit.anharmonicity_hz,
        "t1_ns": qudit.t1_us * 1000,
        "t2_ns": qudit.t2_star_us * 1000,
        "thermal": qudit.thermal_population,
        "drive_scale": drive_scale,
    }


def payload():
    source = ROOT / "examples/20_adaptive_calibration.py"
    with contextlib.redirect_stdout(io.StringIO()):
        scope = runpy.run_path(str(source), run_name="__main__")
    qs, detuned, qpu = (scope[name] for name in ("qs", "detuned", "qpu"))
    drive_scale = qs.drive_amplitude_scale(0)
    raw = np.random.default_rng(21)
    state = raw.bit_generator.state["state"]
    log = scope["log"]
    return {
        "control_system": export(qs, scope["control_system"])["control_system"],
        "nominal": model(qs, scope["qudit"], drive_scale),
        "bare_nominal_hz": scope["qudit"].frequency_hz,
        "detuned": model(detuned, detuned.physical_qudits[0], drive_scale),
        "aged": model(qpu._true_system(), qpu.true_qudits[0], drive_scale),
        "branches": [
            {
                "levels": branch.levels,
                "probability": branch.probability,
                "calls": [
                    {"start_ns": call.start_ns, "answer": call.answer} for call in branch.calls
                ],
            }
            for branch in scope["result"].branches
        ],
        "shot_rng": {
            "state": str(state["state"]),
            "increment": str(state["inc"]),
            "first_draws": raw.random(4).tolist(),
        },
        "estimates": [asdict(entry) for entry in log.entries],
        "store_version": scope["store"].version,
        "tracking_error_hz": log.tracking_error("offset_hz"),
        "check_population": scope["p_full"],
    }


if __name__ == "__main__":
    if os.environ.get(UPDATE_VAR) != "1":
        raise SystemExit(f"Set {UPDATE_VAR}=1 to record the Python adaptive calibration example.")
    GOLDEN.write_text(json.dumps(payload(), indent=2, sort_keys=True, allow_nan=False) + "\n")
