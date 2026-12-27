# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the adaptive calibration schedule, estimator, and drift playback."""

import json
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = ROOT / "docs/rust/targets/adaptive_calibration.json"


def fixture():
    scope = runpy.run_path(str(ROOT / "docs/tutorials/scripts/adaptive_calibration.py"))
    system = scope["system"]
    calls = scope["scheduled"].export_to_controller(version=2)["calls"]
    call_fields = ("submit_cycles", "due_cycles", "taken_cycles")
    aged_points = []
    for hour in (0, 1):
        aged = scope["drift"](system, hour * scope["hour"])
        qudit = aged.true_qudits[0]
        playback = pulse.simulate(scope["program"], levels=2, quantum_system=aged)
        aged_points.append(
            {
                "hour": hour,
                "frequency_hz": layout_frequencies(aged._true_system()._description, [0])[0],
                "t1_ns": qudit.t1_us * 1000,
                "t2_ns": qudit.t2_star_us * 1000,
                "thermal": qudit.thermal_population,
                "population": playback.level_population(1),
            }
        )
    return {
        "control_system": export(system, scope["control_system"])["control_system"],
        "calls": [{field: call[field] for field in call_fields} for call in calls],
        "one_update": [scope["update_t1"]([value], 3.0, 450_000.0, 50_000.0) for value in (0, 1)],
        "aged_points": aged_points,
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
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n")
