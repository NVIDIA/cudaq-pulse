# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python reference for the transmon classical-call tutorial."""

import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/tutorials/scripts/classical_calls.py"
GOLDEN = ROOT / "docs/rust/targets/classical_calls.json"


def fixture():
    tutorial = runpy.run_path(str(SOURCE))
    result = tutorial["result"]
    call = tutorial["call"]
    system = tutorial["system"]
    carrier = tutorial["qubit"].index
    qudit = system.physical_qudits[carrier]
    description = system._description
    modes = (carrier,)
    return {
        "carrier": carrier,
        "frame_hz": layout_frequencies(description, modes)[carrier],
        "anharmonicity_hz": layout_anharmonicities(description, modes, (3,))[carrier],
        "drive_scale": description.drive_amplitude_scale(carrier),
        "t1_ns": qudit.t1_us * 1000.0,
        "t2_star_ns": qudit.t2_star_us * 1000.0,
        "thermal": qudit.thermal_population,
        "control_system": export(system, tutorial["control_system"])["control_system"],
        "timing_cycles": [call.submit_cycles, call.due_cycles, call.slack_cycles],
        "times_ns": result.times_ns,
        "branches": [
            {
                "levels": list(branch.levels),
                "probability": branch.probability,
                "in_time": branch.calls[0].in_time,
                "answer": branch.calls[0].answer,
            }
            for branch in result.branches
        ],
        "ground": result.level_population(0),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, sort_keys=True) + "\n")
