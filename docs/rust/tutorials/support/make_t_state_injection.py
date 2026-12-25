# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the Python reference for the physical T-state tutorial."""

import json
from pathlib import Path

from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/tutorials/scripts/t_state_injection.py"
GOLDEN = ROOT / "docs/rust/targets/t_state_injection.json"


def fixture():
    source = SOURCE.read_text(encoding="utf-8")
    physical, marker, _ = source.partition("# %% Keep the shots that succeeded")
    if not marker:
        raise ValueError("the Python tutorial needs its postselection section")
    reference = {"__name__": "__main__", "__file__": str(SOURCE)}
    exec(compile(physical, str(SOURCE), "exec"), reference)
    system = reference["system"]
    carrier = reference["qubit"].index
    qudit = system.physical_qudits[carrier]
    modes = (carrier,)
    description = system._description
    measured = reference["measured_fidelity"]
    ground = reference["ground"]
    compiled = reference["compiled"]
    single_attempt = compiled.lower(reference["qubit"], 1, reference["Z_AXIS"])
    call = single_attempt.classical_report()[0]
    return {
        "carrier": carrier,
        "label": qudit.label,
        "frame_hz": layout_frequencies(description, modes)[carrier],
        "anharmonicity_hz": layout_anharmonicities(description, modes, (3,)).get(
            carrier, qudit.anharmonicity_hz
        ),
        "t1_ns": qudit.t1_us * 1000.0,
        "t2_ns": qudit.t2_star_us * 1000.0,
        "thermal_population": qudit.thermal_population,
        "drive_scale": description.drive_amplitude_scale(carrier),
        "confusion": qudit.readout.confusion,
        "control_system": export(system, reference["control_system"])["control_system"],
        "herald_timing": [call.submit_cycles, call.due_cycles, call.slack_cycles],
        "ground_infidelity": [
            1.0 - measured(mode, initial_state=ground) for mode in ("ideal", "model")
        ],
        "thermal_infidelity": [1.0 - measured(mode) for mode in ("ideal", "model")],
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
