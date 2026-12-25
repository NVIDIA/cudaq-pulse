# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the Rust control-systems example's targets and Python results."""

import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.base import layout_anharmonicities, layout_frequencies
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/30_control_systems_compared.py"
GOLDEN = ROOT / "examples/rust/targets/control_systems_compared.json"


def fixture():
    """Collect the authored controller configurations and the measured results."""
    example = runpy.run_path(str(EXAMPLE))
    base = example["base"]
    description = base._description
    base_target = export(base)

    def target_updates(control_system):
        target = export(base, control_system)
        return {key: value for key, value in target.items() if value != base_target[key]}

    # Each simulation evolves only one carrier. Include its spectator dressing.
    calibration = []
    for index, carrier in sorted(base.physical_qudits.items()):
        modes = (index,)
        calibration.append(
            {
                "anharmonicity_hz": layout_anharmonicities(description, modes, (3,)).get(
                    index, carrier.anharmonicity_hz
                ),
                "frame_hz": layout_frequencies(description, modes)[index],
                "t1_us": carrier.t1_us,
                "t2_star_us": carrier.t2_star_us,
                "t2_echo_us": carrier.t2_echo_us,
                "thermal_population": carrier.thermal_population,
                "drive_scale": description.drive_amplitude_scale(index),
            }
        )

    setups = [
        {
            "name": name,
            "schedule": schedule,
            "expected": example["rows"][name],
            "target_updates": target_updates(control_system),
        }
        for name, (control_system, schedule) in example["setups"].items()
    ]
    z4 = base.physical_qudits[example["index"]["Z4"]]
    return {
        "calibration": calibration,
        "cz_layers": CZ_LAYERS,
        "cz_ns": example["cz_ns"],
        "z4": z4.index,
        "z4_confusion": z4.readout.confusion,
        "setups": setups,
        "unclocked_updates": target_updates(example["unclocked"].control_system),
        "bare_idle_error": example["idle_error"](0.0),
    }


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
