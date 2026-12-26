# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the Python cat target guides' compiler inputs and physical parameters."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._system import _quantum_data
from cudaq_pulse._target import export

from tests.test_tutorials import code_blocks

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/targets/cat_qubits/target.rst"
FIXTURE = ROOT / "docs/rust/targets/cat_target_guides.json"


def controller_targets():
    """Read the controllers and couplings constructed by the guide."""
    signals = (
        "system = pulse.quantum_system(",
        "cat = pulse.quantum_system(",
        "pumped = cat.replace(",
    )
    namespace = {"__name__": "cat_target_guides"}
    blocks = [text for _, text, _ in code_blocks(GUIDE)]
    for signal in signals:
        (text,) = (block for block in blocks if signal in block)
        # The pump block defines and lowers a program after the target setup.
        text = text.split("@pulse.kernel\n", 1)[0]
        exec(compile(text, str(GUIDE), "exec"), namespace)
    return {name: export(namespace[name]) for name in ("cat", "pumped")}


def chain_parameters():
    """Publish the inline cat model and its separately exported pump controls."""
    system = pulse.quantum_system("cat_chain:3")
    coupling = system.couplings[0]
    return {
        "name": system.name,
        "description": {"name": system.name, "clock_ghz": system.clock_ghz}
        | _quantum_data(system._description),
        "attribution": system.attribution,
        "modes": [
            {
                "label": qudit.label,
                "levels": system.model.levels_of(qudit.index),
                "t1_us": qudit.t1_us,
                "anharmonicity_hz": qudit.anharmonicity_hz,
            }
            for qudit in system.physical_qudits.values()
        ],
        "coupling": {
            "qudits": coupling.qudits,
            "operator": coupling.operator.__name__,
            "rate_hz": coupling.control(1.0),
        },
        "buffers": list(system.model.cats.values()),
        "dense_up_to": system.model.dense_up_to,
        "residual_zz": [{"qudits": zz.qudits, "rate_hz": zz.rate_hz} for zz in system.residual_zz],
    }


if __name__ == "__main__":
    fixture = {"controller_targets": controller_targets(), "chain": chain_parameters()}
    FIXTURE.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
