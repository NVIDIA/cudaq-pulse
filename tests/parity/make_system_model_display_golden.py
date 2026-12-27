# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python model text for the Rust system model P12 test."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Offset, PhysicalQudit
from cudaq_pulse.quantum_systems.cat import CatModel
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout, NeutralAtomModel
from cudaq_pulse.systems import UnknownQuantumSystemError


def run():
    directory = Path(__file__).with_name("systems")
    oscillator = json.loads((directory / "oscillator.system.json").read_text())
    oscillator["qudits"][0]["metadata"] = {
        "sample": [True, None, "lab's Ω", 0.0],
        "nested": {"error": False},
    }
    atom = json.loads((directory / "neutral-atom.system.json").read_text())
    offset = json.loads((directory / "offset.system.json").read_text())
    registered = pulse.quantum_system("transmon_surface17")
    subset = pulse.quantum_system(
        name="lab Ω",
        qudits={0: PhysicalQudit(0, 5e9, 0.0, 0.0), 1: PhysicalQudit(1, 5.2e9, 0.0, 0.0)},
        layout=[1],
        clock_ghz=1.25,
    )
    cases = {
        "cats with unequal photons": CatModel(
            {2: 3, 0: 1}, {2: 2.25, 0: 4.0}, {0: 5, 1: 3, 2: 5, 3: 4}, 64, "eliminated"
        ),
        "cats with equal photons": CatModel({0: 1, 2: 3}, 4.0),
        "neutral atom": NeutralAtomModel(862.69e9),
        "absolute frequency": 5e9,
        "relative frequency": Offset(-1.25e8),
        "zero offset": Offset(-0.0),
        "unstated frequency": None,
        "fluorescence without errors": FluorescenceReadout(),
        "fluorescence with dark error": FluorescenceReadout(error_1to0=0.02),
        "fluorescence with bright error": FluorescenceReadout(error_0to1=0.01),
        "fluorescence with both errors": FluorescenceReadout(error_1to0=0.02, error_0to1=0.01),
        "registered system": registered,
        "registered physical qudit": registered.physical_qudits[0],
        "registered qudit handle": registered.qudits[3],
        "qudit handle in a subset layout": subset.qudits[-1],
        "oscillator with transition decay": pulse.QuantumSystem.from_dict(
            oscillator
        ).physical_qudits[0],
        "physical qudit on a site": pulse.QuantumSystem.from_dict(atom).physical_qudits[0],
        "physical qudit with an offset": pulse.QuantumSystem.from_dict(offset).physical_qudits[0],
        "inline system with a subset of carriers": subset,
        "empty definition report": pulse.QuantumSystemDefinitionError(),
        "one definition problem": pulse.QuantumSystemDefinitionError(
            problems=(
                pulse.Problem(
                    "no drives are assigned", "controllers[0].drives", fix="assign a drive line"
                ),
            )
        ),
        "truncated definition report": pulse.QuantumSystemDefinitionError(
            problems=(
                pulse.Problem(f"invalid line Ω{index}", "" if index == 0 else f"lines[{index}]")
                for index in range(13)
            )
        ),
        "unknown system with a suggestion": unknown_system("transmon_17"),
        "unknown system without a suggestion": unknown_system('unknown "dev\'ice" Ω'),
    }
    handle_cases = {
        "registered qudit handle": registered.qudits[3],
        "qudit handle in a subset layout": subset.qudits[-1],
        "qudit with a shared frequency reference": pulse.QuantumSystem.from_dict(offset).qudits[0],
        "qudit with its own carrier frequency": pulse.QuantumSystem.from_dict(atom).qudits[0],
    }
    values = {
        **{name: str(model) for name, model in cases.items()},
        "qudit handle attributes": {
            name: handle_attributes(qudit) for name, qudit in handle_cases.items()
        },
    }
    Path(__file__).with_name("system_model_display.json").write_text(
        json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def unknown_system(name):
    try:
        pulse.quantum_system(name)
    except UnknownQuantumSystemError as error:
        return error
    raise AssertionError(f"{name!r} unexpectedly resolved to a registered quantum system")


def handle_attributes(qudit):
    frequency = qudit.dressed_frequency_hz
    if frequency is None:
        frame = "own_carrier"
    elif isinstance(frequency, Offset):
        frame = "shared_reference"
    else:
        frame = "absolute"
    return {
        "index": qudit.index,
        "logical": qudit.logical,
        "carrier": qudit.carrier,
        "system": qudit.quantum_system.name,
        "frame": frame,
        "hz": None if frequency is None else float(frequency),
    }


if __name__ == "__main__":
    run()
