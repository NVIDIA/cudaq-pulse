# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the toy ISA controllers and the clock variants used by the Rust tutorial."""

import dataclasses
import json
import runpy
from pathlib import Path

from cudaq_pulse import ControlSystem
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems.models import TransmonModel

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "docs/rust/targets/isa_limits.json"


def fixture():
    toy = runpy.run_path(str(ROOT / "examples/isa_lowering/toy_isa.py"))
    qpu = toy["toy_qpu"]()
    # The tutorial uses only the 0–1 transition. Restrict exported tones to it.
    qpu = qpu.replace(model=TransmonModel(levels=dict.fromkeys(qpu.physical_qudits, 2)))
    control = toy["toy_control_system"]()
    first, second = control.controllers
    single = ControlSystem(
        controllers=[first],
        reference_clock_ghz=control.reference_clock_ghz,
        links=control.links,
    )
    local = dataclasses.replace(first, supports=["play", "readout", "wait", "sync", "branch"])
    looping = dataclasses.replace(first, supports=[*first.supports, "loop"])
    return {
        "clocked": export(qpu),
        "unclocked": export(qpu, ControlSystem(controllers=[first, second])),
        "local_only": export(
            qpu,
            ControlSystem(
                controllers=[local, second], reference_clock_ghz=control.reference_clock_ghz
            ),
        ),
        "single": export(qpu, single),
        "looping": export(qpu, dataclasses.replace(single, controllers=[looping])),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, separators=(",", ":")) + "\n")
