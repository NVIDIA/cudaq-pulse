# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the two-controller target used by the Rust link scheduling example."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems import PhysicalQudit

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = ROOT / "docs/rust/targets/per_controller_decoder.json"

if __name__ == "__main__":
    system = pulse.quantum_system(
        name="per-controller-decoder",
        clock_ghz=1.0,
        qudits={
            index: PhysicalQudit(
                index, frequency, t1_us=0.0, t2_star_us=0.0, anharmonicity_hz=-2.0e8
            )
            for index, frequency in enumerate((5.0e9, 5.3e9))
        },
    )
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(clock_ghz=1.0, drive_lines=[index], readout_lines=[index])
            for index in range(2)
        ],
        links={"decoder": pulse.Link(fixed_ns=10, slots=1, per_controller=True)},
        reference_clock_ghz=1.0,
    )
    GOLDEN.write_text(
        json.dumps(export(system, control), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
