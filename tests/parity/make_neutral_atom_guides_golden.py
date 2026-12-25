# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the neutral-atom target guides' compiler inputs and physical data."""

import contextlib
import io
import json
import runpy
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import DriveLine, ReadoutLine

ROOT = Path(__file__).resolve().parents[2]
ELECTRONICS = ROOT / "examples/neutral_atom/control_electronics.py"
FIXTURE = ROOT / "docs/rust/targets/neutral_atom_guides.json"


def fixture():
    """Collect target data and neutral-atom parameters outside the Rust reader."""
    row = pulse.quantum_system("atom_array:4")
    grid = pulse.quantum_system("atom_array:5:grid")
    atom = row.physical_qudits[0]
    camera = atom.readout
    pair = pulse.quantum_system("atom_array:2")
    controller = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine(range(2), broadcast=True)],
        readout_lines=[ReadoutLine(range(2), max_concurrent_tones=2)],
    )
    controls = pulse.ControlSystem(controllers=[controller])
    with contextlib.redirect_stdout(io.StringIO()):
        electronics = runpy.run_path(str(ELECTRONICS))
    return {
        "name": row.name,
        "attribution": row.attribution,
        "row": export(row),
        "grid": export(grid),
        "pair": export(pair, controls),
        "electronics": export(electronics["system"]),
        "atoms": [
            {"id": q.index, "label": q.label, "site": q.site} for q in row.physical_qudits.values()
        ],
        "c6_hz_um6": row.model.c6_hz_um6,
        "drive_scale_rad_per_ns": atom.drive.amplitude_scale_rad_per_ns,
        "t1_us": atom.t1_us,
        "t2_star_us": atom.t2_star_us,
        "error_1to0": camera.error_1to0,
        "error_0to1": camera.error_0to1,
    }


if __name__ == "__main__":
    FIXTURE.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
