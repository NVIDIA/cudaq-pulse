# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register the neutral-atom test device inside the selected Python worker."""

from math import dist
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, MoveLine, ReadoutLine
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel


class Tweezer(MoveLine):
    def shortest_ns(self, positions, at, moving):
        return 2_000.0 * max(
            dist(positions[at[qudit]], positions[site]) for qudit, site in moving.items()
        )


def atom_row():
    return pulse.quantum_system(
        name="atom-row-parity",
        sites=[(0, 0), (6, 0), (12, 0), (18, 0), (0, -20), (6, -20)],
        zones={"row": (0, 1, 2, 3), "parking": (4, 5)},
        qudits={
            slot: PhysicalQudit(
                slot,
                None,
                t1_us=150.0,
                t2_star_us=4.0,
                drive=Drive(amplitude_scale_rad_per_ns=0.006283185307179586),
                site=slot,
            )
            for slot in range(4)
        },
        model=NeutralAtomModel(c6_hz_um6=862.69e9),
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    clock_ghz=1.0,
                    drive_lines=[
                        DriveLine(range(4), broadcast=True, name="rydberg"),
                        *(DriveLine(slot, name=f"steered{slot}") for slot in range(4)),
                    ],
                    readout_lines=[ReadoutLine(range(4), max_concurrent_tones=4)],
                    move_lines=[Tweezer()],
                )
            ]
        ),
    )


def classical_transmon():
    return pulse.quantum_system(
        "transmon_surface17",
        control_system=pulse.ControlSystem(
            links={"gpu": pulse.Link(fixed_ns=0, feedback_ns=50, slots=64)},
        ),
    )


def transmon_definitions():
    square = Path(__file__).with_name("named_square.mlir").read_text(encoding="utf-8")
    return pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"x": square})
