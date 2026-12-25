# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured ifs in a kept loop whose conditions are computed from many
values: a surface-code round, whose readouts' lines come out of a sync of
every line after four layers of two-qubit pulses on the targets' tones.

The scheduler finds the waits each branch condition is computed from once
between the body's branches when a condition reaches more than 64 values
(a distance-5 patch), and walks each alone when it reaches fewer (distance
3). Either way the kept rounds schedule as the rounds written out.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import *  # noqa: F403

from tests._handles import ladder_target


def _patch(d: int) -> tuple[int, list[list[int]]]:
    """A rotated distance-*d* patch: the data qudits' count, and per
    ancilla the data qudits it touches in the order of its four layers."""
    data = {(i, j): j * d + i for j in range(d) for i in range(d)}
    ancillas = []
    for x in range(-1, d):
        for y in range(-1, d):
            corners = [
                data[(x + a, y + b)]
                for b in (0, 1)
                for a in (0, 1)
                if 0 <= x + a < d and 0 <= y + b < d
            ]
            z_kind = (x + y) % 2 == 1
            edge = (not z_kind and y in (-1, d - 1)) or (z_kind and x in (-1, d - 1))
            if len(corners) == 4 or (len(corners) == 2 and edge):
                ancillas.append(corners)
    return d * d, ancillas


@pulse.kernel
def rounds_of(qs: list[pulse.Qudit], n_data: int, layers: list[list[int]], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F405
    reads = [get_readout_line(q) for q in qs[n_data:]]  # noqa: F405
    for _ in range(rounds):
        for a in range(len(reads)):
            drive(drives[n_data + a], gaussian(40, 0.25, 10.0))  # noqa: F405
        for i in range(len(layers)):
            layer = layers[i]
            for k in range(len(layer) // 2):
                target = drives[layer[2 * k + 1]]
                drive(drives[layer[2 * k]], gaussian_square(200, 0.1, 20.0, 100), tone=target.tone)  # noqa: F405
            sync(*drives)  # noqa: F405
        sync(*drives, *reads)  # noqa: F405
        outcomes = [readout(line, square(1000, 0.1)) for line in reads]  # noqa: F405
        sync(*drives, *reads)  # noqa: F405
        for a in range(len(reads)):
            if outcomes[a]:
                drive(drives[n_data + a], gaussian(40, 0.5, 10.0))  # noqa: F405


def _events(d: int, unroll: int) -> tuple[bool, list[tuple]]:
    n_data, ancillas = _patch(d)
    n = n_data + len(ancillas)
    layers: list[list[int]] = [[], [], [], []]
    for a, corners in enumerate(ancillas):
        for layer, q in enumerate(corners):
            layers[layer] += [n_data + a, q]
    lines = [line for q in range(n) for line in (DriveLine(q), ReadoutLine(q))]
    controllers = [
        pulse.Controller(
            drive_lines=[x for x in lines[k : k + 16] if isinstance(x, DriveLine)],
            readout_lines=[x for x in lines[k : k + 16] if isinstance(x, ReadoutLine)],
            feedback_latency_cycles=200,
            peer_latency_cycles=300,
        )
        for k in range(0, len(lines), 16)
    ]
    system = ladder_target(n).replace(
        control_system=pulse.ControlSystem(controllers=controllers, reference_clock_ghz=0.01)
    )
    qs = [system.qudits[i] for i in range(n)]
    lowered = pulse.compile(rounds_of, quantum_system=system, unroll_threshold=unroll).lower(
        qs, n_data, layers, 10
    )
    events = sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
    return "scf.for" in lowered.mlir(), events


@pytest.mark.parametrize("d", (3, 5))
def test_kept_rounds_of_wide_conditions_schedule_as_written_out(d):
    kept, events = _events(d, 0)
    assert kept
    assert events == _events(d, 10**6)[1]
