# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A controller holds a probe to the limits it holds a readout to.

``pulse.probe`` puts the same pulse on a readout line as ``pulse.readout``,
so the limits on a pulse's length, amplitude, samples, tone and spacing and
on the number of pulses count both. Each case compiles one program twice,
with readouts and with probes, for one controller and for two, its loop
written out or rolled.
"""

from __future__ import annotations

from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.quantum_systems import PhysicalQudit


def _target(system: ControlSystem) -> Any:
    qudits = {k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2) for k in range(2)}
    return pulse.quantum_system(name="two", qudits=qudits, control_system=system)


def _kernel(kind: str, rounds: int) -> Any:
    """In each of *rounds*, a pulse of 100 cycles and one of 200 cycles at
    another tone and amplitude on qudit 0's readout line, then one of 100
    cycles on qudit 1's."""

    @pulse.kernel
    def readouts(q0, q1):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(rounds):
            readout(r0, square(100, 0.05))
            shift_frequency(r0.tone, 1e6)
            readout(r0, square(200, 0.1))
            shift_frequency(r0.tone, -1e6)
            readout(r1, square(100, 0.05))

    @pulse.kernel
    def probes(q0, q1):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(rounds):
            first = probe(r0, square(100, 0.05))
            acquire(first, 0, square(100, 1.0))
            shift_frequency(r0.tone, 1e6)
            second = probe(r0, square(200, 0.1))
            acquire(second, 0, square(200, 1.0))
            shift_frequency(r0.tone, -1e6)
            third = probe(r1, square(100, 0.05))
            acquire(third, 0, square(100, 1.0))

    return {"readout": readouts, "probe": probes}[kind]


def _refusal(kind: str, rounds: int, system: ControlSystem) -> str:
    target = _target(system)
    with pytest.raises(ControllerLimitError) as refused:
        pulse.compile(
            _kernel(kind, rounds), quantum_system=target, schedule="asap", unroll_threshold=1
        ).lower(*target.qudits)
    return str(refused.value)


LIMITS = [
    {"min_pulse_cycles": 150},
    {"max_pulse_cycles": 150},
    {"max_amplitude": 0.08},
    {"waveform_memory_samples": 250},
    {"max_frequencies_per_line": 1},
    {"max_pulses": 1},
    {"instruction_cycles": 150},
]


@pytest.mark.parametrize("rounds", [1, 1000])
@pytest.mark.parametrize("limits", LIMITS, ids=lambda limits: next(iter(limits)))
def test_a_probe_past_a_limit_is_refused_as_a_readout_is(limits, rounds):
    system = ControlSystem(controllers=[Controller(**limits)])
    expected = _refusal("readout", rounds, system).replace("readout at", "probe at")
    assert _refusal("probe", rounds, system) == expected


@pytest.mark.parametrize("rounds", [1, 1000])
@pytest.mark.parametrize("limits", LIMITS, ids=lambda limits: next(iter(limits)))
def test_a_probe_counts_toward_the_limits_of_its_own_controller(limits, rounds):
    # A program clock in common lines their pulses up, so a check may take a
    # rolled loop's first copy for all.
    system = ControlSystem(
        controllers=[
            Controller(drive_lines=[0], readout_lines=[0], **limits),
            Controller(drive_lines=[1], readout_lines=[1]),
        ],
        reference_clock_ghz=0.01,
    )
    expected = _refusal("readout", rounds, system).replace("readout at", "probe at")
    found = _refusal("probe", rounds, system)
    assert found == expected
    assert "controllers[0]" in found and "controllers[1]" not in found
