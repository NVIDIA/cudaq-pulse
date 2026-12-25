# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``simulate``'s ``accuracy``, the contract: checked, refused with
``dt_ns``, given to the call it is passed to alone, and left out changing
nothing. The step it chooses is checked in ``test_default_accuracy.py``."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.runtime import _propagate
from cudaq_pulse.runtime.simulate import _default_step, _reset_stretch_account

ACC = 1e-4


@pulse.kernel
def _slow_x(qudit):
    drive(get_drive_line(qudit), gaussian(200 * pulse.ns, 0.02, 50 * pulse.ns))


@pulse.kernel
def _pair_train(qudits, rounds: int, amplitude: float):
    lines = [get_drive_line(q) for q in qudits]
    for _ in range(rounds):
        for line in lines:
            drive(line, gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns))


@pulse.classical(min_latency_ns=200, nominal_latency_ns=300, max_latency_ns=400, link="gpu")
def _decode(s: pulse.Bits) -> pulse.Bits:
    return [s[0]]


@pulse.kernel
def _feedback(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, gaussian(80, 0.05, 20.0))
    sync(d0, r0)
    m = readout(r0, square(500, 0.05))
    in_time, corrected = _decode.submit([m]).result(timeout=350 * pulse.ns)
    if in_time:
        if corrected[0]:
            drive(d0, square(20, 0.05))


@pulse.kernel
def _slow_amplitude(qudit, amplitude: float):
    drive(get_drive_line(qudit), gaussian(200 * pulse.ns, amplitude, 50 * pulse.ns))


def _slow():
    return _slow_x.lower(pulse.quantum_system("transmon_surface17").qudits[0])


def test_an_accuracy_is_a_positive_finite_number_without_dt_ns():
    lowered = _slow()
    with pytest.raises(pulse.InvalidValueError, match="both dt_ns and accuracy"):
        pulse.simulate(lowered, levels=2, dt_ns=0.2, accuracy=ACC)
    for accuracy in (0.0, -1e-8, math.inf, math.nan):
        with pytest.raises(pulse.InvalidValueError, match="accuracy must be"):
            pulse.simulate(lowered, levels=2, accuracy=accuracy)
    for accuracy in ("1e-8", True, [1e-8], complex(1e-8)):
        with pytest.raises(pulse.InvalidTypeError, match="accuracy must be"):
            pulse.simulate(lowered, levels=2, accuracy=accuracy)
    # A sweep checks it too, though its members keep the default step.
    with pytest.raises(pulse.InvalidValueError, match="accuracy must be"):
        pulse.simulate(
            _slow_amplitude,
            pulse.quantum_system("transmon_surface17").qudits[0],
            [0.01, 0.02],
            levels=2,
            accuracy=-1.0,
        )


def test_without_accuracy_the_step_is_the_schedule_step():
    # Left out, accuracy changes nothing: the result is bitwise the one at
    # the schedule step passed as dt_ns, and no stretch is estimated.
    lowered = _slow()
    schedule = _default_step(lowered, levels=2)
    _propagate.clear_cache()
    account = _reset_stretch_account()
    default = pulse.simulate(lowered, levels=2).density_matrix
    assert account.estimates == 0
    assert not _propagate._estimates and not _propagate._choices
    fixed = pulse.simulate(lowered, levels=2, dt_ns=schedule).density_matrix
    np.testing.assert_array_equal(default, fixed)
    chosen = pulse.simulate(lowered, levels=2, accuracy=1e-8).density_matrix
    assert not np.array_equal(default, chosen)


@pytest.mark.parametrize("dt_ns", [None, 0.05])
def test_a_simulate_inside_a_handler_is_not_given_the_accuracy(dt_ns):
    # A handler of an accuracy call simulates on its own terms: with its
    # own dt_ns, or none, it gets what it gets standalone, bitwise.
    lattice = pulse.quantum_system("transmon_lattice:3").qudits
    alone = pulse.simulate(_pair_train, lattice[:2], 4, 0.13, levels=2, dt_ns=dt_ns)
    chosen = pulse.simulate(_pair_train, lattice[:2], 4, 0.13, levels=2, accuracy=ACC)
    # The accuracy call itself does take a longer step here.
    assert not np.array_equal(alone.density_matrix, chosen.density_matrix)
    control = pulse.ControlSystem(
        links={"gpu": pulse.classical.Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50)}
    )
    call = pulse.compile(_feedback, control_system=control).lower(
        pulse.quantum_system("transmon_surface17").qudits[0]
    )
    inside = []

    def handler(bits):
        inside.append(
            pulse.simulate(_pair_train, lattice[:2], 4, 0.13, levels=2, dt_ns=dt_ns).density_matrix
        )
        return [bits[0]]

    pulse.simulate(call, levels=2, handlers={"_decode": handler}, accuracy=ACC)
    assert inside
    for found in inside:
        np.testing.assert_array_equal(found, alone.density_matrix)
