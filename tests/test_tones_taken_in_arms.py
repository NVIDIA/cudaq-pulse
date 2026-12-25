# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tone first taken in an arm of an if, and again after the if.

A coupling line's tone (``line.tone``) and a drive line's tone of another
transition (``line.tones[(1, 2)]``) are made where the kernel first takes
them. Taken first in an arm and again after the if, in the other arm or in
a later round of a loop, the tone is taken as a line is fetched there
(kernel/_arm_lines.py): it is made before the outermost if around the
take, and every if yields it, so that a change of it in an arm holds after
the if. The program is the one whose kernel takes the tone before the if,
``t = c.tone``: the same module, schedule and simulation, which ``load``
takes back."""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    shift_phase,
    square,
    sync,
)

from tests import test_load_coupling_lines as loads
from tests.test_load_schedule import unscheduled

POLICIES = ("asap", "alap")


@pulse.kernel
def pump_after(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    if m:
        shift_phase(c.tone, 0.7)
        drive(c, square(16, 0.7), tone=c.tone)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def pump_after_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    t = c.tone
    if m:
        shift_phase(t, 0.7)
        drive(c, square(16, 0.7), tone=t)
    drive(c, square(16, 0.3), tone=t)


@pulse.kernel
def both_arms(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    if m:
        shift_phase(c.tone, 0.7)
        drive(c, square(16, 0.7), tone=c.tone)
    else:
        shift_phase(c.tone, -0.4)
        drive(c, square(16, 0.2), tone=c.tone)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def both_arms_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    t = c.tone
    if m:
        shift_phase(t, 0.7)
        drive(c, square(16, 0.7), tone=t)
    else:
        shift_phase(t, -0.4)
        drive(c, square(16, 0.2), tone=t)
    drive(c, square(16, 0.3), tone=t)


@pulse.kernel
def if_not(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    if not m:
        shift_frequency(c.tone, 1.0e5)
    sync(c, r)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def if_not_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    t = c.tone
    if not m:
        shift_frequency(t, 1.0e5)
    sync(c, r)
    drive(c, square(16, 0.3), tone=t)


@pulse.kernel
def nested(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    if m:
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(c.tone, 0.7)
            drive(c, square(16, 0.7), tone=c.tone)
        sync(c, r)
        drive(c, square(16, 0.5), tone=c.tone)
    sync(c, r)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def nested_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    m = readout(r, square(100, 0.05))
    t = c.tone
    if m:
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(t, 0.7)
            drive(c, square(16, 0.7), tone=t)
        sync(c, r)
        drive(c, square(16, 0.5), tone=t)
    sync(c, r)
    drive(c, square(16, 0.3), tone=t)


@pulse.kernel
def ef_tone(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    m = readout(r, square(100, 0.05))
    if m:
        shift_phase(d.tones[(1, 2)], 0.7)
    sync(d, r)
    drive(d, square(16, 0.3), tone=d.tones[(1, 2)])


@pulse.kernel
def ef_tone_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    m = readout(r, square(100, 0.05))
    t = d.tones[(1, 2)]
    if m:
        shift_phase(t, 0.7)
    sync(d, r)
    drive(d, square(16, 0.3), tone=t)


@pulse.kernel
def named_in_both_arms(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    m = readout(r, square(100, 0.05))
    if m:
        upper = d.tones[(1, 2)]
    else:
        upper = d.tones[(1, 2)]
        shift_phase(upper, 0.5)
    sync(d, r)
    if readout(r, square(100, 0.05)):
        drive(d, square(16, 0.3), tone=d.tones[(1, 2)])
    drive(d, square(16, 0.3), tone=upper)


@pulse.kernel
def named_in_both_arms_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    m = readout(r, square(100, 0.05))
    t = d.tones[(1, 2)]
    if m:
        upper = t
    else:
        upper = t
        shift_phase(upper, 0.5)
    sync(d, r)
    if readout(r, square(100, 0.05)):
        drive(d, square(16, 0.3), tone=t)
    drive(d, square(16, 0.3), tone=upper)


@pulse.kernel
def kept_loop_lazy(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    for _ in range(4):
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(c.tone, 0.7)
            drive(c, square(16, 0.7), tone=c.tone)
        else:
            drive(c, square(16, 0.1), tone=c.tone)


@pulse.kernel
def kept_loop_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    t = c.tone
    for _ in range(4):
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(t, 0.7)
            drive(c, square(16, 0.7), tone=t)
        else:
            drive(c, square(16, 0.1), tone=t)


@pulse.kernel
def written_out_loop(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    for i in range(3):
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(c.tone, 0.7)
            drive(c, square(16, 0.7), tone=c.tone)
        if i == 1:
            drive(c, square(16, 0.2), tone=c.tone)


@pulse.kernel
def written_out_loop_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    t = c.tone
    for i in range(3):
        sync(c, r)
        if readout(r, square(100, 0.05)):
            shift_phase(t, 0.7)
            drive(c, square(16, 0.7), tone=t)
        if i == 1:
            drive(c, square(16, 0.2), tone=t)


@pulse.kernel
def ef_kept_loop(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    for _ in range(3):
        sync(d, r)
        if readout(r, square(100, 0.05)):
            shift_phase(d.tones[(1, 2)], 0.7)
        sync(d, r)
        drive(d, square(16, 0.3), tone=d.tones[(1, 2)])


@pulse.kernel
def ef_kept_loop_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    t = d.tones[(1, 2)]
    for _ in range(3):
        sync(d, r)
        if readout(r, square(100, 0.05)):
            shift_phase(t, 0.7)
        sync(d, r)
        drive(d, square(16, 0.3), tone=t)


@pulse.kernel
def elif_then_after(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    m1 = readout(r, square(100, 0.05))
    sync(c, r)
    m2 = readout(r, square(100, 0.05))
    if m1:
        shift_phase(c.tone, 0.7)
    elif m2:
        shift_phase(c.tone, 0.2)
    sync(c, r)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def elif_then_after_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    m1 = readout(r, square(100, 0.05))
    sync(c, r)
    m2 = readout(r, square(100, 0.05))
    t = c.tone
    if m1:
        shift_phase(t, 0.7)
    elif m2:
        shift_phase(t, 0.2)
    sync(c, r)
    drive(c, square(16, 0.3), tone=t)


@pulse.kernel
def name_moved_on(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    sync(c, r)
    if readout(r, square(100, 0.05)):
        u = c.tone
        drive(c, square(16, 0.5), tone=u)
    else:
        u = c.tone
        shift_phase(u, 0.4)
    shift_phase(u, 0.1)
    sync(c, r)
    drive(c, square(16, 0.3), tone=c.tone)


@pulse.kernel
def name_moved_on_taken_before(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    t = c.tone
    sync(c, r)
    if readout(r, square(100, 0.05)):
        u = t
        drive(c, square(16, 0.5), tone=u)
    else:
        u = t
        shift_phase(u, 0.4)
    shift_phase(u, 0.1)
    sync(c, r)
    drive(c, square(16, 0.3), tone=t)


def _retake(d):
    return d.tones[(1, 2)]


@pulse.kernel
def two_names_and_a_helper(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    if readout(r, square(100, 0.05)):
        upper = d.tones[(1, 2)]
        v = upper
    else:
        upper = d.tones[(1, 2)]
        shift_phase(upper, 0.5)
        v = upper
    sync(d, r)
    drive(d, square(16, 0.3), tone=_retake(d))
    shift_phase(v, 0.2)
    drive(d, square(16, 0.3), tone=upper)


@pulse.kernel
def two_names_and_a_helper_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    t = d.tones[(1, 2)]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        upper = t
        v = upper
    else:
        upper = t
        shift_phase(upper, 0.5)
        v = upper
    sync(d, r)
    drive(d, square(16, 0.3), tone=t)
    shift_phase(v, 0.2)
    drive(d, square(16, 0.3), tone=upper)


@pulse.kernel
def old_name_in_one_arm(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    sync(d, r)
    if readout(r, square(100, 0.05)):
        x = d.tones[(1, 2)]
        y = x
    else:
        x = d.tones[(1, 2)]
        y = x
        shift_phase(x, 0.4)
    shift_phase(y, 0.1)
    drive(d, square(16, 0.3), tone=x)


@pulse.kernel
def old_name_in_one_arm_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    t = d.tones[(1, 2)]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        x = t
        y = x
    else:
        x = t
        y = x
        shift_phase(x, 0.4)
    shift_phase(y, 0.1)
    drive(d, square(16, 0.3), tone=x)


@pulse.kernel
def list_place_in_both_arms(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    ts = [d.tone]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        ts[0] = d.tones[(1, 2)]
    else:
        x = d.tones[(1, 2)]
        ts[0] = x
        shift_phase(x, 0.4)
    shift_phase(ts[0], 0.1)
    sync(d, r)
    drive(d, square(16, 0.3), tone=d.tones[(1, 2)])


@pulse.kernel
def list_place_in_both_arms_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    ts = [d.tone]
    t = d.tones[(1, 2)]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        ts[0] = t
    else:
        x = t
        ts[0] = x
        shift_phase(x, 0.4)
    shift_phase(ts[0], 0.1)
    sync(d, r)
    drive(d, square(16, 0.3), tone=t)


@pulse.kernel
def two_list_places(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    ts = [d.tone, d.tone]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        ts[0] = d.tones[(1, 2)]
        ts[1] = ts[0]
        shift_phase(ts[0], 0.3)
    else:
        ts[1] = d.tones[(1, 2)]
        ts[0] = ts[1]
    shift_phase(ts[1], 0.1)
    sync(d, r)
    drive(d, square(16, 0.3), tone=ts[0])


@pulse.kernel
def two_list_places_taken_before(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    ts = [d.tone, d.tone]
    t = d.tones[(1, 2)]
    sync(d, r)
    if readout(r, square(100, 0.05)):
        ts[0] = t
        ts[1] = ts[0]
        shift_phase(ts[0], 0.3)
    else:
        ts[1] = t
        ts[0] = ts[1]
    shift_phase(ts[1], 0.1)
    sync(d, r)
    drive(d, square(16, 0.3), tone=ts[0])


PAIRS = [
    (pump_after, pump_after_taken_before),
    (both_arms, both_arms_taken_before),
    (if_not, if_not_taken_before),
    (nested, nested_taken_before),
    (ef_tone, ef_tone_taken_before),
    (named_in_both_arms, named_in_both_arms_taken_before),
    (kept_loop_lazy, kept_loop_taken_before),
    (ef_kept_loop, ef_kept_loop_taken_before),
]
IDS = [lazy.__name__ for lazy, _ in PAIRS]
# The tone made before the first round's if, or before an outer if, where
# the kernel that takes it before makes it earlier: the same schedule and
# simulation.
ALIKE = [
    *PAIRS,
    (written_out_loop, written_out_loop_taken_before),
    # A take inside an if of the other arm; a name moved on before the tone
    # is taken again; two names on the tone and a take in a helper.
    (elif_then_after, elif_then_after_taken_before),
    (name_moved_on, name_moved_on_taken_before),
    (two_names_and_a_helper, two_names_and_a_helper_taken_before),
    # A name that holds the tone's older value in the arm that changed it.
    (old_name_in_one_arm, old_name_in_one_arm_taken_before),
    (list_place_in_both_arms, list_place_in_both_arms_taken_before),
    # Two list places that hold one tone after the if: one result.
    (two_list_places, two_list_places_taken_before),
]


def compiled(kernel, policy="asap"):
    control, _ = loads.machines("undelayed")
    return loads.compiled_on(kernel, control, policy)


def program(lowered) -> str:
    """The module as text, its name left out."""
    return re.sub(r"^module @\w+", "module", lowered.mlir(), count=1)


def simulated(lowered) -> np.ndarray:
    """The state after *lowered* from an even mix of the levels of the
    qudits it drives."""
    n = 12 if "pulse.coupling_lines" in lowered.mlir() else 4
    psi = np.full(n, 1 / np.sqrt(n), complex)
    rho = np.outer(psi, psi.conj())
    return np.asarray(pulse.simulate(lowered, initial_state=rho).density_matrix)


def starts(lowered) -> list:
    return re.findall(r"(pulse\.\w+) [^\n]*start_cycles = (\d+)", lowered.mlir())


def coupling_tones(lowered) -> int:
    return len(re.findall(r"pulse\.tone [^\n]*pulse\.coupling_tone", lowered.mlir()))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("lazy", "taken_before"), PAIRS[:2], ids=IDS[:2])
def test_a_tone_first_taken_in_an_arm_is_the_tone_taken_before_the_if(lazy, taken_before, policy):
    """The same module as the kernel that takes the tone just before the if:
    the tone is made once, before the if, which yields it."""
    assert program(compiled(lazy, policy)) == program(compiled(taken_before, policy))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("lazy", "taken_before"), PAIRS[2:], ids=IDS[2:])
def test_a_tone_first_taken_in_an_arm_of_any_if_is_the_tone_taken_before_it(
    lazy, taken_before, policy
):
    """In the other arm, under ``not``, in an inner if, a drive line's tone
    of another transition, bound to a name in both arms and taken again in
    a later if, and in a kept loop: the same module as the kernel that
    takes the tone before the if or loop."""
    assert program(compiled(lazy, policy)) == program(compiled(taken_before, policy))


@pytest.mark.parametrize(("lazy", "taken_before"), ALIKE, ids=[lazy.__name__ for lazy, _ in ALIKE])
def test_a_change_of_a_tone_first_taken_in_an_arm_holds_after_the_if(lazy, taken_before):
    """The change an arm makes holds after the if and in later rounds: the
    schedule and the simulation are the ones of the kernel that takes the
    tone before."""
    got, want = compiled(lazy), compiled(taken_before)
    assert list(got.schedule) == list(want.schedule)
    assert starts(got) == starts(want)
    assert np.abs(simulated(got) - simulated(want)).max() <= 1e-12


@pytest.mark.parametrize(
    "kernel",
    [
        pump_after,
        both_arms,
        nested,
        kept_loop_lazy,
        written_out_loop,
        elif_then_after,
        name_moved_on,
    ],
    ids=lambda k: k.__name__,
)
def test_a_program_whose_arm_first_takes_a_coupling_tone_loads(kernel):
    """One tone of the coupling line, made before the if: ``load`` takes the
    program back as compiled."""
    control, _ = loads.machines("undelayed")
    lowered = loads.compiled_on(kernel, control, "asap")
    assert coupling_tones(lowered) == 1
    text, qudits = loads.as_written(lowered)
    loaded = pulse.load(
        unscheduled(text), entry="main", qudits=qudits, control_system=control, schedule="asap"
    )
    loads.assert_same(loaded, lowered)


def test_a_kept_loop_whose_arm_first_takes_the_tone_stays_kept_and_carries_it():
    """The loop stays one body, the tone taken before it and carried round
    to round, as where the kernel takes it before the loop."""
    lazy = compiled(kept_loop_lazy)
    assert program(lazy) == program(compiled(kept_loop_taken_before))
