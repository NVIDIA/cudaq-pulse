# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement with several rules: ``replace_idle(rule_a, rule_b)``,
each on its own qudits, the windows found once and the program checked
once."""

from __future__ import annotations

import pickle

import cudaq_pulse as pulse
import pytest

from tests._handles import Q


@pulse.kernel
def three(a, b, c):
    """a and b idle from 40 to 3040 while c drives."""
    la = get_drive_line(a)
    lb = get_drive_line(b)
    lc = get_drive_line(c)
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))
    drive(lc, square(40, 0.1))
    sync(la, lb, lc)
    drive(lc, square(3000, 0.01))
    sync(la, lb, lc)
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))


@pulse.kernel
def flips(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 196)
    drive(line, square(40, 0.1))


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    for _ in range(4):
        drive(line, square(40, 0.2))
        wait(line, 100)


def _pulses(program):
    return sorted((e.kind, e.qudit, e.start, e.end) for e in program.schedule if e.kind != "wait")


def _rows(program):
    return [(w.qudit, w.start, w.end, w.filled, w.result) for w in program.idle_windows]


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_each_qudit_is_filled_by_its_own_rule(schedule):
    compiled = pulse.compile(three, schedule=schedule)
    rule_a = pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]], align="start")
    rule_b = pulse.IdleReplacement(echo, threshold=400, qudits=[Q[1]], align="end")
    both = compiled.replace_idle(rule_a, rule_b).lower(Q[0], Q[1], Q[2])
    alone_a = compiled.replace_idle(rule_a).lower(Q[0], Q[1], Q[2])
    alone_b = compiled.replace_idle(rule_b).lower(Q[0], Q[1], Q[2])
    plain = compiled.lower(Q[0], Q[1], Q[2])
    assert _rows(both) == [
        (0, 40, 3040, True, "filled by flips()"),
        (1, 40, 3040, True, "filled by echo()"),
    ]
    # Each rule writes what it writes alone; the kernel keeps its times.
    kernel = set(_pulses(plain))
    assert set(_pulses(both)) == set(_pulses(alone_a)) | set(_pulses(alone_b))
    assert kernel <= set(_pulses(both))
    assert both.duration == plain.duration


def test_each_rule_keeps_its_own_threshold():
    compiled = pulse.compile(three)
    both = compiled.replace_idle(
        pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]),
        pulse.IdleReplacement(echo, threshold=5000, qudits=[Q[1]]),
    ).lower(Q[0], Q[1], Q[2])
    # Q[1]'s idle of 3000 cycles is under its rule's threshold: no window.
    assert [(w.qudit, w.filled) for w in both.idle_windows] == [(0, True)]


def test_one_rule_is_as_before():
    compiled = pulse.compile(three)
    rule = pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]])
    idled = compiled.replace_idle(rule)
    assert idled._rule is rule
    assert repr(idled).endswith(f".replace_idle({rule!r})")


def test_several_rules_pickle_and_print():
    compiled = pulse.compile(three)
    rule_a = pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]])
    rule_b = pulse.IdleReplacement(echo, threshold=400, qudits=[Q[1]])
    idled = compiled.replace_idle(rule_a, rule_b)
    assert repr(idled).endswith(f".replace_idle({rule_a!r}, {rule_b!r})")
    again = pickle.loads(pickle.dumps(idled))
    assert _rows(again.lower(Q[0], Q[1], Q[2])) == _rows(idled.lower(Q[0], Q[1], Q[2]))


def test_a_qudit_named_by_two_rules_is_refused():
    compiled = pulse.compile(three)
    with pytest.raises(pulse.InvalidValueError, match="named by rule 1 and rule 2"):
        compiled.replace_idle(
            pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0], Q[1]]),
            pulse.IdleReplacement(echo, threshold=400, qudits=[Q[1]]),
        )


def test_with_several_rules_each_names_its_qudits():
    compiled = pulse.compile(three)
    with pytest.raises(pulse.InvalidValueError, match="rule 2 \\(echo\\) names no qudits"):
        compiled.replace_idle(
            pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]),
            pulse.IdleReplacement(echo, threshold=400),
        )


def test_a_rule_without_a_fill_is_given_alone():
    compiled = pulse.compile(three)
    with pytest.raises(pulse.InvalidValueError, match="rule 2 has no fill"):
        compiled.replace_idle(
            pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]),
            pulse.IdleReplacement(None, threshold=400, qudits=[Q[1]]),
        )


def test_a_staggered_rule_is_given_alone():
    compiled = pulse.compile(three)

    @pulse.kernel
    def coloured(qudit, window, colour):
        drive(get_drive_line(qudit), square(40, 0.1))

    with pytest.raises(pulse.UnsupportedError, match="staggered rule is given alone"):
        compiled.replace_idle(
            pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]),
            pulse.IdleReplacement(coloured, threshold=400, qudits=[Q[1]], stagger=True),
        )


def test_only_rules_are_taken():
    compiled = pulse.compile(three)
    with pytest.raises(pulse.InvalidTypeError, match="takes a pulse.IdleReplacement"):
        compiled.replace_idle(pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]), flips)


def test_a_replaced_kernel_takes_no_more_rules():
    compiled = pulse.compile(three)
    idled = compiled.replace_idle(pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]]))
    with pytest.raises(pulse.InvalidValueError, match="replaced already"):
        idled.replace_idle(pulse.IdleReplacement(echo, threshold=400, qudits=[Q[1]]))


@pulse.kernel
def held(a, b, c):
    """a and b idle from 40 to 3040 while c drives; both readout lines held."""
    la = get_drive_line(a)
    lb = get_drive_line(b)
    lc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))
    drive(lc, square(40, 0.1))
    sync(la, lb, lc, ra, rb)
    drive(lc, square(3000, 0.01))
    sync(la, lb, lc, ra, rb)
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))


@pulse.kernel
def reset(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40, 0.2))


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_a_rule_whose_fill_reads_out_beside_one_that_only_drives(schedule):
    compiled = pulse.compile(held, schedule=schedule)
    rule_a = pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]], align="start")
    rule_b = pulse.IdleReplacement(reset, threshold=400, qudits=[Q[1]], align="start")
    both = compiled.replace_idle(rule_a, rule_b).lower(Q[0], Q[1], Q[2])
    alone_a = compiled.replace_idle(rule_a).lower(Q[0], Q[1], Q[2])
    alone_b = compiled.replace_idle(rule_b).lower(Q[0], Q[1], Q[2])
    plain = compiled.lower(Q[0], Q[1], Q[2])
    assert _rows(both) == [
        (0, 40, 3040, True, "filled by flips()"),
        (1, 40, 3040, True, "filled by reset()"),
    ]
    assert set(_pulses(both)) == set(_pulses(alone_a)) | set(_pulses(alone_b))
    assert set(_pulses(plain)) <= set(_pulses(both))
    assert both.duration == plain.duration
    # The reset's readout is a readout of the program.
    assert sum(e.kind == "readout" for e in both.schedule) == 1
