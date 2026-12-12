# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fill traced into a window is recorded, and written again for the next
window of the same qudit and length in the same trace (the second trace of a
centred fill included): every program is the one tracing the fill each time
gives."""

from __future__ import annotations

import importlib
import itertools
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import Coupling, DragPulse, PhysicalQudit

_windows = importlib.import_module("cudaq_pulse._idle_windows")

_X = DragPulse(duration_ns=32.0, sigma_ns=8.0, beta_ns=0.0)
_SYSTEM = pulse.quantum_system(
    name="fill-records",
    qudits={
        k: PhysicalQudit(k, 5.0e9 + 1.0e8 * k, 50.0, 30.0, calibrations={"x": _X}) for k in range(3)
    },
)
_Q = _SYSTEM.qudits
_FLIP = round(_X.duration_ns * _SYSTEM.clock_ghz)


def _program(kernel, rule, *args, schedule="alap"):
    compiled = pulse.compile(kernel, quantum_system=_SYSTEM, schedule=schedule)
    return compiled.replace_idle(rule).lower(*args)


def _seen(program):
    return (
        program.mlir(),
        program.export_to_controller(),
        [(w.qudit, w.start, w.end, w.filled, w.result) for w in program.idle_windows],
    )


def _outcome(make):
    try:
        return _seen(make())
    except pulse.PulseError as error:
        return (type(error).__name__, str(error))


def _with_and_without(monkeypatch, make):
    """What *make* gives (or the error it raises) with fill records and
    without them, and how many records were written."""
    written = []
    write = _windows._FillRecord.write

    def counted(self, tracer, builder):
        written.append(1)
        write(self, tracer, builder)

    with monkeypatch.context() as patch:
        patch.setattr(_windows._FillRecord, "write", counted)
        recorded = _outcome(make)
    with monkeypatch.context() as patch:
        patch.setattr(_windows._FillRecord, "finish", lambda self, tracer, builder: False)
        traced = _outcome(make)
    return recorded, traced, len(written)


def _flips(count, *, rolled=True, phase=0.0):
    @pulse.kernel
    def flips(qudit, window: int):
        line = get_drive_line(qudit)
        flip = line.get_calibration(pulse.gates.X)
        gap = (window - count * _FLIP) // count
        wait(line, gap // 2)
        if phase:
            shift_phase(line.tone, phase)
        if rolled:
            for _ in range(count - 1):
                drive(line, flip)
                wait(line, gap)
        else:
            for _ in range(count - 1):
                drive(line, square(_FLIP, 0.1))
                wait(line, gap)
        drive(line, flip)
        if phase:
            shift_phase(line.tone, -phase)
        wait(line, window - count * _FLIP - (count - 1) * gap - gap // 2)

    return flips


@pulse.kernel
def _rounds(a, b, c, rounds: int, idle: int):
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(40, 0.1))
        sync(da, db, dc, rb)
        wait(rb, idle)
        sync(da, db, dc, rb)
        readout(rb, square(200, 0.05))
        sync(da, db, dc, rb)


@pytest.mark.parametrize("align", ["center", "start", "end"])
@pytest.mark.parametrize("rolled", [True, False])
def test_a_recorded_fill_gives_the_program_tracing_it_gives(monkeypatch, align, rolled):
    rule = pulse.IdleReplacement(
        _flips(4, rolled=rolled, phase=0.3),
        threshold=8 * _FLIP,
        leading=True,
        trailing=True,
        align=align,
    )
    recorded, traced, written = _with_and_without(
        monkeypatch, lambda: _program(_rounds, rule, _Q[0], _Q[1], _Q[2], 3, 2000)
    )
    assert recorded == traced
    # A fill not aligned at the start is traced once to learn its length,
    # and then written.
    assert written > 0 or align == "start"


def test_a_fill_that_drives_another_qudit_is_traced_each_time(monkeypatch):
    neighbour = {_Q[0]: _Q[2]}

    @pulse.kernel
    def both(qudit, window: int):
        line = get_drive_line(qudit)
        other = get_drive_line(neighbour[qudit])
        drive(line, square(_FLIP, 0.1))
        drive(other, square(_FLIP, 0.1))
        wait(line, window - _FLIP)

    rule = pulse.IdleReplacement(both, threshold=8 * _FLIP, qudits=[_Q[0]])
    recorded, traced, written = _with_and_without(
        monkeypatch, lambda: _program(_rounds, rule, _Q[0], _Q[1], _Q[2], 2, 2000)
    )
    assert recorded == traced
    assert written == 0


def _random_program(seed: int):
    rng = random.Random(seed)
    steps = []
    for _ in range(rng.randrange(3, 10)):
        kind = rng.choice(("drive", "wait", "sync", "readout"))
        steps.append((kind, rng.randrange(3), 8 * rng.randrange(1, 200)))
    rounds = rng.choice((1, 2, 3))

    @pulse.kernel
    def program(a, b, c):
        lines = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
        r = get_readout_line(a)
        for _ in range(rounds):
            for kind, q, n in steps:
                if kind == "drive":
                    drive(lines[q], square(n, 0.1))
                elif kind == "wait":
                    wait(lines[q], n)
                elif kind == "readout":
                    sync(lines[0], r)
                    readout(r, square(n, 0.05))
                else:
                    sync(lines[0], lines[1], lines[2], r)

    rule = pulse.IdleReplacement(
        _flips(rng.choice((1, 2, 4)), rolled=rng.random() < 0.5, phase=rng.choice((0.0, 0.7))),
        threshold=8 * _FLIP * rng.choice((1, 2)),
        leading=rng.random() < 0.5,
        trailing=rng.random() < 0.5,
        align=rng.choice(("center", "start", "end")),
    )
    return program, rule, rng.choice(("alap", "asap"))


@pytest.mark.parametrize("seed", range(24))
def test_random_programs_are_the_same_with_fill_records(monkeypatch, seed):
    program, rule, schedule = _random_program(seed)

    def make():
        return _program(program, rule, _Q[0], _Q[1], _Q[2], schedule=schedule)

    recorded, traced, _ = _with_and_without(monkeypatch, make)
    assert recorded == traced


def test_a_fill_that_calls_what_may_change_is_traced_each_time(monkeypatch):
    # Each window takes the next amplitude: a record would repeat the first.
    amplitudes = itertools.cycle((0.1, 0.2, 0.3))

    @pulse.kernel
    def cycling(qudit, window: int):
        line = get_drive_line(qudit)
        lead = (window - _FLIP) // 2
        wait(line, lead)
        drive(line, square(_FLIP, next(amplitudes)))
        wait(line, window - _FLIP - lead)

    rule = pulse.IdleReplacement(cycling, threshold=8 * _FLIP, leading=True, trailing=True)

    def make():
        nonlocal amplitudes
        amplitudes = itertools.cycle((0.1, 0.2, 0.3))
        return _program(_rounds, rule, _Q[0], _Q[1], _Q[2], 3, 2000)

    recorded, traced, written = _with_and_without(monkeypatch, make)
    assert recorded == traced
    assert written == 0


_AMPLITUDES = [0.1]


@pulse.kernel
def _twice(a, b, c):
    # Two windows of one length on qudit 0, a host list changed between them.
    da, db = get_drive_line(a), get_drive_line(b)
    drive(db, square(1000, 0.1))
    sync(da, db)
    _AMPLITUDES.append(0.2)
    drive(db, square(1000, 0.1))
    sync(da, db)


def test_a_fill_that_reads_what_may_change_is_traced_each_time(monkeypatch):
    @pulse.kernel
    def latest(qudit, window: int):
        line = get_drive_line(qudit)
        lead = (window - _FLIP) // 2
        wait(line, lead)
        drive(line, square(_FLIP, _AMPLITUDES[-1]))
        wait(line, window - _FLIP - lead)

    rule = pulse.IdleReplacement(latest, threshold=8 * _FLIP, qudits=[_Q[0]])

    def make():
        _AMPLITUDES[:] = [0.1]
        return _program(_twice, rule, _Q[0], _Q[1], _Q[2])

    recorded, traced, written = _with_and_without(monkeypatch, make)
    assert recorded == traced
    assert written == 0


# Walsh functions as the sixteenths of the window where they change sign.
_WALSH = ((4, 12), (2, 6, 10, 14), (2, 4, 6, 10, 12, 14))
_STAGGERED = pulse.quantum_system(
    name="fill-records-stagger",
    qudits={
        k: PhysicalQudit(k, 5.0e9 + 1.0e8 * k, 50.0, 30.0, anharmonicity_hz=-2.0e8)
        for k in range(3)
    },
    couplings=[Coupling((0, 1), strength_hz=None), Coupling((1, 2), strength_hz=None)],
)


@pulse.kernel
def _walsh(qudit, window, colour):
    line = get_drive_line(qudit)
    at = 0
    for k in _WALSH[colour]:
        start = window * k // 16 - 20
        wait(line, start - at)
        drive(line, square(40, 0.1))
        at = start + 40
    wait(line, window - at)


@pulse.kernel
def _held_rounds(a, b, c):
    lines = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
    r = get_readout_line(a)
    for _ in range(3):
        for line in lines:
            drive(line, square(40, 0.1))
        sync(*lines, r)
        wait(r, 1600)
        sync(*lines, r)
        readout(r, square(200, 0.05))


def test_a_staggered_fill_is_recorded_per_qudit_window_and_colour(monkeypatch):
    # A staggered fill is centred: traced once to learn its length, written.
    rule = pulse.IdleReplacement(_walsh, threshold=400, stagger=True, trailing=True)
    q = _STAGGERED.qudits

    def make():
        compiled = pulse.compile(_held_rounds, quantum_system=_STAGGERED)
        return compiled.replace_idle(rule).lower(q[0], q[1], q[2])

    recorded, traced, written = _with_and_without(monkeypatch, make)
    assert recorded == traced
    assert "colour" in str(recorded[2])
    assert written > 0
