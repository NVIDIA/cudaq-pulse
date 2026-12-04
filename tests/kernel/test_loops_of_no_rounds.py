# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A ``for ... in range(...)`` loop of no rounds leaves nothing in the
program, also where the compilation keeps every loop one loop
(``unroll_threshold=0``, ``loop_exit="run_out"``).

The reference is the loop written out, which is no code at all: each
kernel here compiles to the same module, byte for byte, kept and written
out, under every schedule, so that it lists the same lines, exports the
same controller program and simulates the same. The names the body binds
hold after the loop what they held before it, as in Python. The body is
not traced: what a trace of it did (a ``print``, a second read of a
property) does not happen, and nothing in it is refused.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

from tests._ir import python_ir

QS = pulse.quantum_system(
    name="no-rounds-pair",
    qudits={
        i: PhysicalQudit(
            i,
            5.0e9 + 0.2e9 * i,
            0.0,
            0.0,
            anharmonicity_hz=-300e6,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for i in range(2)
    },
)
Q = QS.qudits
SCHEDULES = ("asap", "alap", "rcp", "alap_rcp")
# The two compilations that keep every loop one loop.
KEPT = ({"unroll_threshold": 0}, {"loop_exit": "run_out"})
WRITTEN_OUT = {"unroll_threshold": 10**6}
PLUS = np.array([1, 1]) / np.sqrt(2)


def lowered(kernel, *args, **options):
    return pulse.compile(kernel, quantum_system=QS, **options).lower(Q[0], *args)


def same_program(kernel, *args):
    """*kernel* kept is the program *kernel* written out is: the module
    with and without passes, the scheduled events, both controller exports
    and the simulation. Returns the program written out under ``asap``."""
    first = None
    for schedule in SCHEDULES:
        want = lowered(kernel, *args, schedule=schedule, **WRITTEN_OUT)
        first = first or want
        for options in KEPT:
            got = lowered(kernel, *args, schedule=schedule, **options)
            assert "scf.for" not in got.mlir()
            assert got.mlir() == want.mlir()
            assert got.schedule == want.schedule
            for version in (1, 2):
                assert got.export_to_controller(version=version) == want.export_to_controller(
                    version=version
                )
            raw = lowered(kernel, *args, passes=(), **options).mlir()
            assert raw == lowered(kernel, *args, passes=(), **WRITTEN_OUT).mlir()
    for options in KEPT:
        got = pulse.simulate(lowered(kernel, *args, **options), initial_state=PLUS, levels=2)
        want = pulse.simulate(lowered(kernel, *args, **WRITTEN_OUT), initial_state=PLUS, levels=2)
        assert [(b.levels, b.probability) for b in got.branches] == [
            (b.levels, b.probability) for b in want.branches
        ]
        np.testing.assert_array_equal(got.density_matrix, want.density_matrix)
    return first


def drives(low):
    """(start, length, amplitude, phase, frequency) of each drive of the
    /1 export, with the readouts its conditions name."""
    return [
        (
            e["start_cycles"],
            e["duration_cycles"],
            e["amplitude"]["re"],
            e["phase_rad"],
            e["frequency_hz"],
            [(c["readouts"], c["arm"]) for c in e["conditions"]],
        )
        for e in low.export_to_controller()["events"]
        if e["kind"] == "drive"
    ]


@pulse.kernel
def a_line_only_the_loop_uses(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        drive(d, square(40, 0.1))


def test_a_kept_loop_of_no_rounds_lists_no_line_of_its_body():
    low = same_program(a_line_only_the_loop_uses)
    for options in KEPT:
        kept = lowered(a_line_only_the_loop_uses, **options)
        # The drive line was listed, and the readout line numbered after it.
        assert [(e.kind, e.line) for e in kept.schedule] == [("readout", 0)]
        for version in (1, 2):
            lines = kept.export_to_controller(version=version)["lines"]
            assert [(line["line"], line["role"]) for line in lines] == [(0, "readout")]
    assert [(e.kind, e.line) for e in low.schedule] == [("readout", 0)]


@pulse.kernel
def a_result_made_again_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    f = readout(r, square(200, 0.051))
    sync(d, r)
    if f:
        for _ in range(0):
            m = readout(r, square(200, 0.052))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


def test_a_kept_loop_of_no_rounds_in_an_arm_leaves_the_result_the_first_readout_gave():
    low = same_program(a_result_made_again_in_an_arm)
    # The drive is on the first readout's result: the if gives none.
    assert [d[-1] for d in drives(low)] == [[([0], True)]]
    for options in KEPT:
        kept = lowered(a_result_made_again_in_an_arm, **options)
        sim = pulse.simulate(kept, initial_state=PLUS, levels=2)
        assert sorted((b.levels, round(b.probability, 9)) for b in sim.branches) == [
            ((0, 0), 0.5),
            ((1, 1), 0.5),
        ]


@pulse.kernel
def python_values(q):
    d = get_drive_line(q)
    amplitude = 0.1
    more = 3
    for _ in range(0):
        amplitude = amplitude + 0.1
        more = 7
        drive(d, square(40, amplitude))
    drive(d, square(40 + more, amplitude))


@pulse.kernel
def a_result_made_again(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        sync(d, r)
        if m:
            drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def a_result_held_twice(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    old = m
    for _ in range(0):
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))
    if old:
        drive(d, square(40, 0.3))


@pulse.kernel
def two_results_exchanged(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    f = readout(r, square(200, 0.052))
    for _ in range(0):
        m, f = f, m
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))
    else:
        drive(d, square(40, 0.15))
    if f:
        drive(d, square(40, 0.3))


@pulse.kernel
def tone_changes(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.25)
    for _ in range(0):
        shift_phase(d.tone, 0.5)
        shift_frequency(d.tone, 1.0e6)
        set_phase(d.tone, 0.75)
        set_frequency(d.tone, 5.1e9)
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


@pulse.kernel
def a_python_break(q):
    d = get_drive_line(q)
    amplitude = 0.1
    for _ in range(0):
        drive(d, square(40, 0.2))
        amplitude = 0.3
        break
    drive(d, square(40, amplitude))


@pulse.kernel
def an_else_of_the_loop(q):
    d = get_drive_line(q)
    amplitude = 0.1
    for _ in range(0):
        drive(d, square(40, 0.2))
    else:
        amplitude = 0.3
    drive(d, square(40, amplitude))


@pulse.kernel
def a_loop_in_it(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        for _ in range(3):
            sync(d, r)
            drive(d, square(40, 0.2))
            m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def a_loop_of_no_rounds_in_it(q):
    d = get_drive_line(q)
    for _ in range(0):
        for _ in range(0):
            drive(d, square(40, 0.2))
    drive(d, square(40, 0.3))


@pulse.kernel
def two_of_them(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        m = readout(r, square(200, 0.051))
    for _ in range(0):
        sync(d, r)
        if m:
            drive(d, square(40, 0.2))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def the_loop_variable(q):
    d = get_drive_line(q)
    i = 5
    for i in range(0):  # noqa: B007
        drive(d, square(40, 0.2))
    drive(d, square(40 + i, 0.1))


@pulse.kernel
def a_list_of_lines(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    lines = [d, r]
    for _ in range(0):
        drive(lines[0], square(40, 0.2))
        lines[0] = lines[0]
    drive(lines[0], square(40, 0.1))
    readout(lines[1], square(200, 0.05))


@pulse.kernel
def a_line_taken_in_the_body(q):
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        d = get_drive_line(q)
        drive(d, square(40, 0.2))
    d = get_drive_line(q)
    drive(d, square(40, 0.1))


@pulse.kernel
def rounds(q, n):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        shift_phase(d.tone, 0.5)
        drive(d, square(40, 0.2))
        sync(d, r)
        readout(r, square(200, 0.051))


@pulse.kernel
def a_called_kernel(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    sync(d, r)
    rounds(q, 0)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def counts_that_come_to_none(q):
    d = get_drive_line(q)
    pulses = []
    for _ in range(len(pulses)):
        drive(d, square(40, 0.2))
    for _ in range(3, 3):
        drive(d, square(40, 0.2))
    for _ in range(5, 2):
        drive(d, square(40, 0.2))
    for _ in range(0, -4, 2):
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


# With the drives the kernel makes when it runs as plain Python: (length,
# amplitude, phase, frequency above 5 GHz, the readout it is on or None).
NAMES_AFTER = [
    (python_values, [(43, 0.1, 0.0, 0.0, None)]),
    (a_result_made_again, [(40, 0.1, 0.0, 0.0, 0)]),
    (a_result_held_twice, [(40, 0.1, 0.0, 0.0, 0), (40, 0.3, 0.0, 0.0, 0)]),
    (
        two_results_exchanged,
        [(40, 0.1, 0.0, 0.0, 0), (40, 0.15, 0.0, 0.0, 0), (40, 0.3, 0.0, 0.0, 1)],
    ),
    (tone_changes, [(40, 0.1, 0.25, 0.0, None)]),
    (a_python_break, [(40, 0.1, 0.0, 0.0, None)]),
    (an_else_of_the_loop, [(40, 0.3, 0.0, 0.0, None)]),
    (a_loop_in_it, [(40, 0.3, 0.0, 0.0, 0)]),
    (a_loop_of_no_rounds_in_it, [(40, 0.3, 0.0, 0.0, None)]),
    (two_of_them, [(40, 0.3, 0.0, 0.0, 0)]),
    (the_loop_variable, [(45, 0.1, 0.0, 0.0, None)]),
    (a_list_of_lines, [(40, 0.1, 0.0, 0.0, None)]),
    (a_line_taken_in_the_body, [(40, 0.1, 0.0, 0.0, None)]),
    (a_called_kernel, [(40, 0.1, 0.0, 0.0, 0)]),
    (counts_that_come_to_none, [(40, 0.1, 0.0, 0.0, None)]),
]


@pytest.mark.parametrize(
    ("kernel", "driven"), NAMES_AFTER, ids=lambda v: getattr(v, "__name__", None)
)
def test_names_hold_after_a_kept_loop_of_no_rounds_what_they_held_before_it(kernel, driven):
    low = same_program(kernel)
    got = [
        (
            length,
            amplitude,
            phase,
            frequency - 5.0e9,
            conditions[0][0][0] if conditions else None,
        )
        for _, length, amplitude, phase, frequency, conditions in drives(low)
    ]
    assert sorted(got, key=repr) == sorted(driven, key=repr)


@pulse.kernel
def rounds_given_at_the_call(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(n):
        sync(d, r)
        shift_phase(d.tone, 0.5)
        if m:
            drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


def test_a_count_of_no_rounds_given_at_the_call_is_the_same_program():
    low = same_program(rounds_given_at_the_call, 0)
    assert [d[1:5] for d in drives(low)] == [(40, 0.1, 0.0, 5.0e9)]
    # Compiled ahead of the count, and given it afterwards.
    for options in KEPT:
        ahead = pulse.compile(
            rounds_given_at_the_call, quantum_system=QS, schedule="asap", **options
        )
        assert ahead.lower(Q[0], 0).mlir() == low.mlir()
        assert "scf.for" in ahead.lower(Q[0], 2).mlir()


@pulse.kernel
def left_at_run_time(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        sync(d, r)
        if m:
            break
        drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


def test_a_loop_of_no_rounds_that_would_be_left_at_run_time_is_no_loop():
    # Also without ``loop_exit=``, which a loop with rounds that is left at
    # an if on a result needs: the if is never traced.
    low = same_program(left_at_run_time)
    for options in (*KEPT, {"loop_exit": "run_out", "unroll_threshold": 0}, {}):
        got = lowered(left_at_run_time, schedule="asap", **options)
        assert got.mlir() == low.mlir()
        assert "pulse.leave_if" not in got.mlir()
    assert [d[1:5] + (d[5][0][0],) for d in drives(low)] == [(40, 0.1, 0.0, 5.0e9, [0])]


@pulse.kernel
def a_budget_given_at_the_call(q, tries: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(tries):
        sync(d, r)
        if not m:
            break
        drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


def test_a_budget_of_no_rounds_given_at_the_call_runs_nothing():
    low = same_program(a_budget_given_at_the_call, 0)
    assert [d[1:5] + (d[5][0][0],) for d in drives(low)] == [(40, 0.1, 0.0, 5.0e9, [0])]
    ahead = pulse.compile(a_budget_given_at_the_call, quantum_system=QS, loop_exit="run_out")
    assert ahead.lower(Q[0], 0).mlir() == low.mlir()
    # With rounds it is a loop that may be left: two more readouts.
    assert len(ahead.lower(Q[0], 2).schedule) > len(low.schedule)


@pulse.kernel
def inside_a_kept_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(3):
        sync(d, r)
        drive(d, square(40, 0.1))
        for _ in range(0):
            drive(d, square(40, 0.2))
            m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def the_kept_loop_alone(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(3):
        sync(d, r)
        drive(d, square(40, 0.1))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


def test_a_loop_of_no_rounds_inside_a_kept_loop_leaves_the_kept_loop_alone():
    for schedule in SCHEDULES:
        for options in KEPT:
            got = lowered(inside_a_kept_loop, schedule=schedule, **options)
            want = lowered(the_kept_loop_alone, schedule=schedule, **options)
            # The modules differ in their names only.
            assert got.mlir().count("scf.for") == 1
            assert got.mlir().replace("inside_a_kept_loop", "the_kept_loop_alone") == want.mlir()
            events = got.export_to_controller(version=2)["events"]
            assert events == want.export_to_controller(version=2)["events"]


@pulse.kernel
def another_qudits_line(q0, q1):
    d = get_drive_line(q0)
    for _ in range(0):
        other = get_drive_line(q1)
        drive(other, square(16, 0.05))
    drive(d, square(16, 0.05))


def test_no_line_is_taken_for_a_kept_loop_of_no_rounds():
    want = pulse.compile(another_qudits_line, quantum_system=QS, **WRITTEN_OUT).lower(Q[0], Q[1])
    for options in KEPT:
        compiled = pulse.compile(another_qudits_line, quantum_system=QS, **options)
        got = compiled.lower(Q[0], Q[1])
        # The line was taken ahead of the loop, for the body traced again.
        assert got.mlir().count("pulse.get_drive_line") == 1
        assert got.mlir() == want.mlir()
        raw = pulse.compile(another_qudits_line, quantum_system=QS, passes=(), **options)
        assert raw.lower(Q[0], Q[1]).mlir().count("pulse.get_drive_line") == 1
        assert pulse.simulate(got, levels=2).density_matrix.shape == (
            pulse.simulate(want, levels=2).density_matrix.shape
        )


def test_the_traced_ops_hold_no_loop_of_no_rounds():
    for kernel, _ in NAMES_AFTER:
        kinds = [op.kind for op in python_ir(kernel, Q[0], unroll_threshold=0).ops]
        assert "scf.for" not in kinds
        assert kinds == [op.kind for op in python_ir(kernel, Q[0], unroll_threshold=10**6).ops]


class Reads:
    """An amplitude that counts how often a trace reads it."""

    count = 0

    @property
    def amplitude(self):
        Reads.count += 1
        return 0.1


READS = Reads()


def read_once(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        drive(d, square(40, READS.amplitude))


def read_with_a_line_taken(q):
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        d = get_drive_line(q)
        drive(d, square(40, READS.amplitude))


def read_with_a_name_rebound(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        sync(d, r)
        m = readout(r, square(200, READS.amplitude))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


def read_inside_a_loop_with_rounds(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(40, 0.2))
        for _ in range(0):
            drive(d, square(40, READS.amplitude))


def read_in_an_arm(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    sync(d, r)
    if m:
        for _ in range(0):
            drive(d, square(40, READS.amplitude))


def read_in_two_rounds(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(2):
        drive(d, square(40, READS.amplitude))


def reads(function, **options):
    Reads.count = 0
    lowered(pulse.kernel(function), **options)
    return Reads.count


@pytest.mark.parametrize(
    "function",
    [
        read_once,
        read_with_a_line_taken,
        read_with_a_name_rebound,
        read_inside_a_loop_with_rounds,
        read_in_an_arm,
    ],
    ids=lambda v: v.__name__,
)
def test_the_body_of_a_loop_of_no_rounds_is_not_traced(function):
    # No trace of the body reads the amplitude. It is read once where the
    # kernel's code names it, whether or not that place is traced, as at
    # the default options and written out; each trace of the place reads it
    # once more.
    assert reads(read_in_two_rounds, **WRITTEN_OUT) == 1 + 2
    assert reads(read_in_two_rounds, unroll_threshold=0) == 1 + 1
    for options in (*KEPT, WRITTEN_OUT, {}):
        assert reads(function, **options) == 1


@pulse.kernel
def a_subscript_of_an_empty_list(q):
    d = get_drive_line(q)
    amplitudes = []
    for _ in range(len(amplitudes)):
        drive(d, square(40, amplitudes[0]))
    drive(d, square(40, 0.1))


@pulse.kernel
def a_name_bound_nowhere(q):
    d = get_drive_line(q)
    for _ in range(0):
        drive(d, square(40, never_bound))  # noqa: F821
    drive(d, square(40, 0.1))


@pulse.kernel
def a_line_under_a_second_name(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        e = get_drive_line(q)
        drive(e, square(40, 0.17))
        d = e
    drive(d, square(40, 0.1))


@pytest.mark.parametrize(
    "kernel",
    [a_subscript_of_an_empty_list, a_name_bound_nowhere, a_line_under_a_second_name],
    ids=lambda v: v.__name__,
)
def test_nothing_in_the_body_of_a_loop_of_no_rounds_is_refused(kernel):
    # What a trace of the body would refuse is not met, as in Python and as
    # at the default options.
    low = same_program(kernel)
    assert lowered(kernel, schedule="asap").mlir() == low.mlir()
    assert [d[1:3] for d in drives(low)] == [(40, 0.1)]


def prints(q):
    d = get_drive_line(q)
    for _ in range(0):
        print("the body of a loop of no rounds")
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


def test_a_print_in_the_body_of_a_loop_of_no_rounds_prints_nothing(capsys):
    for options in (*KEPT, WRITTEN_OUT, {}):
        lowered(pulse.kernel(prints), **options)
        assert capsys.readouterr().out == ""


@pulse.kernel
def between_two_equal_drives(q):
    d = get_drive_line(q)
    drive(d, square(16, 0.1))
    for _ in range(0):
        drive(d, square(40, 0.2))
    drive(d, square(16, 0.1))


def test_two_equal_drives_around_a_kept_loop_of_no_rounds_are_listed_as_one():
    # The pulses and their times were the same before; the kept loop between
    # them listed them as two events of 16 cycles.
    low = same_program(between_two_equal_drives)
    assert [d[:3] for d in drives(low)] == [(0, 32, 0.1)]


@pulse.kernel
def one_round(q):
    d = get_drive_line(q)
    for _ in range(1):
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


def test_a_loop_of_one_round_stays_one_loop_where_every_loop_is_kept():
    # Only a loop of no rounds is no loop: one round is above a threshold of 0.
    for options in KEPT:
        assert lowered(one_round, passes=(), **options).mlir().count("scf.for") == 1
    assert "scf.for" not in lowered(one_round, passes=(), **WRITTEN_OUT).mlir()
    assert [d[:3] for d in drives(lowered(one_round, **KEPT[0]))] == [
        d[:3] for d in drives(lowered(one_round, **WRITTEN_OUT))
    ]
