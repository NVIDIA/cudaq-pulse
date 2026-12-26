# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``call(name, *qudits, **values)``: a kernel runs a calibration definition
of its quantum system by name.

A kernel that calls the definitions gives the program ``pulse.load`` gives
for the module that calls them by hand: the same schedule, export and
simulation, under every policy, in loops and in arms of a branch on a
measurement, on control systems with limits, line delays and qudits without
a drive line. A number a call gives is the program's value
``<qudits>.<definition>.<value>``; a float argument of the kernel keeps its
name."""

from __future__ import annotations

import gc
import math
import pickle
import warnings
import weakref

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import CompilationError, InvalidValueError, UnsupportedError
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    call,
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests.test_calibration_definitions import (
    _ALIASES,
    _READ_1,
    _TIMED,
    CX,
    MR,
    MZ,
    SHOT,
    VALUES,
    X,
    block,
    with_block,
)

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
DEFINITIONS_CX = {"cx": CX}


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


@pytest.fixture(scope="module")
def system(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block()))


def events(program):
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule]


def exported(program):
    out = program.export_to_controller()
    out.pop("metadata", None)
    return out


def same_program(kernel_program, loaded_program):
    assert events(kernel_program) == events(loaded_program)
    assert exported(kernel_program) == exported(loaded_program)


# The shot of tests/test_calibration_definitions.py as a kernel: three rounds
# of x on qudit 0, cx from 0 to 1 and mz on 1, whose record decides an x on
# qudit 0.
@pulse.kernel
def shot(q0, q1, a: float, b: float, ro: float):
    for _ in range(3):
        call("x", q0, amp=a)
        call("cx", q0, q1, amp=b)
        m = call("mz", q1, amp=ro)
        if m:
            call("x", q0, amp=a)


@pytest.mark.level0
@pytest.mark.parametrize("policy", ["asap", "alap_rcp"])
def test_a_kernel_that_calls_definitions_is_the_shot_that_calls_them_by_hand(system, policy):
    """A rolled loop of calls, and a call in an arm of a branch on the
    measurement a call returns, under each policy."""
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule=policy).lower(q0, q1, *VALUES.values())
    loaded = pulse.load(SHOT, entry="shot", qudits=[q0, q1], schedule=policy, values=VALUES)
    same_program(kernel, loaded)
    other = {"q0.x_amplitude": 0.31, "q0.cx_amplitude": 0.17, "q1.readout_amplitude": 0.08}
    same_program(kernel.rebind({"a": 0.31, "b": 0.17, "ro": 0.08}), loaded.rebind(other))


@pytest.mark.parametrize("policy", ["alap", "rcp"])
def test_the_shot_under_the_other_policies(system, policy):
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule=policy).lower(q0, q1, *VALUES.values())
    loaded = pulse.load(SHOT, entry="shot", qudits=[q0, q1], schedule=policy, values=VALUES)
    same_program(kernel, loaded)


@pulse.kernel
def gates(a, b):
    call("x", a, amp=0.25)
    call("cx", a, b, amp=0.2)
    return call("mz", b, amp=0.1)


@pytest.mark.level0
def test_a_number_a_call_gives_is_a_value_named_after_its_qudits(system):
    q0, q1 = system.qudits[0], system.qudits[1]
    program = pulse.compile(gates).lower(q0, q1)
    assert program.generic.parameters == ("D1.x.amp", "D1__D2.cx.amp", "D2.mz.amp")
    assert program.arguments == (0.25, 0.2, 0.1)
    stronger = program.rebind({"D1__D2.cx.amp": 0.3})
    assert stronger.arguments == (0.25, 0.3, 0.1)
    assert [e.start_cycles for e in stronger.schedule] == [e.start_cycles for e in program.schedule]
    # The program a kernel that takes the number as its argument gives.

    @pulse.kernel
    def given(a, b, amp: float):
        call("x", a, amp=0.25)
        call("cx", a, b, amp=amp)
        return call("mz", b, amp=0.1)

    argument = pulse.compile(given).lower(q0, q1, 0.3)
    assert argument.generic.parameters == ("amp", "D1.x.amp", "D2.mz.amp")
    assert exported(argument) == exported(stronger)
    assert exported(argument.rebind({"D1.x.amp": 0.2})) == exported(
        stronger.rebind({"D1.x.amp": 0.2})
    )


def test_two_calls_that_give_one_name_the_same_number_share_it(system):
    @pulse.kernel
    def twice(a):
        call("x", a, amp=0.25)
        call("x", a, amp=0.25)

    program = pulse.compile(twice).lower(system.qudits[0])
    assert program.generic.parameters == ("D1.x.amp",)
    assert [e.start_cycles for e in program.rebind({"D1.x.amp": 0.3}).schedule] == [0, 40]


def test_two_calls_that_give_one_name_two_numbers_are_refused(system):
    @pulse.kernel
    def two(a):
        call("x", a, amp=0.25)
        call("x", a, amp=0.3)

    with pytest.raises(CompilationError) as refused:
        pulse.compile(two).lower(system.qudits[0])
    message = str(refused.value)
    assert "D1.x.amp is 0.25 in the call at line" in message
    assert "and 0.3 in the call at line" in message


# A gate whose length is a value: a drive of `width` cycles.
WIDE = (
    _ALIASES
    + """module {
  func.func @wide(%amp: f64, %width: i64, %q: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)

WIDE_SHOT = (
    _ALIASES
    + """module attributes {pulse.param_names = ["D1.wide.amp", "D1.wide.width"]} {
  func.func @shot(%amp: f64, %width: i64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.call @wide(%amp, %width, %d, %t) : (f64, i64, !d, !t) -> (!d, !t)
    %d2, %t2 = pulse.call @x(%amp, %d1, %t1) : (f64, !d, !t) -> (!d, !t)
    return
  }
}"""
)


@pytest.fixture(scope="module")
def wide(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "wide": WIDE})))


@pulse.kernel
def wide_then_x(q, amp: float):
    call("wide", q, amp=amp, width=56)
    call("x", q, amp=amp)


def test_a_length_a_call_gives_is_put_in_and_rebound_by_compiling_again(wide):
    q = wide.qudits[0]
    program = pulse.compile(wide_then_x, schedule="asap").lower(q, 0.2)
    loaded = pulse.load(
        WIDE_SHOT,
        entry="shot",
        qudits=[q],
        schedule="asap",
        values={"D1.wide.amp": 0.2, "D1.wide.width": 56},
    )
    same_program(program, loaded)
    assert [e.duration_cycles for e in program.schedule] == [56, 40]
    longer = program.rebind({"D1.wide.width": 72})
    fresh = pulse.load(
        WIDE_SHOT,
        entry="shot",
        qudits=[q],
        schedule="asap",
        values={"D1.wide.amp": 0.2, "D1.wide.width": 72},
    )
    same_program(longer, fresh)
    assert [(e.start_cycles, e.duration_cycles) for e in longer.schedule] == [(0, 72), (72, 40)]
    # Its float values are rebound with it, and stay rebindable.
    both = program.rebind({"D1.wide.width": 72, "amp": 0.3})
    assert exported(both) == exported(fresh.rebind({"D1.wide.amp": 0.3}))
    assert exported(both.rebind({"D1.wide.width": 56, "amp": 0.2})) == exported(program)


def test_returned_measurements_are_their_columns_of_the_records(system):
    @pulse.kernel
    def read_three(q):
        m0 = readout(get_readout_line(q), square(64, 0.1))
        m1 = call("mz", q, amp=0.1)
        m2 = readout(get_readout_line(q), square(64, 0.1))
        return m0, m1, m2

    program = pulse.compile(read_three).lower(system.qudits[0])
    result = pulse.simulate(program, levels=2, shots_count=40, seed=3)
    for k in range(3):
        assert list(result.returned[k]) == list(result.records[:, k])
    # The readouts the kernel writes in place give the same records.

    @pulse.kernel
    def in_place(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m0 = readout(r, square(64, 0.1))
        sync(d, r)
        m1 = readout(r, square(64, 0.1))
        sync(d, r)
        m2 = readout(r, square(64, 0.1))
        return m0, m1, m2

    written = pulse.compile(in_place).lower(system.qudits[0])
    assert [e[2:] for e in events(program)] == [e[2:] for e in events(written)]


def test_a_call_that_reads_out_in_a_numbered_kernel_numbers_its_readouts(system):
    """A readout in a loop numbers the kernel's readouts: the call's take
    their places among them."""

    @pulse.kernel
    def numbered(q):
        r = get_readout_line(q)
        for _ in range(2):
            readout(r, square(64, 0.1))
        m = call("mz", q, amp=0.1)
        last = readout(r, square(64, 0.1))
        return m, last

    program = pulse.compile(numbered).lower(system.qudits[0])
    result = pulse.simulate(program, levels=2, shots_count=40, seed=5)
    records = np.asarray(result.records)
    assert records.shape[1] == 4
    assert list(result.returned[0]) == list(records[:, 2])
    assert list(result.returned[1]) == list(records[:, 3])


def test_qudits_bound_at_each_call_run_the_definitions(system):
    """A kernel whose qudits are bound at each call runs the definitions as
    the same kernel with them written in place does."""

    @pulse.kernel
    def bound(a: pulse.Qudit, b: pulse.Qudit, amp: float):
        call("x", a, amp=amp)
        call("cx", a, b, amp=0.2)

    @pulse.kernel
    def in_place(a: pulse.Qudit, b: pulse.Qudit, amp: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, amp))
        sync(da, db)
        drive(da, square(96, 0.2))
        drive(db, square(96, 0.2))
        sync(da, db)

    called = pulse.compile(bound, schedule="asap")
    written = pulse.compile(in_place, schedule="asap")
    for first, second in ((0, 1), (2, 3)):
        a, b = system.qudits[first], system.qudits[second]
        program = called.lower(a, b, 0.25)
        assert events(program) == events(written.lower(a, b, 0.25))
        # Each kernel's program is its own (program_id, a digest of its trace).
        ours, theirs = exported(program), exported(written.lower(a, b, 0.25))
        assert ours.pop("program_id") != theirs.pop("program_id")
        assert ours == theirs


@pytest.mark.parametrize("drives", [1, 2])
def test_calls_under_resource_limits(system, drives):
    machine = pulse.ControlSystem(max_concurrent_drives=drives, max_concurrent_readouts=1)
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule="rcp", control_system=machine).lower(
        q0, q1, *VALUES.values()
    )
    loaded = pulse.load(
        SHOT,
        entry="shot",
        qudits=[q0, q1],
        schedule="rcp",
        values=VALUES,
        control_system=machine,
    )
    same_program(kernel, loaded)


def test_calls_on_delayed_lines(system):
    machine = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=4.0), DriveLine(1)],
                readout_lines=[ReadoutLine(0), ReadoutLine(1, delay_ns=2.5)],
            )
        ]
    )
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule="asap", control_system=machine).lower(
        q0, q1, *VALUES.values()
    )
    loaded = pulse.load(
        SHOT,
        entry="shot",
        qudits=[q0, q1],
        schedule="asap",
        values=VALUES,
        control_system=machine,
    )
    same_program(kernel, loaded)
    assert kernel.fine_delays == loaded.fine_delays


def test_a_qudit_without_a_drive_line_takes_its_readout_line_alone(plain):
    readout_system = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "mr": MR})))
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0, 1])]
    )
    q0, q1 = readout_system.qudits[0], readout_system.qudits[1]

    @pulse.kernel
    def read_1(a, b, amp: float, ro: float):
        call("x", a, amp=amp)
        return call("mr", b, amp=ro)

    program = pulse.compile(read_1, schedule="asap", control_system=machine).lower(
        q0, q1, 0.25, 0.1
    )
    loaded = pulse.load(
        _READ_1,
        entry="shot",
        qudits=[q0, q1],
        values={"ro": 0.1, "amp": 0.25},
        control_system=machine,
        schedule="asap",
    )
    assert [(e.kind, e.qudit) for e in program.schedule] == [("drive", 0), ("readout", 1)]
    same_program(program, loaded)

    @pulse.kernel
    def drives_1(a, b):
        call("x", b, amp=0.25)

    with pytest.raises(
        CompilationError, match="drives its qudit 0, whose controller has no drive line"
    ):
        pulse.compile(drives_1, schedule="asap", control_system=machine).lower(q0, q1)


def test_a_compiled_kernel_runs_the_definitions_of_the_system_of_its_qudits(plain):
    """Two systems that differ in their definitions alone share a
    fingerprint: each compiles the kernel for its own definitions."""
    once = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X})))
    longer = X.replace("40 : i64", "48 : i64").replace("constant 40", "constant 48")
    twice = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": longer})))
    assert once.fingerprint == twice.fingerprint and once != twice

    @pulse.kernel
    def one(q, amp: float):
        call("x", q, amp=amp)

    @pulse.kernel
    def slotted(q: pulse.Qudit, amp: float):
        call("x", q, amp=amp)

    for kernel in (one, slotted):
        compiled = pulse.compile(kernel)
        assert [e.duration_cycles for e in compiled.lower(once.qudits[0], 0.2).schedule] == [40]
        assert [e.duration_cycles for e in compiled.lower(twice.qudits[0], 0.2).schedule] == [48]
        assert [e.duration_cycles for e in compiled.lower(once.qudits[0], 0.2).schedule] == [40]


def test_a_kernel_without_a_call_compiles_as_before(system, plain):
    @pulse.kernel
    def plain_x(q, amp: float):
        drive(get_drive_line(q), square(40, amp))

    with_definitions = pulse.compile(plain_x).lower(system.qudits[0], 0.2)
    without = pulse.compile(plain_x).lower(plain.qudits[0], 0.2)
    assert with_definitions.mlir() == without.mlir()
    assert type(with_definitions.generic) is type(without.generic)


# Every refusal names what is wrong.
REFUSED = {
    "an unknown definition": (
        lambda a, b: call("cy", a, b, amp=0.2),
        "quantum system 'transmon_surface17' has no definition 'cy' (its definitions: cx, mz, x)",
    ),
    "too few qudits": (
        lambda a, b: call("cx", a, amp=0.2),
        "the definition cx takes 2 qudits, got 1",
    ),
    "too many qudits": (
        lambda a, b: call("x", a, b, amp=0.2),
        "the definition x takes 1 qudit, got 2",
    ),
    "the same qudit twice": (lambda a, b: call("cx", a, a, amp=0.2), "cx got the same qudit twice"),
    "a missing value": (
        lambda a, b: call("x", a),
        "the definition x needs the value 'amp' (its values: amp)",
    ),
    "an unknown value": (
        lambda a, b: call("x", a, amp=0.2, width=4),
        "the definition x takes no value 'width' (its values: amp)",
    ),
    "a line for a qudit": (
        lambda a, b: call("x", get_drive_line(a), amp=0.2),
        "argument 2 of x must be a qudit, got a drive line",
    ),
    "a name that is not a string": (
        lambda a, b: call(a, amp=0.2),
        "takes the definition's name first",
    ),
    "a bool": (lambda a, b: call("x", a, amp=True), "amp of x is a number, got bool True"),
    "a string": (lambda a, b: call("x", a, amp="high"), "amp of x is a number, got str 'high'"),
    "a NaN": (
        lambda a, b: call("x", a, amp=math.nan),
        "amp of x is nan; a value is a finite number",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_every_refusal_names_what_is_wrong(system, case):
    body, message = REFUSED[case]

    @pulse.kernel
    def refused(a, b):
        body(a, b)

    with pytest.raises(CompilationError) as error:
        pulse.compile(refused).lower(system.qudits[0], system.qudits[1])
    assert message in str(error.value)


def test_a_float_for_a_length_is_refused(wide):
    @pulse.kernel
    def half(q):
        call("wide", q, amp=0.2, width=56.5)

    with pytest.raises(
        CompilationError, match=r"width of wide is an i64, a whole number, got float 56.5"
    ):
        pulse.compile(half).lower(wide.qudits[0])


def test_a_rebind_of_a_name_the_program_does_not_have_is_refused(system):
    program = pulse.compile(gates).lower(system.qudits[0], system.qudits[1])
    with pytest.raises(InvalidValueError, match="no value named 'D1.x.amplitude'"):
        program.rebind({"D1.x.amplitude": 0.3})


def test_call_outside_a_kernel_is_refused():
    with pytest.raises(CompilationError, match=r"call\(\) must be called inside"):
        call("x", 0, amp=0.2)


# ── Definitions whose lengths are values, and one whose lines start apart ──

# A gap of `g` cycles, an f64 the definition makes a whole number, between
# two drives.
GAP = (
    _ALIASES
    + """module {
  func.func @gap(%g: f64, %amp: f64, %q: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 16 : i64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %cycles = arith.fptosi %g : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length <{duration_cycles = 8 : i64, start_cycles = 16 : i64}>
        : (!d, !pulse.duration) -> !d
    %d3, %t3 = pulse.drive %d2, %w, %t1 <{duration_cycles = 16 : i64, start_cycles = 24 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)

# Two qudits' drives, the second qudit's 4 cycles after the first's.
MIX = (
    _ALIASES
    + """module {
  func.func @mix(%n1: i64, %amp: f64, %n2: i64, %c: !pulse.qudit, %u: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> (!d, !t)
    %du, %tu = pulse.get_drive_line %u : (!pulse.qudit) -> (!d, !t)
    %w1 = pulse.square %n1, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w2 = pulse.square %n2, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %dc1, %tc1 = pulse.drive %dc, %w1, %tc <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %du1, %tu1 = pulse.drive %du, %w2, %tu <{duration_cycles = 32 : i64, start_cycles = 4 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)

RZ = (
    _ALIASES
    + """module {
  func.func @rz(%phi: f64, %q: !pulse.qudit) TIMED {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %t1 = pulse.shift_phase %t, %phi <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    return
  }
}""".replace("TIMED", _TIMED)
)


@pytest.fixture(scope="module")
def lengths(plain):
    return plain.replace(
        mlir_definitions={
            "x": X,
            "mz": MZ,
            "mr": MR,
            "gap": GAP,
            "mix": MIX,
            "rz": RZ,
            "wide": WIDE,
        }
    )


GAP_MIX = (
    _ALIASES
    + """module attributes {pulse.param_names = ["X2.gap.g", "X2.gap.amp", "X3__X2.mix.n1",
    "X3__X2.mix.amp", "X3__X2.mix.n2"]} {
  func.func @shot(%g: f64, %amp: f64, %n1: i64, %amp2: f64, %n2: i64, %q2: !pulse.qudit,
      %q10: !pulse.qudit) {
    %d1, %t1 = pulse.get_drive_line %q10 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %a1, %b1 = pulse.call @gap(%g, %amp, %d1, %t1) : (f64, f64, !d, !t) -> (!d, !t)
    %c1, %c2, %c3, %c4 = pulse.call @mix(%n1, %amp2, %n2, %d2, %t2, %a1, %b1)
        : (i64, f64, i64, !d, !t, !d, !t) -> (!d, !t, !d, !t)
    return
  }
}"""
)
GAP_MIX_VALUES = {
    "X2.gap.g": 8.0,
    "X2.gap.amp": 0.22,
    "X3__X2.mix.n1": 24,
    "X3__X2.mix.amp": 0.199,
    "X3__X2.mix.n2": 16,
}


@pulse.kernel
def gap_mix(q2, q10):
    call("gap", q10, g=8.0, amp=0.22)
    call("mix", q2, q10, n1=24, amp=0.199, n2=16)


@pytest.mark.parametrize("policy", POLICIES)
def test_an_f64_length_is_put_in_as_load_puts_it_in(lengths, policy):
    """The next call keeps the offset between its lines: it is placed as a
    unit after a call whose length is an f64 value."""
    q2, q10 = lengths.qudits[2], lengths.qudits[10]
    kernel = pulse.compile(gap_mix, schedule=policy).lower(q2, q10)
    loaded = pulse.load(
        GAP_MIX, entry="shot", qudits=[q2, q10], schedule=policy, values=GAP_MIX_VALUES
    )
    same_program(kernel, loaded)
    starts = {e.qudit: e.start_cycles for e in kernel.schedule if e.kind == "drive"}
    assert starts[10] - starts[2] == 4
    longer = {**GAP_MIX_VALUES, "X2.gap.g": 24.0}
    same_program(
        kernel.rebind({"X2.gap.g": 24.0}),
        pulse.load(GAP_MIX, entry="shot", qudits=[q2, q10], schedule=policy, values=longer),
    )


def test_f64_lengths_in_the_arms_of_a_branch(lengths):
    @pulse.kernel
    def branched(q2, q10):
        m = call("mz", q10, amp=0.1)
        if m:
            call("gap", q10, g=8.0, amp=0.22)
        else:
            call("mix", q2, q10, n1=24, amp=0.199, n2=32)

    q2, q10 = lengths.qudits[2], lengths.qudits[10]
    for policy in POLICIES:
        program = pulse.compile(branched, schedule=policy).lower(q2, q10)
        # The else arm's drives: 24 cycles on qudit 2, then 32 on qudit 10.
        starts = {e.duration_cycles: e.start_cycles for e in program.schedule if e.kind == "drive"}
        assert starts[32] - starts[24] == 4, policy


def test_a_float_argument_the_definition_takes_as_a_length_keeps_its_name(lengths):
    @pulse.kernel
    def gapped(q, g: float):
        call("gap", q, g=g, amp=0.2)

    q = lengths.qudits[10]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        program = pulse.compile(gapped).lower(q, 8.0)
    assert "g" in program.generic._fixed
    longer = program.rebind({"g": 20.0})
    fresh = pulse.compile(gapped).lower(q, 20.0)
    assert events(longer) == events(fresh)
    assert exported(longer) == exported(fresh)


def test_a_literal_under_limits_keeps_its_name_when_the_limits_place_it(system):
    """Placed past the limits, the kernel is built again under them: the
    numbers its calls name stay named once."""
    machine = pulse.ControlSystem(max_concurrent_drives=1, max_concurrent_readouts=1)

    @pulse.kernel
    def crowded(q3, q10):
        call("cx", q3, q10, amp=0.269)
        call("x", q10, amp=0.045)
        call("x", q3, amp=0.03)

    program = pulse.compile(crowded, schedule="asap", control_system=machine).lower(
        system.qudits[3], system.qudits[10]
    )
    names = program.generic.parameters
    assert sorted(names) == sorted(set(names)) and len(names) == 3
    assert len(program.arguments) == 3
    program.export_to_controller()
    stronger = program.rebind({names[0]: 0.3})
    assert stronger.arguments[0] == 0.3


@pytest.mark.parametrize(
    "machine",
    [
        pytest.param(
            lambda: pulse.ControlSystem(
                controllers=[pulse.Controller(drive_lines=[DriveLine(10, delay_ns=4.0)])]
            ),
            id="delays",
        ),
        pytest.param(
            lambda: pulse.ControlSystem(max_concurrent_drives=1, max_concurrent_readouts=1),
            id="limits",
        ),
    ],
)
def test_the_numbers_a_call_names_survive_the_controller_checks(lengths, machine):
    @pulse.kernel
    def gapped(q, amp: float):
        call("gap", q, g=8.0, amp=amp)
        call("x", q, amp=0.35)

    q = lengths.qudits[10]
    program = pulse.compile(gapped, schedule="asap", control_system=machine()).lower(q, 0.3)
    assert program.generic.parameters == ("amp", "X2.x.amp")
    assert program.arguments == (0.3, 0.35)
    program.export_to_controller()
    assert program.rebind({"X2.x.amp": 0.4}).arguments == (0.3, 0.4)
    longer = program.rebind({"X2.gap.g": 16.0})
    assert [e.start_cycles for e in longer.schedule][-1] > [
        e.start_cycles for e in program.schedule
    ][-1]


def test_a_compile_for_other_line_delays_keeps_the_numbers(lengths):
    def delayed(ns):
        return lengths.replace(
            control_system=pulse.ControlSystem(
                controllers=[pulse.Controller(drive_lines=[DriveLine(0, delay_ns=ns)])]
            )
        )

    @pulse.kernel
    def wide_x(q, amp: float):
        call("wide", q, amp=amp, width=24)
        call("x", q, amp=0.35)

    compiled = pulse.compile(wide_x)
    for ns in (4.0, 12.0):
        system = delayed(ns)
        program = compiled.lower(system.qudits[0], 0.3)
        assert program.arguments == (0.3, 0.35)
        assert program.rebind({"D1.x.amp": 0.4}).arguments == (0.3, 0.4)
        assert [e.duration_cycles for e in program.rebind({"D1.wide.width": 40}).schedule][0] == 40


MIX_SHOT = (
    _ALIASES
    + """module attributes {pulse.param_names = ["n1", "amp", "n2"]} {
  func.func @shot(%n1: i64, %amp: f64, %n2: i64, %a: !pulse.qudit, %b: !pulse.qudit) {
    %d1, %t1 = pulse.get_drive_line %a : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %b : (!pulse.qudit) -> (!d, !t)
    %c1, %c2, %c3, %c4 = pulse.call @mix(%n1, %amp, %n2, %d1, %t1, %d2, %t2)
        : (i64, f64, i64, !d, !t, !d, !t) -> (!d, !t, !d, !t)
    return
  }
}"""
)


@pytest.mark.parametrize("delays", [(0.0, 4.0), (8.0, 2.5)])
@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_definition_whose_lines_start_apart_on_delayed_lines(lengths, delays, policy):
    lines = [DriveLine(2, delay_ns=delays[0]), DriveLine(9, delay_ns=delays[1])]
    machine = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=lines)])

    @pulse.kernel
    def mixed(a, b, n1: float):
        call("mix", a, b, n1=24, amp=0.13, n2=32)

    a, b = lengths.qudits[2], lengths.qudits[9]
    program = pulse.compile(mixed, schedule=policy, control_system=machine).lower(a, b, 0.0)
    loaded = pulse.load(
        MIX_SHOT,
        entry="shot",
        qudits=[a, b],
        schedule=policy,
        values={"n1": 24, "amp": 0.13, "n2": 32},
        control_system=machine,
    )
    assert events(program) == events(loaded)
    ours = [(e["kind"], e["qudit"], e["start_cycles"]) for e in exported(program)["events"]]
    theirs = [(e["kind"], e["qudit"], e["start_cycles"]) for e in exported(loaded)["events"]]
    assert ours == theirs


def test_a_tone_change_in_an_arm_is_exported_as_load_exports_it(lengths):
    @pulse.kernel
    def turned(q):
        m = call("mz", q, amp=0.1)
        if m:
            call("rz", q, phi=1.5)
        call("x", q, amp=0.2)

    shot = (
        _ALIASES
        + """module attributes {pulse.param_names = ["D4.mz.amp", "D4.rz.phi", "D4.x.amp"]} {
  func.func @shot(%a: f64, %p: f64, %b: f64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
    %d1, %t1, %r1, %rt1, %m = pulse.call @mz(%a, %d, %t, %r, %rt)
        : (f64, !d, !t, !r, !t) -> (!d, !t, !r, !t, !pulse.measurement)
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %e:2 = scf.if %bit -> (!d, !t) {
      %d2, %t2 = pulse.call @rz(%p, %d1, %t1) : (f64, !d, !t) -> (!d, !t)
      scf.yield %d2, %t2 : !d, !t
    } else {
      scf.yield %d1, %t1 : !d, !t
    }
    %d3, %t3 = pulse.call @x(%b, %e#0, %e#1) : (f64, !d, !t) -> (!d, !t)
    return
  }
}"""
    )
    q = lengths.qudits[3]
    program = pulse.compile(turned, schedule="asap").lower(q)
    loaded = pulse.load(
        shot,
        entry="shot",
        qudits=[q],
        schedule="asap",
        values={"D4.mz.amp": 0.1, "D4.rz.phi": 1.5, "D4.x.amp": 0.2},
    )
    same_program(program, loaded)


def test_a_program_that_calls_definitions_pickles(lengths):
    q = lengths.qudits[10]
    program = pulse.compile(wide_then_x_pickled).lower(q, 0.2)
    again = pickle.loads(pickle.dumps(program))
    assert exported(again) == exported(program)
    assert again.generic.parameters == program.generic.parameters
    assert exported(again.rebind({"X2.wide.amp": 0.25})) == exported(
        program.rebind({"X2.wide.amp": 0.25})
    )
    assert events(again.rebind({"X2.wide.width": 40})) == events(
        program.rebind({"X2.wide.width": 40})
    )
    generic = pickle.loads(pickle.dumps(program.generic))
    assert generic.parameters == program.generic.parameters


@pulse.kernel
def wide_then_x_pickled(q, amp: float):
    call("wide", q, amp=0.3, width=24)
    call("x", q, amp=amp)


def test_rebind_definitions_is_refused_for_a_kernel_that_calls_them(system, wide):
    program = pulse.compile(gates).lower(system.qudits[0], system.qudits[1])
    with pytest.raises(UnsupportedError, match="does not take a compiled kernel that calls"):
        program.rebind_definitions({"x": X})
    # One whose calls name a length, which a rebind compiles again for.
    lengthy = pulse.compile(wide_then_x).lower(wide.qudits[0], 0.2)
    with pytest.raises(UnsupportedError, match="does not take a compiled kernel that calls"):
        lengthy.rebind_definitions({"x": X})


def test_values_named_tone_and_name_are_values_of_the_definition(plain):
    named = X.replace("%amp: f64", "%tone: f64, %name: f64").replace(
        "%n, %amp, %zero", "%n, %tone, %name"
    )
    system = plain.replace(mlir_definitions={"x": X, "xt": named})
    q = system.qudits[0]

    @pulse.kernel
    def toned(q):
        call("xt", q, tone=0.2, name=0.0)

    program = pulse.compile(toned).lower(q)
    assert program.generic.parameters == ("D1.xt.tone", "D1.xt.name")

    @pulse.kernel
    def stray(q):
        call("x", q, amp=0.2, tone=0.1)

    with pytest.raises(CompilationError, match="the definition x takes no value 'tone'"):
        pulse.compile(stray).lower(q)


def test_one_name_for_two_values_is_refused(plain):
    physical = plain.physical_qudits
    labels = {0: "A__B", 1: "C", 2: "A", 3: "B__C"}
    relabelled = {
        i: physical[i].replace(label=labels[i]) if i in labels else q for i, q in physical.items()
    }
    system = plain.replace(qudits=relabelled, mlir_definitions=DEFINITIONS_CX)

    @pulse.kernel
    def twice(a, b, c, d):
        call("cx", a, b, amp=0.2)
        call("cx", c, d, amp=0.2)

    with pytest.raises(
        CompilationError, match="A__B__C.cx.amp names a value of cx's amp on qudits"
    ):
        pulse.compile(twice).lower(*system.qudits[0:4])


def test_a_definition_that_names_two_values_alike_is_refused(plain):
    twice = X.replace(
        "module {", 'module attributes {pulse.param_names = ["amp", "amp"]} {'
    ).replace("%amp: f64,", "%amp: f64, %other: f64,")
    system = plain.replace(mlir_definitions={"x2": twice.replace("@x(", "@x2(")})

    @pulse.kernel
    def doubled(q):
        call("x2", q, amp=0.2)

    with pytest.raises(CompilationError, match="names two of its values 'amp'"):
        pulse.compile(doubled).lower(system.qudits[0])


@pytest.mark.parametrize("width", [0, -3, 2**60])
def test_a_length_out_of_range_is_refused_by_name(wide, width):
    @pulse.kernel
    def bad(q):
        call("wide", q, amp=0.2, width=width)

    with pytest.raises(
        CompilationError, match=r"width of wide sets a length, a whole number of cycles from 1 to"
    ):
        pulse.compile(bad).lower(wide.qudits[0])


def test_readouts_of_calls_in_a_loop_the_passes_copy(lengths):
    """Each copy of a call that reads out, in a loop the passes unroll,
    gives its own records, as the loaded shot's do."""

    @pulse.kernel
    def rounds(q3, q10):
        call("x", q10, amp=0.282)
        for _ in range(3):
            for _ in range(3):
                call("mix", q10, q3, n1=24, amp=0.104, n2=16)
            call("mr", q10, amp=0.16)
            call("x", q3, amp=0.141)

    shot = (
        _ALIASES
        + """module attributes {pulse.param_names = ["X2.x.amp", "X2__D4.mix.n1",
    "X2__D4.mix.amp", "X2__D4.mix.n2", "X2.mr.amp", "D4.x.amp"]} {
  func.func @shot(%n0: f64, %n1: i64, %n2: f64, %n3: i64, %n4: f64, %n5: f64, %q3: !pulse.qudit,
      %q10: !pulse.qudit) {
    %d1, %t2 = pulse.get_drive_line %q10 : (!pulse.qudit) -> (!d, !t)
    %d3, %t4 = pulse.get_drive_line %q3 : (!pulse.qudit) -> (!d, !t)
    %r5, %t6 = pulse.get_readout_line %q10 : (!pulse.qudit) -> (!r, !t)
    %l7, %l8 = pulse.call @x(%n0, %d1, %t2) : (f64, !d, !t) -> (!d, !t)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:6 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %l7, %b = %l8, %c = %d3, %d = %t4,
        %e = %r5, %f = %t6) -> (!d, !t, !d, !t, !r, !t) {
      %p:4 = scf.for %j = %c0 to %c3 step %c1 iter_args(%g = %a, %h = %b, %k = %c, %l = %d)
          -> (!d, !t, !d, !t) {
        %m:4 = pulse.call @mix(%n1, %n2, %n3, %g, %h, %k, %l)
            : (i64, f64, i64, !d, !t, !d, !t) -> (!d, !t, !d, !t)
        scf.yield %m#0, %m#1, %m#2, %m#3 : !d, !t, !d, !t
      }
      %s:5 = pulse.call @mr(%n4, %p#0, %p#1, %e, %f)
          : (f64, !d, !t, !r, !t) -> (!d, !t, !r, !t, !pulse.measurement)
      %x:2 = pulse.call @x(%n5, %p#2, %p#3) : (f64, !d, !t) -> (!d, !t)
      scf.yield %s#0, %s#1, %x#0, %x#1, %s#2, %s#3 : !d, !t, !d, !t, !r, !t
    }
    return
  }
}"""
    )
    values = {
        "X2.x.amp": 0.282,
        "X2__D4.mix.n1": 24,
        "X2__D4.mix.amp": 0.104,
        "X2__D4.mix.n2": 16,
        "X2.mr.amp": 0.16,
        "D4.x.amp": 0.141,
    }
    q3, q10 = lengths.qudits[3], lengths.qudits[10]
    program = pulse.compile(rounds, schedule="alap").lower(q3, q10)
    loaded = pulse.load(shot, entry="shot", qudits=[q3, q10], schedule="alap", values=values)
    ours = np.asarray(pulse.simulate(program, levels=2, shots_count=24, seed=7).records)
    theirs = np.asarray(pulse.simulate(loaded, levels=2, shots_count=24, seed=7).records)
    assert ours.shape == theirs.shape == (24, 3)
    assert np.array_equal(ours, theirs)


@pulse.kernel
def len_and_amp(q, g: float):
    call("gap", q, g=g, amp=0.2)
    call("x", q, amp=g / 100)


@pulse.kernel
def len_twice(q, r, g: float):
    call("gap", q, g=g, amp=0.2)
    call("gap", r, g=g * 2, amp=0.2)


def test_a_rebind_of_a_length_argument_is_a_fresh_compile(lengths):
    """Every other use of the argument follows it: the numbers the calls
    name come from the new trace."""
    q, r = lengths.qudits[10], lengths.qudits[2]
    program = pulse.compile(len_and_amp, schedule="asap").lower(q, 8.0)
    rebound = program.rebind({"g": 20.0})
    fresh = pulse.compile(len_and_amp, schedule="asap").lower(q, 20.0)
    assert rebound.arguments == fresh.arguments == (0.2, 0.2)
    assert events(rebound) == events(fresh)
    twice = pulse.compile(len_twice, schedule="asap").lower(q, r, 8.0)
    again = pulse.compile(len_twice, schedule="asap").lower(q, r, 20.0)
    assert events(twice.rebind({"g": 20.0})) == events(again)
    assert exported(twice.rebind({"g": 20.0})) == exported(again)
    # A number a rebind sets itself stays set through a later rebind.
    set_amp = program.rebind({"X2.x.amp": 0.3}).rebind({"g": 20.0})
    assert set_amp.arguments == (0.2, 0.3)
    # A rebind back to the first numbers gives the first program.
    back = program.rebind({"X2.x.amp": 0.3, "g": 20.0}).rebind({"X2.x.amp": 0.08, "g": 8.0})
    assert back.arguments == program.arguments
    assert events(back) == events(program)
    assert exported(back) == exported(program)


def test_a_program_with_a_length_argument_pickles(lengths):
    q = lengths.qudits[10]
    program = pulse.compile(len_and_amp, schedule="asap").lower(q, 8.0)
    again = pickle.loads(pickle.dumps(program))
    fresh = pulse.compile(len_and_amp, schedule="asap").lower(q, 20.0)
    assert events(again.rebind({"g": 20.0})) == events(fresh)
    assert again.rebind({"g": 20.0}).arguments == fresh.arguments


@pulse.kernel
def mixed_pickled(a, b):
    call("mix", a, b, n1=4, amp=0.2315, n2=28)


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("delayed", [False, True])
def test_a_pickled_program_exports_what_it_exported(lengths, policy, delayed):
    """Read back, the calls written out keep their places: the lines of a
    definition that start apart stay apart."""
    machine = None
    if delayed:
        lines = [DriveLine(6, delay_ns=4.0), DriveLine(8)]
        machine = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=lines)])
    compiled = pulse.compile(mixed_pickled, schedule=policy, control_system=machine)
    program = compiled.lower(lengths.qudits[6], lengths.qudits[8])
    again = pickle.loads(pickle.dumps(program))
    assert exported(again) == exported(program)
    assert events(again) == events(program)
    generic = pickle.loads(pickle.dumps(program.generic))
    assert exported(generic.bind(program.arguments)) == exported(program)


@pytest.mark.parametrize("width", [0, -3, 2**53 + 1])
def test_a_rebind_of_a_length_out_of_range_is_refused_by_name(wide, width):
    program = pulse.compile(wide_then_x).lower(wide.qudits[0], 0.2)
    with pytest.raises(
        CompilationError, match=r"width of wide sets a length, a whole number of cycles from 1 to"
    ):
        program.rebind({"D1.wide.width": width})


@pulse.kernel
def t1_scan(q, t: float):
    call("x", q, amp=0.25)
    pulse.ops.wait(get_drive_line(q), t)
    return call("mz", q, amp=0.1)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_beside_a_float_wait_compiles_and_rebinds(lengths, policy):
    """A T1 scan: the wait's length a float argument, beside calls. A rebind
    of the wait equals a fresh compile, also after a pickle."""
    q = lengths.qudits[10]
    program = pulse.compile(t1_scan, schedule=policy).lower(q, 100.0)
    assert [(e.kind, e.duration_cycles) for e in program.schedule] == [
        ("drive", 40),
        ("wait", 100),
        ("readout", 64),
    ]
    fresh = pulse.compile(t1_scan, schedule=policy).lower(q, 300.0)
    assert events(program.rebind({"t": 300.0})) == events(fresh)
    again = pickle.loads(pickle.dumps(program))
    assert events(again) == events(program)
    assert events(again.rebind({"t": 300.0})) == events(fresh)


@pulse.kernel
def gap_doubled_local(q, w: float):
    g2 = w * 2
    call("gap", q, g=g2, amp=0.2)
    call("x", q, amp=0.25)


@pulse.kernel
def gap_doubled_self(q, w: float):
    w = w * 2
    call("gap", q, g=w, amp=0.2)
    call("x", q, amp=0.25)


@pytest.mark.parametrize("kernel", [gap_doubled_local, gap_doubled_self])
def test_a_number_made_from_a_float_argument_is_named_after_the_call(lengths, kernel):
    """Only the argument itself keeps its name: a number computed from it,
    in a local or in the argument's own name, is the call's value."""
    q = lengths.qudits[10]
    program = pulse.compile(kernel).lower(q, 8.0)
    assert dict(program.generic._fixed) == {"X2.gap.g": 16.0}
    gaps = [e.duration_cycles for e in program.schedule if e.kind == "wait"]
    assert gaps == [16]
    fresh = pulse.compile(kernel).lower(q, 15.0)
    rebound = program.rebind({"X2.gap.g": 30.0})
    assert events(rebound) == events(fresh)
    assert exported(rebound) == exported(fresh)
    with pytest.raises(InvalidValueError):
        program.rebind({"g2": 30.0})


def test_a_value_that_changes_in_a_loop_is_refused_with_the_form_that_works(lengths):
    @pulse.kernel
    def rolled_amp(q):
        for i in range(50):
            call("x", q, amp=0.001 * i)

    @pulse.kernel
    def rolled_width(q):
        for i in range(50):
            call("wide", q, amp=0.2, width=8 * (i + 1))

    @pulse.kernel
    def stepped(q, step: float):
        for i in range(50):
            call("x", q, amp=step * i)

    q = lengths.qudits[10]
    with pytest.raises(
        CompilationError, match=r"changes between the iterations of a loop .*amp=step \* i"
    ):
        pulse.compile(rolled_amp).lower(q)
    with pytest.raises(
        CompilationError, match=r"changes between the iterations of a loop .*square\("
    ):
        pulse.compile(rolled_width).lower(q)
    program = pulse.compile(stepped).lower(q, 0.001)
    amplitudes = [e["amplitude"]["re"] for e in program.export_to_controller()["events"]]
    assert amplitudes[:3] == pytest.approx([0.0, 0.001, 0.002])


GAP_SHOT = (
    _ALIASES
    + """module attributes {pulse.param_names = ["g"]} {
  func.func @shot(%g: f64, %q: !pulse.qudit) {
    %amp = arith.constant 0.2 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.call @gap(%g, %amp, %d, %t) : (f64, f64, !d, !t) -> (!d, !t)
    return
  }
}"""
)


def test_a_float_length_that_is_not_whole_is_refused_by_call_and_load(lengths):
    q = lengths.qudits[10]
    with pytest.raises(CompilationError, match=r"g of gap sets a length, a whole number of cycles"):
        pulse.compile(len_and_amp).lower(q, 12.5)
    program = pulse.compile(len_and_amp).lower(q, 12.0)
    with pytest.raises(CompilationError, match=r"g of gap sets a length, a whole number of cycles"):
        program.rebind({"g": 12.5})
    with pytest.raises(
        CompilationError,
        match=r"the value g sets a length, a whole number of cycles from 0 to 2\*\*53, got 12.5",
    ):
        pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": 12.5})
    loaded = pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": 12.0})
    with pytest.raises(
        CompilationError, match=r"the value g sets a length, a whole number of cycles"
    ):
        loaded.rebind({"g": 12.5})


@pulse.kernel
def bus_calls(a, b):
    call("x", a, amp=0.2)
    call("x", b, amp=0.2)
    call("rz", a, phi=0.5)
    call("rz", b, phi=0.5)
    call("gap", a, g=8.0, amp=0.2)
    call("gap", b, g=8.0, amp=0.2)


@pytest.mark.parametrize("policy", POLICIES)
def test_calls_on_a_spaced_update_bus(lengths, policy):
    """Spacing holds the calls back whole under each schedule: asap and rcp
    hold b's calls after a's, alap and alap_rcp move a's ahead; gap keeps
    its 24 cycles between drives."""
    from cudaq_pulse.controller import UpdateBus, check

    bus = UpdateBus(drive_lines=[0, 1], cycles_per_update=8)
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(update_buses=[bus], space_updates=True)]
    )
    compiled = pulse.compile(bus_calls, schedule=policy, control_system=machine)
    a, b = lengths.qudits[0], lengths.qudits[1]
    program = compiled.lower(a, b)
    drives = [
        (e["line"], e["start_cycles"])
        for e in program.export_to_controller()["events"]
        if e["kind"] == "drive"
    ]
    first = 0 if policy in ("asap", "rcp") else 8
    assert drives == [(0, 0), (1, first), (0, 40), (0, 64), (1, 48), (1, 72)]
    assert check(program, machine.controllers[0]) == []


def _width_beside_a_call(ns):
    @pulse.kernel
    def fixed(q, r):
        call("x", q, amp=0.2)
        drive(get_drive_line(r), square(ns * pulse.ns, 0.2))

    return fixed


@pulse.kernel
def width_beside_a_call(q, r, w: float):
    call("x", q, amp=0.2)
    drive(get_drive_line(r), square(w * pulse.ns, 0.2))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_float_argument_that_sets_a_pulse_length_beside_a_call(lengths, policy):
    """A float argument sets a pulse's length beside a call: the module is
    scheduled with each call's values, its calls placed and written out as a
    compile with those numbers places them."""
    q, r = lengths.qudits[2], lengths.qudits[3]
    program = pulse.compile(width_beside_a_call, schedule=policy).lower(q, r, 24.0)
    for ns, view in ((24, program), (48, program.rebind({"w": 48.0}))):
        fresh = pulse.compile(_width_beside_a_call(ns), schedule=policy).lower(q, r)
        assert events(view) == events(fresh)
        ours, theirs = exported(view), exported(fresh)
        ours.pop("program_id", None)
        theirs.pop("program_id", None)
        assert ours == theirs


@pulse.kernel
def x_in_an_arm_then_rz(qa, qc):
    m = call("mr", qc, amp=0.1)
    if m:
        call("x", qa, amp=0.2)
    call("rz", qa, phi=0.3)


@pulse.kernel
def x_in_an_arm_then_rz_fetched_before(qa, qc):
    m = call("mr", qc, amp=0.1)
    get_drive_line(qa)
    if m:
        call("x", qa, amp=0.2)
    call("rz", qa, phi=0.3)


@pulse.kernel
def x_in_an_arm_then_rz_of(qa, qc, f: float):
    m = call("mr", qc, amp=0.1)
    if m:
        call("x", qa, amp=0.2)
    call("rz", qa, phi=f)


@pulse.kernel
def x_in_an_arm_then_rz_of_fetched_before(qa, qc, f: float):
    m = call("mr", qc, amp=0.1)
    get_drive_line(qa)
    if m:
        call("x", qa, amp=0.2)
    call("rz", qa, phi=f)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_line_a_call_first_fetched_in_an_arm_is_fetched_before_the_if(lengths, policy):
    """A call in an arm of an if that is the first to fetch its qudit's line
    has the line fetched before the if, with or without values of the
    kernel's own: the program is the one that fetches it there
    (tests/test_lines_fetched_in_arms.py)."""
    qa, qc = lengths.qudits[2], lengths.qudits[3]
    for kernel, fetched_before, args in (
        (x_in_an_arm_then_rz, x_in_an_arm_then_rz_fetched_before, ()),
        (x_in_an_arm_then_rz_of, x_in_an_arm_then_rz_of_fetched_before, (0.3,)),
    ):
        low = pulse.compile(kernel, schedule=policy).lower(qa, qc, *args)
        expected = pulse.compile(fetched_before, schedule=policy).lower(qa, qc, *args)
        assert events(low) == events(expected)
        assert low.metrics.op_count == expected.metrics.op_count


def test_a_kernel_that_calls_nothing_is_not_compiled_again_for_other_definitions(plain, lengths):
    """Qudits bound at each call: a kernel that calls no definition is one
    program for systems that differ only in their definitions; one that
    calls them is one per definitions, each its own program."""
    longer = X.replace("40 : i64", "48 : i64").replace("constant 40", "constant 48")
    systems = (
        plain.replace(mlir_definitions={"x": X}),
        plain.replace(mlir_definitions={"x": X, "mz": MZ}),
        plain.replace(mlir_definitions={"x": longer}),
        plain,
    )

    @pulse.kernel
    def drives(q: pulse.Qudit, amp: float):
        drive(get_drive_line(q), square(40, amp))

    compiled = pulse.compile(drives)
    for each in systems:
        compiled.lower(each.qudits[2], 0.2)
    assert compiled.cache_info().compiled == 1

    @pulse.kernel
    def calls(q: pulse.Qudit, amp: float):
        call("x", q, amp=amp)

    compiled = pulse.compile(calls)
    short = compiled.lower(systems[0].qudits[2], 0.2)
    long = compiled.lower(systems[2].qudits[2], 0.2)
    assert [e.duration_cycles for e in short.schedule] == [40]
    assert [e.duration_cycles for e in long.schedule] == [48]
    assert exported(short)["program_id"] != exported(long)["program_id"]
    compiled.lower(systems[0].qudits[3], 0.3)
    assert compiled.cache_info().compiled == 2


@pulse.kernel
def calls_static_and_bound(a, c: pulse.Qudit):
    call("x", a, amp=0.2)
    call("x", c, amp=0.3)


@pulse.kernel
def calls_bound(a: pulse.Qudit, c: pulse.Qudit):
    call("x", a, amp=0.2)
    call("x", c, amp=0.3)


@pulse.kernel
def calls_static(a, c):
    call("x", a, amp=0.2)
    call("x", c, amp=0.3)


@pulse.kernel
def drives_static_and_bound(a, c: pulse.Qudit):
    drive(get_drive_line(a), square(40, 0.2))
    drive(get_drive_line(c), square(40, 0.3))


def _setups():
    from cudaq_pulse.controller import UpdateBus

    def bus(spaced):
        buses = [UpdateBus(drive_lines=[2, 3, 4], cycles_per_update=8)]
        controller = pulse.Controller(update_buses=buses, space_updates=spaced)
        return pulse.ControlSystem(controllers=[controller])

    return {
        "none": {},
        "plain": {"control_system": pulse.ControlSystem(controllers=[pulse.Controller()])},
        "bus": {"control_system": bus(False)},
        "spaced": {"control_system": bus(True)},
    }


def _drives(program):
    return [e for e in events(program) if e[0] == "drive"]


@pytest.mark.parametrize("setup", ["none", "plain", "bus", "spaced"])
@pytest.mark.parametrize("policy", POLICIES)
def test_calls_on_a_static_qudit_and_a_qudit_bound_at_each_call(lengths, policy, setup):
    """A kernel that calls definitions on a static qudit and on one bound
    at each call lowers as the kernel with both qudits static, the kernel
    with both bound at each call, and its drives written out by hand do,
    on each qudit it is placed on. The number the call on the static qudit
    names is the program's value, which its export names."""
    options = {"schedule": policy, **_setups()[setup]}
    compiled = pulse.compile(calls_static_and_bound, **options)
    q = lengths.qudits
    for c in (q[3], q[4]):
        program = compiled.lower(q[2], c)
        static = pulse.compile(calls_static, **options).lower(q[2], c)
        assert events(program) == events(static)
        assert events(program) == events(pulse.compile(calls_bound, **options).lower(q[2], c))
        by_hand = pulse.compile(drives_static_and_bound, **options).lower(q[2], c)
        assert _drives(program) == _drives(by_hand)
        assert program.generic.parameters == ("D3.x.amp",)
        assert program.arguments == (0.2,)
    out = exported(program)
    named = {s["symbol"]: s.get("value") for s in out["symbols"]}
    assert named["D3.x.amp"] == 0.2 and named["s0"] == q[4].index
    drives = [e for e in out["events"] if e["kind"] == "drive"]
    assert drives[0]["symbols"] == {"waveform": ["D3.x.amp"]}
    assert drives[1]["symbols"]["frequency_hz"] == ["s0.f01"]


@pulse.kernel
def own_values_static_and_bound(a, c: pulse.Qudit, amp: float, w: float):
    call("x", a, amp=0.2)
    drive(get_drive_line(c), square(40, w))
    call("x", c, amp=amp)


@pulse.kernel
def own_values_static(a, c, amp: float, w: float):
    call("x", a, amp=0.2)
    drive(get_drive_line(c), square(40, w))
    call("x", c, amp=amp)


@pulse.kernel
def listed_static_and_bound(a, c: pulse.Qudit, amps: list[float]):
    call("x", a, amp=0.2)
    drive(get_drive_line(c), square(40, amps[1]))
    call("x", c, amp=amps[0])


@pulse.kernel
def listed_static(a, c, amps: list[float]):
    call("x", a, amp=0.2)
    drive(get_drive_line(c), square(40, amps[1]))
    call("x", c, amp=amps[0])


def _event_symbols(program):
    """Of each drive of *program*'s export, its waveform's symbols and the
    slot of its qudit, if any; and the export's symbol values by name."""
    out = exported(program)
    drives = sorted(
        (
            tuple(e.get("symbols", {}).get("waveform", ())),
            e.get("symbols", {}).get("qudit"),
            tuple(e.get("symbols", {}).get("frequency_hz", ())),
        )
        for e in out["events"]
        if e["kind"] == "drive"
    )
    return drives, {s["symbol"]: s.get("value") for s in out["symbols"]}


@pytest.mark.parametrize("setup", ["none", "bus"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "twin", "names"),
    [
        (own_values_static_and_bound, own_values_static, ("amp", "w")),
        (listed_static_and_bound, listed_static, ("amps[0]", "amps[1]")),
    ],
)
def test_own_values_beside_calls_on_a_static_qudit_and_a_bound_one(
    lengths, policy, setup, kernel, twin, names
):
    """A kernel with values of its own, a qudit bound at each call and a
    call on a static qudit: a call of the kernel gives its own values, the
    number the call on the static qudit names follows them, on each qudit
    it is placed on and for each set of values, as its static twin; the
    export names each by its symbol; the program pickles."""
    options = {"schedule": policy, **_setups()[setup]}
    compiled = pulse.compile(kernel, **options)
    q = lengths.qudits
    for c in (q[3], q[4]):
        for amp, w in ((0.3, 0.1), (0.25, 0.15)):
            given = (amp, w) if len(names) == 2 and names[0] == "amp" else ([amp, w],)
            program = compiled.lower(q[2], c, *given)
            static = pulse.compile(twin, **options).lower(q[2], c, *given)
            assert events(program) == events(static)
            assert program.generic.parameters == (*names, "D3.x.amp")
            assert program.arguments == (amp, w, 0.2)
            drives, values = _event_symbols(program)
            assert values[names[0]] == amp and values[names[1]] == w
            assert values["D3.x.amp"] == 0.2 and values["s0"] == c.index
            assert drives == [
                (("D3.x.amp",), None, ()),
                ((names[0],), "s0", ("s0.f01",)),
                ((names[1],), "s0", ("s0.f01",)),
            ]
            again = pickle.loads(pickle.dumps(program))
            assert events(again) == events(program)
            assert exported(again) == exported(program)


@pytest.mark.parametrize("setup", ["none", "plain", "bus"])
def test_bind_of_a_program_of_calls_takes_every_value(lengths, setup):
    """``generic.bind`` places the program with every value it takes, the
    number a call names too, on a controller that checks each call and on
    one that does not alike: given only the kernel's own, it is refused."""
    compiled = pulse.compile(own_values_static_and_bound, **_setups()[setup])
    q = lengths.qudits
    program = compiled.lower(q[2], q[3], 0.3, 0.1)
    generic = program.generic
    with pytest.raises(pulse.InvalidTypeError, match="missing the value of 'D3.x.amp'"):
        generic.bind([0.3, 0.1], (q[4].index,), lengths)
    placed = generic.bind([0.3, 0.1, 0.2], (q[4].index,), lengths)
    assert events(placed) == events(compiled.lower(q[2], q[4], 0.3, 0.1))


@pulse.kernel
def looped_static_and_bound(a, c: pulse.Qudit):
    for _ in range(3):
        call("x", a, amp=0.2)
        m = call("mz", c, amp=0.1)
        if m:
            call("x", a, amp=0.2)


@pulse.kernel
def looped_static(a, c):
    for _ in range(3):
        call("x", a, amp=0.2)
        m = call("mz", c, amp=0.1)
        if m:
            call("x", a, amp=0.2)


@pytest.mark.parametrize("setup", ["none", "bus"])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_calls_with_a_measured_if_on_a_qudit_bound_at_each_call(lengths, policy, setup):
    """A rolled loop of calls on a static qudit and one bound at each call,
    an arm on the bound qudit's measurement: the program and its export
    are those of the kernel with both qudits static, its waveforms named
    after the value the calls name."""
    options = {"schedule": policy, **_setups()[setup]}
    compiled = pulse.compile(looped_static_and_bound, **options)
    q = lengths.qudits
    for c in (q[3], q[4]):
        program = compiled.lower(q[2], c)
        static = pulse.compile(looped_static, **options).lower(q[2], c)
        assert events(program) == events(static)
        ours, theirs = exported(program), exported(static)
        assert [(e["kind"], e["start_cycles"]) for e in ours["events"]] == [
            (e["kind"], e["start_cycles"]) for e in theirs["events"]
        ]
        waveforms = {
            name
            for e in ours["events"]
            if e["kind"] == "drive"
            for name in e.get("symbols", {}).get("waveform", ())
        }
        assert waveforms == {"D3.x.amp"}


@pulse.kernel
def x_then_swapped_lines(q, r):
    call("x", q, amp=0.2)
    a = get_drive_line(q)
    b = get_drive_line(r)
    if readout(get_readout_line(r), square(64, 0.1)):
        a, b = b, a
    drive(a, square(40, 0.2))


def test_a_lost_line_after_a_call_is_named(lengths):
    """Arms that bind a line differently are named as in a kernel without a
    call."""
    with pytest.raises(CompilationError, match="its arms bind it differently"):
        pulse.compile(x_then_swapped_lines).lower(lengths.qudits[2], lengths.qudits[10])


@pytest.mark.parametrize("policy", POLICIES)
def test_a_pickled_program_whose_calls_wait_for_its_values(lengths, policy):
    """A program whose schedule waits for each call's values (a float
    argument sets a pulse's length) pickles: read back, read or rebound,
    it gives what a fresh compile gives."""
    q, r = lengths.qudits[2], lengths.qudits[3]
    compiled = pulse.compile(width_beside_a_call, schedule=policy)
    for program in (compiled.lower(q, r, 24.0), compiled.lower(q, r, 30.0)):
        unread = pickle.loads(pickle.dumps(program))
        assert events(unread) == events(program)
        for ns in (24, 48):
            fresh = pulse.compile(_width_beside_a_call(ns), schedule=policy).lower(q, r)
            assert events(unread.rebind({"w": float(ns)})) == events(fresh)


@pulse.kernel
def width_between_calls_bound(q: pulse.Qudit, r: pulse.Qudit, w: float):
    call("x", q, amp=0.2)
    drive(get_drive_line(r), square(w * pulse.ns, 0.2))
    call("x", q, amp=0.3)


def _width_between_calls_bound(ns):
    @pulse.kernel
    def fixed(q: pulse.Qudit, r: pulse.Qudit):
        call("x", q, amp=0.2)
        drive(get_drive_line(r), square(ns * pulse.ns, 0.2))
        call("x", q, amp=0.3)

    return fixed


def test_qudits_bound_at_each_call_beside_a_float_pulse_length_keep_their_symbols(lengths):
    """With qudits bound at each call, the export of a program whose schedule
    waits for its values names the symbols each event depends on: those of a
    fresh compile with the number written in, and the argument that sets the
    pulse's length."""
    compiled = pulse.compile(width_between_calls_bound)
    for a, b in ((2, 3), (5, 7)):
        q, r = lengths.qudits[a], lengths.qudits[b]
        for ns in (24, 48):
            ours = exported(compiled.lower(q, r, float(ns)))
            theirs = exported(pulse.compile(_width_between_calls_bound(ns)).lower(q, r))
            expected = [dict(e["symbols"]) for e in theirs["events"]]
            expected[1]["waveform"] = ["w"]
            assert [e["symbols"] for e in ours["events"]] == expected
            assert [e["frequency_hz"] for e in ours["events"]] == [
                e["frequency_hz"] for e in theirs["events"]
            ]


@pulse.kernel
def far_call_of(q, amp: float):
    pulse.ops.wait(get_drive_line(q), 2**51)
    call("x", q, amp=amp)


@pulse.kernel
def far_call(q):
    pulse.ops.wait(get_drive_line(q), 2**51)
    call("x", q, amp=0.2)


@pytest.mark.parametrize("kernel", [far_call, far_call_of])
def test_a_call_that_cannot_be_written_out_fails_at_compile(lengths, kernel):
    """A call placed past what a call may state fails at compile, with a
    float argument of the kernel or without, naming the definition."""
    q = lengths.qudits[2]
    args = (0.2,) if kernel is far_call_of else ()
    with pytest.raises(
        CompilationError,
        match=r"the kernel calls x (\(the call at line \d+\) )?with a start, duration or "
        r"period outside 0 to 2\^50",
    ):
        pulse.compile(kernel).lower(q, *args)


def test_a_dropped_kernel_that_calls_definitions_is_freed_at_once(lengths):
    """The dispatcher of a kernel whose qudits are bound at each call, keyed
    by the definitions it calls, is no cycle: it goes when it is dropped."""

    @pulse.kernel
    def bound(q: pulse.Qudit, amp: float):
        call("x", q, amp=amp)

    collecting = gc.isenabled()
    gc.disable()
    try:
        compiled = pulse.compile(bound)
        compiled.lower(lengths.qudits[2], 0.2)
        held = weakref.ref(compiled._dispatch)
        del compiled
        assert held() is None
    finally:
        if collecting:
            gc.enable()


@pulse.kernel
def mix_bound(q: pulse.Qudit, r: pulse.Qudit, amp: float):
    call("x", q, amp=amp)
    call("gap", q, g=8.0, amp=0.25)
    call("mix", q, r, n1=24, amp=0.1, n2=32)
    call("x", r, amp=0.3)


@pulse.kernel
def mix_fixed(q, r, amp: float):
    call("x", q, amp=amp)
    call("gap", q, g=8.0, amp=0.25)
    call("mix", q, r, n1=24, amp=0.1, n2=32)
    call("x", r, amp=0.3)


@pulse.kernel
def mix_bound_numbers(q: pulse.Qudit, r: pulse.Qudit):
    call("x", q, amp=0.2)
    call("gap", q, g=8.0, amp=0.25)
    call("mix", q, r, n1=24, amp=0.1, n2=32)
    call("x", r, amp=0.3)


@pulse.kernel
def mix_fixed_numbers(q, r):
    call("x", q, amp=0.2)
    call("gap", q, g=8.0, amp=0.25)
    call("mix", q, r, n1=24, amp=0.1, n2=32)
    call("x", r, amp=0.3)


def as_driven(program):
    """The export of *program* without what names its values and lines: a
    kernel whose qudits are bound at each call names them by slot."""
    out = exported(program)
    for key in ("program_id", "symbols", "lines"):
        out.pop(key, None)
    for event in out["events"]:
        event.pop("symbols", None)
    return out


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("numbers", [False, True])
def test_qudits_bound_at_each_call_place_a_definition_whose_lines_start_apart_whole(
    lengths, policy, numbers
):
    """With qudits bound at each call, a definition whose lines start apart
    (mix: the second qudit's drive 4 cycles after the first's) is placed as
    one, with a float argument of the kernel or without: the program is the
    one of the kernel compiled for its qudits."""
    bound, fixed = (mix_bound_numbers, mix_fixed_numbers) if numbers else (mix_bound, mix_fixed)
    args = () if numbers else (0.2,)
    for a, b in ((2, 3), (5, 7)):
        q, r = lengths.qudits[a], lengths.qudits[b]
        ours = pulse.compile(bound, schedule=policy).lower(q, r, *args)
        theirs = pulse.compile(fixed, schedule=policy).lower(q, r, *args)
        assert events(ours) == events(theirs)
        # r's drive starts 4 cycles after q's in mix (q's 24-cycle drive
        # after x's 40, gap's 16 + 8 + 16).
        mixed = [e for e in events(ours) if e[1] == b]
        assert mixed[0][2] == [e for e in events(ours) if e[1] == a][-1][2] + 4
        assert as_driven(ours) == as_driven(theirs)


@pulse.kernel(schedule="asap")
def x_block(q):
    call("x", q, amp=0.2)


@pulse.kernel(schedule="asap")
def x_and_drive_block(q, r):
    call("x", q, amp=0.2)
    drive(get_drive_line(r), square(16, 0.1))


@pulse.kernel
def x_block_then_drive(q):
    x_block(q)
    drive(get_drive_line(q), square(16, 0.1))


@pulse.kernel
def x_block_alone(q):
    x_block(q)


@pulse.kernel
def drive_then_block_then_x(q, r):
    drive(get_drive_line(r), square(64, 0.1))
    x_and_drive_block(q, r)
    call("x", r, amp=0.3)


@pulse.kernel
def drive_then_block_then_x_bound(q: pulse.Qudit, r: pulse.Qudit):
    drive(get_drive_line(r), square(64, 0.1))
    x_and_drive_block(q, r)
    call("x", r, amp=0.3)


@pulse.kernel
def drive_then_block_then_x_of(q: pulse.Qudit, r: pulse.Qudit, w: float):
    drive(get_drive_line(r), square(w * pulse.ns, 0.1))
    x_and_drive_block(q, r)
    call("x", r, amp=0.3)


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_schedule_block_that_calls_a_definition_is_placed_whole(lengths, policy):
    """A kernel with its own schedule that calls a definition is placed as
    one block: what follows it on its lines starts after the call ends, and
    its program reads and exports with its qudits bound at each call too.
    (No call is left in the program of the block alone:
    test/Python/kernel_calls_written_out.py.)"""
    q, r = lengths.qudits[2], lengths.qudits[3]
    program = pulse.compile(x_block_then_drive, schedule=policy).lower(q)
    assert events(program) == [("drive", 2, 0, 40), ("drive", 2, 40, 16)]
    alone = pulse.compile(x_block_alone, schedule=policy).lower(q)
    assert events(alone) == [("drive", 2, 0, 40)]
    assert len(alone.export_to_controller()["events"]) == 1
    fixed = pulse.compile(drive_then_block_then_x, schedule=policy).lower(q, r)
    # r is driven for 64 cycles first; the block takes q and r whole, so
    # its call of x starts when r is free, its drive of r with it.
    assert events(fixed) == [
        ("drive", 3, 0, 64),
        ("drive", 2, 64, 40),
        ("drive", 3, 64, 16),
        ("drive", 3, 80, 40),
    ]
    bound = pulse.compile(drive_then_block_then_x_bound, schedule=policy).lower(q, r)
    assert events(bound) == events(fixed)
    assert as_driven(bound) == as_driven(fixed)
    widths = pulse.compile(drive_then_block_then_x_of, schedule=policy)
    assert events(widths.lower(q, r, 32.0)) == events(fixed)


def test_programs_of_qudits_bound_at_each_call_read_back_in_another_process(lengths, tmp_path):
    """A program of a kernel whose qudits are bound at each call, pickled,
    reads back in a new process with the schedule it had."""
    import subprocess
    import sys
    from pathlib import Path

    program = pulse.compile(mix_bound).lower(lengths.qudits[2], lengths.qudits[3], 0.2)
    (tmp_path / "program.pkl").write_bytes(pickle.dumps(program))
    read = (
        "import pickle, sys; "
        "p = pickle.load(open(sys.argv[1], 'rb')); "
        "print([(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in p.schedule]); "
        "print(type(p).__name__, len(p.export_to_controller()['events']))"
    )
    done = subprocess.run(
        [sys.executable, "-c", read, str(tmp_path / "program.pkl")],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    assert done.returncode == 0, done.stderr
    schedule, kind = done.stdout.splitlines()
    assert schedule == repr(events(program))
    assert kind == f"{type(program).__name__} {len(program.export_to_controller()['events'])}"


@pulse.classical(max_latency_ns=0)
def passed_on(x: float) -> float:
    return x


@pulse.kernel(schedule="asap")
def mix_then_answer(q, r):
    drive(get_drive_line(q), square(64, 0.1))
    call("mix", q, r, n1=24, amp=0.3, n2=32)
    readout(get_readout_line(r), square(64, 0.05))
    drive(get_drive_line(q), square(16, passed_on.submit(0.01).result()))


@pulse.kernel(schedule="asap")
def mix_then_number(q, r):
    drive(get_drive_line(q), square(64, 0.1))
    call("mix", q, r, n1=24, amp=0.3, n2=32)
    readout(get_readout_line(r), square(64, 0.05))
    drive(get_drive_line(q), square(16, 0.01))


def test_a_kernel_that_calls_a_definition_and_a_classical_function_simulates_its_schedule(lengths):
    """Simulation and emulation schedule a program that calls a classical
    function again: each definition it calls is placed there as in the
    program, whole (mix: r's drive 4 cycles after q's)."""
    from cudaq_pulse.classical import emulation

    q, r = lengths.qudits[2], lengths.qudits[3]
    answered = pulse.compile(mix_then_answer).lower(q, r)
    numbered = pulse.compile(mix_then_number).lower(q, r)
    driven = [e for e in events(answered) if e[0] in ("drive", "readout")]
    assert driven == [e for e in events(numbered) if e[0] in ("drive", "readout")]
    assert ("drive", 3, 68, 32) in driven
    ours = pulse.simulate(answered, levels=2, seed=1)
    theirs = pulse.simulate(numbered, levels=2, seed=1)
    assert np.allclose(
        np.real(np.diag(np.asarray(ours.density_matrix))),
        np.real(np.diag(np.asarray(theirs.density_matrix))),
        atol=1e-9,
    )
    # The request leaves once r's readout has ended, as the program's
    # submit event says.
    submit = next(e for e in answered.schedule if e.kind == "submit")
    run = emulation.emulate(answered, shots_count=1, seed=1, service_time="none")
    assert run.calls[0][0].submit_ns == pytest.approx(submit.start_cycles / lengths.clock_ghz)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("numbers", [False, True])
def test_qudits_bound_at_each_call_on_lines_the_control_system_lists(lengths, policy, numbers):
    """A control system that lists a drive and a readout line for every
    qudit, two of them delayed, gives the lines a definition plays on: a
    kernel whose qudits are bound at each call compiles for it, and each
    call, scheduled again on the delayed lines, places every definition
    whole, as the kernel compiled for its qudits does."""
    listed = lengths.replace(
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    drive_lines=[
                        DriveLine(i, delay_ns=4.0 if i in (3, 5) else 0.0) for i in range(17)
                    ],
                    readout_lines=[ReadoutLine(i) for i in range(17)],
                )
            ]
        )
    )
    bound, fixed = (mix_bound_numbers, mix_fixed_numbers) if numbers else (mix_bound, mix_fixed)
    args = () if numbers else (0.2,)
    for a, b in ((2, 3), (4, 6)):
        q, r = listed.qudits[a], listed.qudits[b]
        ours = pulse.compile(bound, schedule=policy).lower(q, r, *args)
        theirs = pulse.compile(fixed, schedule=policy).lower(q, r, *args)
        assert events(ours) == events(theirs)
        assert as_driven(ours) == as_driven(theirs)


@pulse.kernel
def kept_wait_beside_a_call(q, r, w: float, amp: float):
    drive(get_drive_line(q), square(64, 0.1))
    pulse.ops.wait(get_drive_line(r), w * pulse.ns)
    call("mix", q, r, n1=24, amp=amp, n2=32)
    drive(get_drive_line(q), square(16, 0.1))


def test_a_call_beside_a_float_wait_keeps_its_lengths(lengths):
    """The wait's length argument is found through the module with the
    calls written out: the program keeps a module for its lengths, and
    each new length is put into it."""
    q, r = lengths.qudits[2], lengths.qudits[3]
    generic = pulse.compile(kept_wait_beside_a_call).lower(q, r, 24.0, 0.2).generic
    assert generic._module.keeps_lengths()
    assert list(generic._module.length_positions()) == [0]


@pulse.kernel
def bus_mix(a, b):
    call("x", a, amp=0.2)
    call("x", b, amp=0.2)
    call("rz", a, phi=0.5)
    call("rz", b, phi=0.5)
    call("gap", a, g=8.0, amp=0.2)
    call("gap", b, g=8.0, amp=0.2)
    drive(get_drive_line(a), square(64, 0.1))
    call("rz", a, phi=0.5)
    call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)
    call("x", b, amp=0.2)


def _mix_offset(found):
    first = next(e for e in found if e[0] == "drive" and e[1] == 0 and e[3] == 24)
    second = next(e for e in found if e[0] == "drive" and e[1] == 1 and e[3] == 32)
    return second[2] - first[2]


def _spaced(cycles):
    from cudaq_pulse.controller import UpdateBus

    bus = UpdateBus(drive_lines=[0, 1], cycles_per_update=cycles)
    return pulse.ControlSystem(
        controllers=[pulse.Controller(update_buses=[bus], space_updates=True)]
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_spacing_on_a_bus_holds_a_call_back_whole(lengths, policy):
    """Spacing for an update bus holds a call back whole: no operation
    starts earlier than without spacing, and a definition's operations keep
    their places in each call (mix: b's drive 4 cycles after a's)."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    free = events(pulse.compile(bus_mix, schedule=policy).lower(a, b))
    spaced = events(pulse.compile(bus_mix, schedule=policy, control_system=_spaced(4)).lower(a, b))
    assert [e[:2] + e[3:] for e in spaced] == [e[:2] + e[3:] for e in free]
    assert all(s[2] >= f[2] for s, f in zip(spaced, free, strict=True))
    assert _mix_offset(free) == _mix_offset(spaced) == 4
    # A late schedule leaves nothing to space here.
    assert (spaced == free) == (policy in ("alap", "alap_rcp"))


@pulse.kernel
def held_after_an_outcome(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)


def _apart(cycles=None):
    """Qudit a's lines on one controller and b's on another; with *cycles*,
    each spaces the updates of its drive line's bus."""
    from cudaq_pulse.controller import UpdateBus

    def controller(line):
        if cycles is None:
            return pulse.Controller(drive_lines=[line], readout_lines=[line])
        bus = UpdateBus(drive_lines=[line], cycles_per_update=cycles)
        return pulse.Controller(
            drive_lines=[line], readout_lines=[line], update_buses=[bus], space_updates=True
        )

    return pulse.ControlSystem(controllers=[controller(0), controller(1)])


@pytest.mark.parametrize("policy", POLICIES)
def test_a_held_call_after_an_outcome_on_two_controllers(lengths, policy):
    """mix reads b's tone, which an arm on a's outcome changes in each
    round: spaced on two controllers, the program has the same operations
    as unspaced, none earlier, under the forward and the backward pass
    alike. A smoke test: no spacing found holds this call back (nor the
    loop-free program with b's line fetched before the if), so the
    backward pass's hold of a call is not reached here. It also covers rz
    fetching b's line in an arm inside the kept loop, which the loop
    fetches once, before it."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    held = pulse.compile(held_after_an_outcome, schedule=policy, control_system=_apart(4))
    try:
        spaced = events(held.lower(a, b))
    except CompilationError as refused:
        if policy in ("alap", "alap_rcp") and "schedule='asap'" in str(refused):
            pytest.skip("a late schedule of a program that takes values is not spaced")
        raise
    free = pulse.compile(held_after_an_outcome, schedule=policy, control_system=_apart())
    free = events(free.lower(a, b))
    assert [e[:2] + e[3:] for e in spaced] == [e[:2] + e[3:] for e in free]
    assert all(s[2] >= f[2] for s, f in zip(spaced, free, strict=True))


@pytest.mark.parametrize("policy", POLICIES)
def test_spacing_refuses_to_pull_a_call_apart(lengths, policy):
    """mix drives b 4 cycles after a; a bus that needs 8 cycles between
    updates cannot space them without moving one drive of the call apart
    from the other, so spacing says so instead."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    compiled = pulse.compile(bus_mix, schedule=policy, control_system=_spaced(8))
    with pytest.raises(CompilationError, match=r"did not settle: .* moves with the drive"):
        compiled.lower(a, b)


@pulse.kernel
def bus_by_hand(a, b):
    drive(get_drive_line(a), square(40, 0.2))
    drive(get_drive_line(b), square(40, 0.2))
    shift_phase(get_drive_line(a).tone, 0.5)
    shift_phase(get_drive_line(b).tone, 0.5)
    drive(get_drive_line(a), square(16, 0.2))
    wait(get_drive_line(a), 8)
    drive(get_drive_line(a), square(16, 0.2))
    drive(get_drive_line(b), square(16, 0.2))
    wait(get_drive_line(b), 8)
    drive(get_drive_line(b), square(16, 0.2))


@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_calls_spaced_on_a_bus_as_the_program_written_out_by_hand(lengths, policy):
    """bus_calls spaced is the same program written out by hand, spaced: the
    held-back gap keeps its 24 cycles between drives, nothing starts
    earlier than unspaced."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    ours = events(pulse.compile(bus_calls, schedule=policy, control_system=_spaced(8)).lower(a, b))
    theirs = events(
        pulse.compile(bus_by_hand, schedule=policy, control_system=_spaced(8)).lower(a, b)
    )
    free = events(pulse.compile(bus_calls, schedule=policy).lower(a, b))
    assert [e for e in ours if e[0] == "drive"] == [e for e in theirs if e[0] == "drive"]
    assert all(s[2] >= f[2] for s, f in zip(ours, free, strict=True))
    for line in (0, 1):
        gap = [e[2] for e in ours if e[0] == "drive" and e[1] == line and e[3] == 16]
        assert gap[1] - gap[0] == 24


@pytest.mark.parametrize("policy", ["alap", "alap_rcp"])
def test_calls_spaced_late_on_a_bus_as_the_program_written_out_by_hand(lengths, policy):
    """A late schedule spaces bus_calls by moving a's calls ahead whole, as
    it moves the program written out by hand: the same drives, but for the
    second drive of a's gap, which the call keeps 24 cycles after the first
    where the program by hand moves its first drive ahead alone."""
    from cudaq_pulse.controller import check

    a, b = lengths.qudits[0], lengths.qudits[1]
    machine = _spaced(8)
    program = pulse.compile(bus_calls, schedule=policy, control_system=machine).lower(a, b)
    ours = [e for e in events(program) if e[0] == "drive"]
    theirs = [
        e
        for e in events(
            pulse.compile(bus_by_hand, schedule=policy, control_system=machine).lower(a, b)
        )
        if e[0] == "drive"
    ]
    moved = [(o, t) for o, t in zip(ours, theirs, strict=True) if o != t]
    assert moved == [(("drive", 0, 64, 16), ("drive", 0, 72, 16))]
    assert check(program, machine.controllers[0]) == []


@pulse.kernel
def bus_calls_valued(a, b, g: float, amp: float):
    call("x", a, amp=amp)
    call("x", b, amp=0.2)
    call("rz", a, phi=0.5)
    call("rz", b, phi=0.5)
    call("gap", a, g=g, amp=0.2)
    call("gap", b, g=8.0, amp=amp)


def _bus_calls_with(g, amp):
    @pulse.kernel
    def fixed(a, b):
        call("x", a, amp=amp)
        call("x", b, amp=0.2)
        call("rz", a, phi=0.5)
        call("rz", b, phi=0.5)
        call("gap", a, g=g, amp=0.2)
        call("gap", b, g=8.0, amp=amp)

    return fixed


@pytest.mark.parametrize("policy", POLICIES)
def test_calls_spaced_on_a_bus_keep_their_places_when_values_change(lengths, policy):
    """A program of calls that takes values is spaced under each schedule,
    and a change of its values places the calls as a compile with the new
    numbers does, spaced."""
    from cudaq_pulse.controller import check

    a, b = lengths.qudits[0], lengths.qudits[1]
    machine = _spaced(8)
    program = pulse.compile(bus_calls_valued, schedule=policy, control_system=machine).lower(
        a, b, 8.0, 0.2
    )
    for g, amp, view in (
        (8.0, 0.2, program),
        (24.0, 0.3, program.rebind({"g": 24.0, "amp": 0.3})),
    ):
        fresh = pulse.compile(
            _bus_calls_with(g, amp), schedule=policy, control_system=machine
        ).lower(a, b)
        assert events(view) == events(fresh)
        assert check(view, machine.controllers[0]) == []


@pulse.kernel
def held_past_an_outcome_by_call(a, b, c):
    m = call("mz", a, amp=0.1)
    drive(get_drive_line(b), square(16, 0.2))
    shift_phase(get_drive_line(b).tone, 0.5)
    wait(get_drive_line(c), 62)
    shift_phase(get_drive_line(c).tone, 0.5)
    if m:
        call("x", b, amp=0.2)


@pulse.kernel
def held_past_an_outcome_by_hand(a, b, c):
    m = call("mz", a, amp=0.1)
    drive(get_drive_line(b), square(16, 0.2))
    shift_phase(get_drive_line(b).tone, 0.5)
    wait(get_drive_line(c), 62)
    shift_phase(get_drive_line(c).tone, 0.5)
    if m:
        drive(get_drive_line(b), square(40, 0.2))


def _updates(program):
    return [
        (e["kind"], e["line"], e["start_cycles"])
        for e in program.export_to_controller()["events"]
        if e["kind"] in ("drive", "frame_update")
    ]


@pytest.mark.parametrize("policy", POLICIES)
def test_an_update_an_outcome_starts_is_held_past_the_slack_of_its_line(lengths, policy):
    """x in the arm on a's outcome (T = 64) is an update of b's tone 2
    cycles after c's at T - 2, on a bus of 8 cycles; b's line has been idle
    since cycle 16, so holding x back 6 cycles keeps it at T. Spacing holds
    it back further until it moves, then back to T + 6, as the same drive
    written out by hand. A late schedule leaves nothing to space here."""
    from cudaq_pulse.controller import UpdateBus, check

    bus = UpdateBus(drive_lines=[1, 2], cycles_per_update=8)
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(update_buses=[bus], space_updates=True)]
    )
    q = lengths.qudits[:3]
    ours, theirs = (
        pulse.compile(k, schedule=policy, control_system=machine).lower(*q)
        for k in (held_past_an_outcome_by_call, held_past_an_outcome_by_hand)
    )
    free = _updates(pulse.compile(held_past_an_outcome_by_call, schedule=policy).lower(*q))
    assert _updates(ours) == _updates(theirs)
    assert check(ours, machine.controllers[0]) == check(theirs, machine.controllers[0]) == []
    if policy in ("alap", "alap_rcp"):
        assert _updates(ours) == free
        return
    held = [u for u in _updates(ours) if u[0] == "drive" and u[2] >= 64]
    assert held == [("drive", 2, 70)]
    assert ("drive", 2, 64) in free


@pulse.kernel
def bus_calls_bound(a: pulse.Qudit, b: pulse.Qudit):
    call("x", a, amp=0.2)
    call("x", b, amp=0.2)
    call("rz", a, phi=0.5)
    call("rz", b, phi=0.5)
    call("gap", a, g=8.0, amp=0.2)
    call("gap", b, g=8.0, amp=0.2)


@pytest.mark.parametrize("policy", POLICIES)
def test_calls_of_qudits_bound_at_each_call_meet_the_bus_of_those_qudits(lengths, policy):
    """A kernel compiled once for qudits bound at each call is placed on
    each call's qudits: off every bus it is the program the qudits give
    unspaced; on a bus, of 8 cycles or of 16, it is refused naming that
    bus, which its placement does not space."""
    from cudaq_pulse.controller import ControllerLimitError, UpdateBus, check

    buses = [
        UpdateBus(drive_lines=[0, 1], cycles_per_update=8),
        UpdateBus(drive_lines=[2, 3], cycles_per_update=16),
    ]
    controller = pulse.Controller(update_buses=buses, space_updates=True)
    machine = pulse.ControlSystem(controllers=[controller])
    compiled = pulse.compile(bus_calls_bound, schedule=policy, control_system=machine)
    q = lengths.qudits
    off = compiled.lower(q[4], q[5])
    assert check(off, controller) == []
    assert events(off) == events(pulse.compile(bus_calls, schedule=policy).lower(q[4], q[5]))
    for pair, (index, cycles) in (((q[0], q[1]), (0, 8)), ((q[2], q[3]), (1, 16))):
        with pytest.raises(
            ControllerLimitError, match=rf"update bus {index} .* per {cycles} cycles"
        ):
            compiled.lower(*pair)


@pulse.kernel
def looped_on_a_bus(q0, q1, q2, q3):
    for _ in range(3):
        drive(get_drive_line(q2), square(16, 0.1))
        shift_phase(get_drive_line(q0).tone, 0.5)
        drive(get_drive_line(q0), square(8, 0.2))
    wait(get_drive_line(q3), 4)
    wait(get_drive_line(q1), 8)
    shift_phase(get_drive_line(q1).tone, 0.25)


@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_spacing_a_loop_without_calls_settles_over_its_rounds(plain, policy):
    """An update held back in a rolled loop meets the same op of the next
    iteration at the same gap; without a call that is no reason to stop,
    and the rounds settle as before."""
    found = events(
        pulse.compile(looped_on_a_bus, schedule=policy, control_system=_spaced(8)).lower(
            *plain.qudits[:4]
        )
    )
    drives = [(e[1], e[2]) for e in found if e[0] == "drive"]
    assert drives == [(2, 0), (0, 0), (2, 16), (0, 8), (2, 32), (0, 16)]


@pulse.kernel
def rz_by_call(q0, q1, q2):
    pulse.ops.shift_frequency(get_drive_line(q2).tone, -2.0e6)
    call("rz", q2, phi=0.7)
    drive(get_drive_line(q0), square(40, 0.3))


@pulse.kernel
def rz_by_hand(q0, q1, q2):
    pulse.ops.shift_frequency(get_drive_line(q2).tone, -2.0e6)
    shift_phase(get_drive_line(q2).tone, 0.7)
    drive(get_drive_line(q0), square(40, 0.3))


@pytest.mark.parametrize("policy", ["asap", "rcp"])
@pytest.mark.parametrize("delays", [{}, {2: 8.0}, {0: 2.0, 2: 8.0}])
def test_a_call_on_a_delayed_line_is_spaced_as_written_out(lengths, policy, delays):
    """A call held back on a line whose delay places it starts as late as
    the same update written out by hand."""
    lines = [DriveLine(i, delay_ns=delays.get(i, 0.0)) for i in range(4)]
    from cudaq_pulse.controller import UpdateBus

    bus = UpdateBus(drive_lines=[2, 3], cycles_per_update=12)
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=lines, update_buses=[bus], space_updates=True)]
    )
    q = lengths.qudits[:3]
    ours = pulse.compile(rz_by_call, schedule=policy, control_system=machine).lower(*q)
    theirs = pulse.compile(rz_by_hand, schedule=policy, control_system=machine).lower(*q)
    assert ours.export_to_controller()["events"] == theirs.export_to_controller()["events"]


SF = RZ.replace("@rz(%phi: f64", "@sf(%df: f64").replace(
    "pulse.shift_phase %t, %phi", "pulse.shift_frequency %t, %df"
)


@pulse.kernel
def sf_after_a_wait_by_call(q0, q1):
    drive(get_drive_line(q1), square(8, 0.1))
    wait(get_drive_line(q1), 20)
    call("sf", q1, df=5.0e6)
    drive(get_drive_line(q1), square(16, 0.1))


@pulse.kernel
def sf_after_a_wait_by_hand(q0, q1):
    drive(get_drive_line(q1), square(8, 0.1))
    wait(get_drive_line(q1), 20)
    pulse.ops.shift_frequency(get_drive_line(q1).tone, 5.0e6)
    drive(get_drive_line(q1), square(16, 0.1))


@pulse.kernel
def rz_after_a_wait_by_call(q0, q1):
    wait(get_drive_line(q1), 6)
    call("rz", q1, phi=0.7)


@pulse.kernel
def rz_after_a_wait_by_hand(q0, q1):
    wait(get_drive_line(q1), 6)
    shift_phase(get_drive_line(q1).tone, 0.7)


@pulse.kernel
def rz_before_late_drives_by_call(q0, q1, q2):
    call("rz", q0, phi=0.7)
    pulse.ops.shift_frequency(get_drive_line(q1).tone, 1.0e6)
    call("rz", q2, phi=0.7)
    drive(get_drive_line(q2), square(8, 0.2))
    shift_phase(get_drive_line(q2).tone, 0.5)
    pulse.ops.shift_frequency(get_drive_line(q1).tone, 1.0e6)
    pulse.ops.shift_frequency(get_drive_line(q0).tone, -2.0e6)
    call("x", q2, amp=0.3)
    drive(get_drive_line(q0), square(16, 0.2))


@pulse.kernel
def rz_before_late_drives_by_hand(q0, q1, q2):
    shift_phase(get_drive_line(q0).tone, 0.7)
    pulse.ops.shift_frequency(get_drive_line(q1).tone, 1.0e6)
    shift_phase(get_drive_line(q2).tone, 0.7)
    drive(get_drive_line(q2), square(8, 0.2))
    shift_phase(get_drive_line(q2).tone, 0.5)
    pulse.ops.shift_frequency(get_drive_line(q1).tone, 1.0e6)
    pulse.ops.shift_frequency(get_drive_line(q0).tone, -2.0e6)
    drive(get_drive_line(q2), square(40, 0.3))
    drive(get_drive_line(q0), square(16, 0.2))


# Two qudits' tones changed by one definition: vz2 changes both, xz drives
# the first and then changes the second's tone, whose line it does not use.
VZ2 = (
    _ALIASES
    + """module {
  func.func @vz2(%p0: f64, %p1: f64, %a: !pulse.qudit, %b: !pulse.qudit) """
    + _TIMED
    + """ {
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!d, !t)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!d, !t)
    %ta1 = pulse.shift_phase %ta, %p0 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    %tb1 = pulse.shift_phase %tb, %p1 <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    return
  }
}"""
)
XZ = (
    _ALIASES
    + """module {
  func.func @xz(%amp: f64, %p1: f64, %a: !pulse.qudit, %b: !pulse.qudit) """
    + _TIMED
    + """ {
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 40 : i64
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!d, !t)
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %tb1 = pulse.shift_phase %tb, %p1 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !t, f64 -> !t
    return
  }
}"""
)


@pulse.kernel
def vz2_after_waits_by_call(q0, q1):
    wait(get_drive_line(q0), 20)
    wait(get_drive_line(q1), 60)
    call("vz2", q0, q1, p0=0.3, p1=0.5)
    drive(get_drive_line(q0), square(40, 0.1))
    drive(get_drive_line(q1), square(40, 0.1))


@pulse.kernel
def vz2_after_waits_by_hand(q0, q1):
    wait(get_drive_line(q0), 20)
    wait(get_drive_line(q1), 60)
    shift_phase(get_drive_line(q0).tone, 0.3)
    shift_phase(get_drive_line(q1).tone, 0.5)
    drive(get_drive_line(q0), square(40, 0.1))
    drive(get_drive_line(q1), square(40, 0.1))


@pulse.kernel
def xz_after_a_wait_by_call(q0, q1):
    wait(get_drive_line(q1), 100)
    call("xz", q0, q1, amp=0.2, p1=0.5)
    drive(get_drive_line(q1), square(40, 0.1))


@pulse.kernel
def xz_after_a_wait_by_hand(q0, q1):
    wait(get_drive_line(q1), 100)
    drive(get_drive_line(q0), square(40, 0.2))
    shift_phase(get_drive_line(q1).tone, 0.5)
    drive(get_drive_line(q1), square(40, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("spaced", [False, True], ids=["free", "bus"])
@pytest.mark.parametrize(
    "ours, theirs, qudits",
    [
        (sf_after_a_wait_by_call, sf_after_a_wait_by_hand, 2),
        (rz_after_a_wait_by_call, rz_after_a_wait_by_hand, 2),
        (rz_before_late_drives_by_call, rz_before_late_drives_by_hand, 3),
        (vz2_after_waits_by_call, vz2_after_waits_by_hand, 2),
        (xz_after_a_wait_by_call, xz_after_a_wait_by_hand, 2),
    ],
    ids=["sf", "rz", "rz_late", "vz2", "xz"],
)
def test_a_call_that_changes_a_tone_after_a_wait_does_so_after_it(
    plain, ours, theirs, qudits, spaced, policy
):
    """A call's change of a tone whose line its definition does not
    otherwise use is made where that line is in the program, after a wait on
    it, as the change written out is, under every schedule: the same events,
    and the drives after it the same phase. xz drives its first qudit where
    the program by hand does, and its change waits for the second's line."""
    system = plain.replace(mlir_definitions={"sf": SF, "rz": RZ, "x": X, "vz2": VZ2, "xz": XZ})
    machine = _spaced(8) if spaced else None
    q = system.qudits[:qudits]
    found = [
        pulse.compile(kernel, schedule=policy, control_system=machine)
        .lower(*q)
        .export_to_controller()["events"]
        for kernel in (ours, theirs)
    ]
    assert found[0] == found[1]


@pulse.kernel
def xz_then_in_an_arm_by_call(q0, q1):
    call("xz", q0, q1, amp=0.2, p1=0.5)
    m = call("mz", q0, amp=0.1)
    if m:
        call("xz", q0, q1, amp=0.2, p1=0.5)
    drive(get_drive_line(q1), square(40, 0.1))


@pulse.kernel
def xz_then_in_an_arm_by_hand(q0, q1):
    drive(get_drive_line(q0), square(40, 0.2))
    shift_phase(get_drive_line(q1).tone, 0.5)
    m = call("mz", q0, amp=0.1)
    if m:
        drive(get_drive_line(q0), square(40, 0.2))
        shift_phase(get_drive_line(q1).tone, 0.5)
    drive(get_drive_line(q1), square(40, 0.1))


def _tone_changes(program):
    """Each change of a tone the export makes, without its id or start."""
    return sorted(
        repr(sorted((k, v) for k, v in u.items() if k not in ("id", "start_cycles")))
        for e in program.export_to_controller()["events"]
        for u in e.get("frame_updates", ())
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_called_in_and_out_of_an_arm_keeps_its_change_in_the_arm(plain, policy):
    """xz is called once outside a branch, where its change of the second
    qudit's tone is written in place, and once in an arm, where the call
    stays a call: that call still makes the change."""
    system = plain.replace(mlir_definitions={"xz": XZ, "mz": MZ})
    q = system.qudits[:2]
    ours, theirs = (
        pulse.compile(kernel, schedule=policy).lower(*q)
        for kernel in (xz_then_in_an_arm_by_call, xz_then_in_an_arm_by_hand)
    )
    assert len(_tone_changes(theirs)) >= 2
    assert _tone_changes(ours) == _tone_changes(theirs)


_TIMED_CALLEE = "pulse.schedule_state = #pulse.schedule_state<timed>"
_AT = "<{duration_cycles = 0 : i64, start_cycles = 0 : i64}>"


def _square(name, cycles, amp="0.25"):
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant {amp} : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name}"
        " : i64, f64, f64 -> !pulse.waveform\n"
    )


def _wait(line, cycles, out, name):
    return (
        f"    %c{name} = arith.constant {cycles} : i64\n"
        f"    %l{name} = pulse.duration_from_int %c{name} : (i64) -> !pulse.duration\n"
        f"    {out} = pulse.wait {line}, %l{name} : (!d, !pulse.duration) -> !d\n"
    )


def _shot(callee, body):
    return (
        _ALIASES
        + "module {\n"
        + callee
        + "  func.func @kernel(%q: !pulse.qudit, %o: !pulse.qudit) {\n"
        + "    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)\n"
        + "    %b, %bt = pulse.get_drive_line %o : (!pulse.qudit) -> (!d, !t)\n"
        + body
        + "    return\n  }\n}\n"
    )


def _tone_then_drive(form):
    """@f takes its lines before its tones; it changes a's tone and drives a
    8 cycles later. b is busy for 80 cycles, a waits 20."""
    callee = (
        "  func.func private @f(%a: !d, %b: !d, %at: !t, %bt: !t) -> (!d, !d, !t, !t)"
        f" attributes {{pulse.length_cycles = 48 : i64, {_TIMED_CALLEE}}} {{\n"
        "    %p = arith.constant 0.5 : f64\n"
        f"    %at1 = pulse.shift_phase %at, %p {_AT} : !t, f64 -> !t\n"
        + _square("f", 40)
        + "    %a1, %at2 = pulse.drive %a, %wf, %at1"
        " <{duration_cycles = 40 : i64, start_cycles = 8 : i64}>"
        " : !d, !pulse.waveform, !t -> !d, !t\n"
        "    return %a1, %b, %at2, %bt : !d, !d, !t, !t\n  }\n"
    )
    body = (
        _square("b", 80)
        + "    %b1, %bt1 = pulse.drive %b, %wb, %bt : !d, !pulse.waveform, !t -> !d, !t\n"
        + _wait("%a", 20, "%a1", "w")
    )
    if form == "call":
        body += (
            "    %r:4 = pulse.call @f(%a1, %b1, %at, %bt1) : (!d, !d, !t, !t) -> (!d, !d, !t, !t)\n"
        )
        a, at = "%r#0", "%r#2"
    else:
        body += (
            "    %p = arith.constant 0.5 : f64\n"
            "    %at1 = pulse.shift_phase %at, %p : !t, f64 -> !t\n"
            + _wait("%a1", 8, "%a2", "v")
            + _square("f", 40)
            + "    %a3, %at2 = pulse.drive %a2, %wf, %at1 : !d, !pulse.waveform, !t -> !d, !t\n"
        )
        a, at = "%a3", "%at2"
    body += (
        _square("x", 40) + f"    %a4, %at4 = pulse.drive {a}, %wx, {at}"
        " : !d, !pulse.waveform, !t -> !d, !t\n"
    )
    return _shot(callee if form == "call" else "", body)


def _other_tone(form):
    """@h takes a's line and b's tone, and changes b's tone; a is busy for
    100 cycles, b waits 30 and then drives with its tone."""
    callee = (
        "  func.func private @h(%a: !d, %bt: !t) -> (!d, !t)"
        f" attributes {{pulse.length_cycles = 0 : i64, {_TIMED_CALLEE}}} {{\n"
        "    %p = arith.constant 0.5 : f64\n"
        f"    %t1 = pulse.shift_phase %bt, %p {_AT} : !t, f64 -> !t\n"
        "    return %a, %t1 : !d, !t\n  }\n"
    )
    body = (
        _square("a", 100)
        + "    %a1, %at1 = pulse.drive %a, %wa, %at : !d, !pulse.waveform, !t -> !d, !t\n"
        + _wait("%b", 30, "%b1", "w")
    )
    if form == "call":
        body += "    %r:2 = pulse.call @h(%a1, %bt) : (!d, !t) -> (!d, !t)\n"
        t = "%r#1"
    else:
        body += (
            "    %p = arith.constant 0.5 : f64\n"
            "    %t2 = pulse.shift_phase %bt, %p : !t, f64 -> !t\n"
        )
        t = "%t2"
    body += (
        _square("x", 40) + f"    %b3, %bt3 = pulse.drive %b1, %wx, {t}"
        " : !d, !pulse.waveform, !t -> !d, !t\n"
    )
    return _shot(callee if form == "call" else "", body)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("program", [_tone_then_drive, _other_tone], ids=["own_line", "other_tone"])
def test_a_loaded_call_changes_a_tone_where_its_line_is(plain, program, policy):
    """In a module written by hand, a call's change of a tone waits for the
    line the caller fetched that tone with, wherever the definition takes it
    among its arguments, and a change of a tone whose line the call does not
    take is made where that line is: the program the changes written out
    give (the wait a definition's offset stands for aside)."""
    q = plain.qudits[:2]
    found = [
        [
            (e["kind"], e["line"], e["start_cycles"], e.get("duration_cycles"), e.get("phase_rad"))
            for e in pulse.load(
                program(form), entry="kernel", qudits=q, schedule=policy
            ).export_to_controller()["events"]
            if e["kind"] != "wait"
        ]
        for form in ("call", "written")
    ]
    assert found[0] == found[1]


# ── Times, keyword-only lengths, runtime values, blocks, nesting ───────────


@pytest.mark.parametrize("clock_ghz", [1.0, 2.0])
def test_a_time_for_a_length_is_cycles_of_the_program_clock(lengths, clock_ghz):
    """A time a call gives a length is that many cycles of the program
    clock, for an f64 length and an i64 one alike, as a duration takes it."""
    system = lengths.replace(clock_ghz=clock_ghz)
    q = system.qudits[10]
    gap_cycles = 12 * clock_ghz
    width_cycles = int(28 * clock_ghz)

    @pulse.kernel
    def timed(q):
        call("gap", q, g=12 * pulse.ns, amp=0.2)
        call("wide", q, amp=0.2, width=28 * pulse.ns)

    @pulse.kernel
    def counted(q):
        call("gap", q, g=gap_cycles, amp=0.2)
        call("wide", q, amp=0.2, width=width_cycles)

    ours = pulse.compile(timed, schedule="asap").lower(q)
    theirs = pulse.compile(counted, schedule="asap").lower(q)
    assert events(ours) == events(theirs)
    assert events(ours)[-1][3] == width_cycles


def test_a_time_where_a_call_takes_a_plain_number_is_refused(lengths):
    q = lengths.replace(clock_ghz=1.0).qudits[10]

    @pulse.kernel
    def amp_in_ns(q):
        call("x", q, amp=0.2 * pulse.ns)

    @pulse.kernel
    def half_cycle(q):
        call("gap", q, g=12.5 * pulse.ns, amp=0.2)

    with pytest.raises(CompilationError, match=r"amp of x is a plain number \(it sets no length\)"):
        pulse.compile(amp_in_ns).lower(q)
    with pytest.raises(CompilationError, match=r"round it with pulse.round_duration"):
        pulse.compile(half_cycle).lower(q)


def test_an_i64_takes_a_whole_float(wide):
    @pulse.kernel
    def whole(q):
        call("wide", q, amp=0.2, width=56.0)

    @pulse.kernel
    def counted(q):
        call("wide", q, amp=0.2, width=56)

    q = wide.qudits[0]
    assert events(pulse.compile(whole).lower(q)) == events(pulse.compile(counted).lower(q))


def test_load_refuses_a_negative_wait(lengths):
    """A wait of no cycles is taken, as before; one below it is not."""
    q = lengths.qudits[10]
    pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": 0.0})
    with pytest.raises(
        CompilationError,
        match=r"the value g sets a length, a whole number of cycles from 0 to 2\*\*53, got -8",
    ):
        pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": -8.0})


# An i64 that sets a wait, and one that sets a waveform's width.
IDLE_SHOT = (
    _ALIASES
    + """module attributes {pulse.param_names = ["idle", "width"]} {
  func.func @shot(%idle: i64, %width: i64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : !d, !pulse.waveform, !t -> !d, !t
    %length = pulse.duration_from_int %idle : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length : (!d, !pulse.duration) -> !d
    %d3, %t3 = pulse.drive %d2, %w, %t1 : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}"""
)


def test_load_takes_an_i64_wait_of_0_and_refuses_a_width_below_1(lengths):
    """A wait of no cycles is a length a program may have, an i64 one as an
    f64 one; a waveform lasts a cycle at least."""
    q = lengths.qudits[10]

    def loaded(idle, width):
        return pulse.load(
            IDLE_SHOT,
            entry="shot",
            qudits=[q],
            schedule="asap",
            values={"idle": idle, "width": width},
        )

    drives = [e.start_cycles for e in loaded(0, 16).schedule if e.kind == "drive"]
    assert drives == [0, 16]
    with pytest.raises(
        CompilationError,
        match=r"the value width sets a length, a whole number of cycles from 1 to 2\*\*53, got 0",
    ):
        loaded(8, 0)


@pytest.mark.parametrize("g", [math.inf, -math.inf, math.nan, 1e300, 2.0**53 + 2])
def test_call_and_load_refuse_a_wait_that_is_not_finite_or_past_2_53(lengths, g):
    q = lengths.qudits[10]
    with pytest.raises((CompilationError, InvalidValueError)):
        pulse.compile(gap_keyword).lower(q, g=g)
    # A value that is not finite is refused before it is read as a length.
    with pytest.raises((CompilationError, InvalidValueError), match=r"\bg\b"):
        pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": g})


def test_a_call_takes_a_wait_of_0_as_load_does(lengths):
    q = lengths.qudits[10]
    program = pulse.compile(gap_keyword).lower(q, g=0.0)
    loaded = pulse.load(GAP_SHOT, entry="shot", qudits=[q], schedule="asap", values={"g": 0.0})
    assert events(program) == events(loaded)


@pulse.kernel
def gap_keyword(q, *, g: float):
    call("gap", q, g=g, amp=0.2)


@pulse.kernel
def gap_star(*qs, g: float):
    call("gap", qs[0], g=g, amp=0.2)


@pytest.mark.parametrize("kernel", [gap_keyword, gap_star], ids=["keyword", "star"])
def test_a_rebind_of_a_keyword_only_length_compiles_again(lengths, kernel):
    q = lengths.qudits[10]
    program = pulse.compile(kernel, schedule="asap").lower(q, g=8.0)
    fresh = pulse.compile(kernel, schedule="asap").lower(q, g=20.0)
    assert events(program) != events(fresh)
    assert events(program.rebind({"g": 20.0})) == events(fresh)


@pulse.kernel
def answered_amp(q):
    call("x", q, amp=passed_on.submit(0.2).result())


@pulse.kernel
def answered_length(q):
    call("gap", q, g=passed_on.submit(8.0).result(), amp=0.2)


@pulse.kernel
def chosen_amp(q):
    m = call("mz", q, amp=0.1)
    amp = 0.1
    if m:
        amp = 0.3
    call("x", q, amp=amp)


@pytest.mark.parametrize("kernel", [answered_amp, answered_length, chosen_amp])
def test_a_value_the_program_computes_while_it_runs_is_refused(lengths, kernel):
    """A call's values are numbers the kernel compiles for, or its float
    arguments: a length and a plain number alike."""
    with pytest.raises(CompilationError, match=r"computes while it runs") as raised:
        pulse.compile(kernel).lower(lengths.qudits[10])
    assert raised.value.code == "runtime_value"


@pulse.kernel(schedule="asap")
def x_amp_block(q, amp: float):
    call("x", q, amp=amp)


@pulse.kernel
def x_amp_block_alone(q, amp: float):
    x_amp_block(q, amp)


@pulse.kernel
def x_amp_in_place(q, amp: float):
    call("x", q, amp=amp)


def test_a_float_argument_through_a_block_s_call_has_the_roles_it_has_in_place(lengths):
    """The roles of a kernel's float arguments are read from the module
    with its calls written out, also where a schedule block holds them."""
    q = lengths.qudits[2]
    blocked = pulse.compile(x_amp_block_alone).lower(q, 0.2)
    in_place = pulse.compile(x_amp_in_place).lower(q, 0.2)
    roles = blocked.generic._module.parameter_roles()
    assert roles == in_place.generic._module.parameter_roles()
    assert "amplitude" in roles[0]


@pulse.kernel
def x_of(q, amp: float):
    call("x", q, amp=amp)


@pulse.kernel
def x_twice_nested(q, amp: float):
    x_of(q, amp)
    x_of(q, amp)


@pulse.kernel
def x_twice_flat(q, amp: float):
    call("x", q, amp=amp)
    call("x", q, amp=amp)


def test_a_kernel_that_calls_a_kernel_that_calls_a_definition(lengths):
    q = lengths.qudits[2]
    nested = pulse.compile(x_twice_nested).lower(q, 0.2)
    flat = pulse.compile(x_twice_flat).lower(q, 0.2)
    same_program(nested, flat)
    assert exported(nested.rebind({"amp": 0.3})) == exported(flat.rebind({"amp": 0.3}))


LOOPED_MZ = (
    _ALIASES
    + """module {
  func.func @mz2(%amp: f64, %q: !pulse.qudit) TIMED {
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %o:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%r0 = %r, %t0 = %rt) -> (!r, !t) {
      %r1, %t1, %m = pulse.readout %r0, %w, %t0, iq
          <{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
          : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
      scf.yield %r1, %t1 : !r, !t
    }
    return
  }
}""".replace("TIMED", _TIMED)
)


def test_a_definition_that_reads_out_in_a_loop_is_refused(plain):
    """A definition holds no loop or branch, so the readouts a call numbers
    are those its body lists, in order, as pulse.load numbers them."""
    from cudaq_pulse import QuantumSystemDefinitionError

    @pulse.kernel
    def numbered(q):
        r = get_readout_line(q)
        for _ in range(2):
            readout(r, square(64, 0.1))
        call("mz2", q, amp=0.1)

    with pytest.raises((QuantumSystemDefinitionError, CompilationError)) as raised:
        looped = plain.replace(mlir_definitions={"mz2": LOOPED_MZ})
        pulse.compile(numbered).lower(looped.qudits[0])
    assert "holds a 'scf.for'" in str(raised.value) or any(
        "holds a 'scf.for'" in p.message for p in getattr(raised.value, "problems", ())
    )


def test_a_definition_on_an_atom(plain):
    """A definition runs on a qudit of another kind: an atom of a
    neutral-atom array, on its own 1 GHz clock."""
    atoms = pulse.systems.atom_array(2).replace(mlir_definitions={"x": X})
    q = atoms.qudits[1]

    @pulse.kernel
    def called(q):
        call("x", q, amp=0.2)

    @pulse.kernel
    def written(q):
        drive(get_drive_line(q), square(40, 0.2))

    assert events(pulse.compile(called).lower(q)) == events(pulse.compile(written).lower(q))
