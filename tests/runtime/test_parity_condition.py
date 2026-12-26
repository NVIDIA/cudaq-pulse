# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A branch on the parity of two measurement results, `if m0 ^ m1:`.

The parity of two results is the most common condition in error correction.
It compiles to one condition that compares the two results' bits, so the
drive is placed once, not once under each arm of nested ifs.

The issue's tests: that the kernel compiles to one drive at cycle 400 whose
condition reads both readouts, that the drive runs on exactly the shots whose
two bits differ, and that a kept loop of 100 rounds exports as the same rounds
written out. Then the forms around it, each against what Python makes of the
same bits: `not`, `==` and `!=`, an else arm, a parity with a third result,
emulated shots, and a parity with the result of the round before. A parity of
three results is refused by name.
"""

from __future__ import annotations

import itertools
import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import emulation
from cudaq_pulse.kernel.ir_builder import CompilationError
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests._exports import written_out_differs

_ROUNDS = 100


def parity(a, b):
    """The issue's kernel: one drive when exactly one of the two results is set."""
    ra, rb, da = get_readout_line(a), get_readout_line(b), get_drive_line(a)
    m0 = readout(ra, square(200 * pulse.ns, 0.05))
    m1 = readout(rb, square(200 * pulse.ns, 0.05))
    if m0 ^ m1:
        drive(da, square(20 * pulse.ns, 0.1))


def parity_in_shots(a, b):
    """The same condition, prepared so the shots say which arm each took:
    both qudits are put in an equal superposition, and the arm flips the
    first one. A shot whose two bits differ leaves the first qudit set where
    it was read, and a shot whose bits agree leaves it as it was read."""
    ra, rb = get_readout_line(a), get_readout_line(b)
    da, db = get_drive_line(a), get_drive_line(b)
    drive(da, da.get_calibration(pulse.gates.X90))
    drive(db, db.get_calibration(pulse.gates.X90))
    sync(da, db, ra, rb)
    m0 = readout(ra, square(200 * pulse.ns, 0.05))
    m1 = readout(rb, square(200 * pulse.ns, 0.05))
    if m0 ^ m1:
        drive(da, da.get_calibration(pulse.gates.X))


def parity_rounds(a, b):
    """The issue's kernel, once per round, in a loop the compile keeps."""
    ra, rb, da = get_readout_line(a), get_readout_line(b), get_drive_line(a)
    for _ in range(_ROUNDS):
        m0 = readout(ra, square(200 * pulse.ns, 0.05))
        m1 = readout(rb, square(200 * pulse.ns, 0.05))
        if m0 ^ m1:
            drive(da, square(20 * pulse.ns, 0.1))
        sync(da, ra, rb)


@pytest.mark.level1
def test_parity_is_one_drive_after_the_later_readout():
    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    program = pulse.kernel(parity).lower(a, b)
    events = program.export_to_controller()["events"]

    drives = [event for event in events if event["kind"] == "drive"]
    assert len(drives) == 1, f"one drive, not one per arm: {drives}"
    assert drives[0]["start_cycles"] == 400, "after the later readout"

    conditions = drives[0]["conditions"]
    assert len(conditions) == 1, "one condition, not one per measurement"
    assert sorted(conditions[0]["readouts"]) == [0, 1], "it reads both readouts"
    assert conditions[0]["test"] == "expression", "a parity is not one readout's is_set"


@pytest.mark.level1
def test_the_drive_runs_on_the_shots_whose_two_bits_differ():
    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    program = pulse.kernel(parity_in_shots).lower(a, b)
    result = pulse.simulate(program, levels=2, dt_ns=0.5, branches="all")

    for read0, read1 in itertools.product((0, 1), repeat=2):
        kept = result.postselect(
            lambda branch, read0=read0, read1=read1: branch.levels == (read0, read1)
        )
        # The flip under the arm turns the first qudit over where the two bits
        # differ, and the arm does not run where they agree.
        # The arm's X is good to about a percent, not exact: on the published
        # device X1 has T1 12.4 us and T2* 5.6 us, which costs about 0.5% over
        # the arm's 20 ns pulse.
        expected = float(not read0) if read0 ^ read1 else float(read0)
        assert kept.level_population(1, qudit=a) == pytest.approx(expected, abs=0.02), (
            read0,
            read1,
        )


@pytest.mark.level1
def test_a_kept_loop_of_parity_rounds_exports_as_written_out():
    from cudaq_pulse import controller

    qs = pulse.quantum_system("transmon_surface17")
    a, b = qs.qudit("X1"), qs.qudit("X2")

    lowered = pulse.kernel(parity_rounds, unroll_threshold=0).lower(a, b)
    rolled = lowered.export_to_controller(version=2)
    assert any(event["kind"] == "loop" for event in rolled["events"]), "the loop is kept"

    flat = lowered.export_to_controller(version=1)
    assert not written_out_differs(flat, controller.unroll(rolled))


# Four qudits that neither decay nor dephase: a, b and c are read, and the
# flag d is driven by a pi pulse where the condition holds, then read.
_DEVICE = pulse.quantum_system(
    name="four",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(4)},
)
_PI_AMP = math.pi / 20  # square(40, _PI_AMP) is a pi pulse


def _flagged(condition: str, *, orelse: bool = False) -> pulse.ScheduledKernel:
    """Readouts m0, m1 and m2 of qudits a, b and c, then a pi pulse on the
    flag d in the arm *condition* takes (its else arm with *orelse*), then a
    readout of the flag."""
    flip = "        drive(f, square(40, PI_AMP))\n"
    arm = flip if not orelse else "        wait(f, 40)\n    else:\n" + flip
    source = (
        "def k(a, b, c, d):\n"
        "    f, rf = get_drive_line(d), get_readout_line(d)\n"
        "    m0 = readout(get_readout_line(a), square(100, 0.05))\n"
        "    m1 = readout(get_readout_line(b), square(100, 0.05))\n"
        "    m2 = readout(get_readout_line(c), square(100, 0.05))\n"
        f"    if {condition}:\n{arm}"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    scope = {"PI_AMP": _PI_AMP}
    exec(compile(source, "<parity>", "exec"), scope)  # noqa: S102 - one kernel per case
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=_DEVICE).lower(*_DEVICE.qudits[:4])


# A condition, whether the flag is driven in its else arm, and when Python
# drives it, from the bits of m0, m1 and m2.
_CONDITIONS = [
    ("m0 ^ m1", False, lambda a, b, c: a ^ b),
    ("not (m0 ^ m1)", False, lambda a, b, c: not (a ^ b)),
    ("m0 == m1", False, lambda a, b, c: a == b),
    ("m0 != m1", False, lambda a, b, c: a != b),
    ("m0 ^ m1", True, lambda a, b, c: not (a ^ b)),
    ("m0 == m1", True, lambda a, b, c: a != b),
    ("(m0 ^ m1) and m2", False, lambda a, b, c: (a ^ b) and c),
    ("m2 or (m0 ^ m1)", False, lambda a, b, c: c or (a ^ b)),
    ("m0 == m0", False, lambda a, b, c: True),
    ("m0 ^ m0", False, lambda a, b, c: False),
]


@pytest.mark.level1
@pytest.mark.parametrize(("condition", "orelse", "expected"), _CONDITIONS)
def test_the_flag_is_driven_on_the_branches_where_python_s_condition_holds(
    condition, orelse, expected
):
    plus = np.array([1, 1]) / np.sqrt(2)
    # The flag d in |0>, and a, b and c in |+>: the last qudit is the first factor.
    state = np.kron(np.array([1, 0]), np.kron(plus, np.kron(plus, plus)))
    low = _flagged(condition, orelse=orelse)
    result = pulse.simulate(low, initial_state=state, levels=2)
    # A branch's levels are in the order the readouts are scheduled.
    readouts = [e for e in low.schedule if e.kind == "readout"]
    order = [e.qudit for _, _, e in sorted((e.start_cycles, k, e) for k, e in enumerate(readouts))]
    seen = set()
    for branch in result.branches:
        # The flag's readout lists both of its levels on every branch: the
        # one the flag is not in has probability 0.
        if branch.probability < 1e-9:
            continue
        levels = dict(zip(order, branch.levels, strict=True))
        a, b, c, flag = (levels[q] for q in range(4))
        assert flag == int(bool(expected(bool(a), bool(b), bool(c)))), (a, b, c)
        assert branch.probability == pytest.approx(1 / 8, abs=1e-6), (a, b, c)
        seen.add((a, b, c))
    assert seen == set(itertools.product((0, 1), repeat=3))


@pytest.mark.level1
@pytest.mark.parametrize(
    ("condition", "nested"),
    [
        ("m0 ^ m1", "(m1 and not m0) or (m0 and not m1)"),
        ("m0 == m1", "(m0 and m1) or (not m0 and not m1)"),
    ],
)
def test_a_parity_drives_the_flag_on_the_branches_the_same_test_of_each_result_does(
    condition, nested
):
    """The same condition written on each result alone, which compiles to
    ifs on one result at a time, gives the same branches."""
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.array([1, 0]), np.kron(plus, np.kron(plus, plus)))

    def branches(written):
        result = pulse.simulate(_flagged(written), initial_state=state, levels=2)
        return sorted(
            (b.levels, round(b.probability, 9)) for b in result.branches if b.probability > 1e-9
        )

    assert branches(condition) == branches(nested)


def _recorded(low, shots_count, seed):
    """The emulated shots of *low*, each as the (qudit, level) of its readouts
    in time order."""
    qudits: list[int] = []

    def outcome(qudit, _, rng):
        qudits.append(qudit)
        return int(rng.integers(0, 2))

    run = emulation.emulate(
        low, shots_count=shots_count, seed=seed, service_time="none", outcomes=outcome
    )
    shots, k = [], 0
    for levels in run.outcomes:
        shots.append(list(zip(qudits[k : k + len(levels)], levels, strict=True)))
        k += len(levels)
    assert k == len(qudits)
    return shots


def parity_reads_c(a, b, c):
    """Where the bits of a and b differ, c is read; where they agree, it is not."""
    ra, rb, rc = get_readout_line(a), get_readout_line(b), get_readout_line(c)
    m0 = readout(ra, square(100, 0.05))
    m1 = readout(rb, square(100, 0.05))
    sync(ra, rb, rc)
    if m0 ^ m1:
        readout(rc, square(100, 0.05))


@pytest.mark.level1
def test_emulated_shots_take_the_parity_arm_where_the_two_bits_differ():
    low = pulse.compile(pulse.kernel(parity_reads_c), quantum_system=_DEVICE).lower(
        *_DEVICE.qudits[:3]
    )
    shots = _recorded(low, 64, seed=7)
    taken = set()
    for shot in shots:
        bits = dict(shot[:2])
        assert sorted(bits) == [0, 1], shot
        assert [q for q, _ in shot[2:]] == ([2] if bits[0] != bits[1] else []), shot
        taken.add(bits[0] != bits[1])
    assert taken == {False, True}


_ROUNDS_CARRIED = 6


def parity_with_the_round_before(a, c):
    """Each round reads a, and reads c where that bit differs from the round
    before's: the parity of a result with one carried from the round before."""
    ra, rc = get_readout_line(a), get_readout_line(c)
    prev = readout(ra, square(100, 0.05))
    for _ in range(_ROUNDS_CARRIED):
        sync(ra, rc)
        m = readout(ra, square(100, 0.05))
        if m ^ prev:
            readout(rc, square(100, 0.05))
        prev = m


@pytest.mark.level1
def test_a_kept_loop_tests_each_result_against_the_one_carried_from_the_round_before():
    kept = pulse.compile(
        pulse.kernel(parity_with_the_round_before, unroll_threshold=0), quantum_system=_DEVICE
    ).lower(_DEVICE.qudits[0], _DEVICE.qudits[2])
    written_out = pulse.compile(
        pulse.kernel(parity_with_the_round_before, unroll_threshold=1000), quantum_system=_DEVICE
    ).lower(_DEVICE.qudits[0], _DEVICE.qudits[2])
    # The kept loop (unroll_threshold=0) gives the shots of the same rounds
    # written out, and each round tests its result against the one before.
    shots = _recorded(kept, 32, seed=11)
    assert shots == _recorded(written_out, 32, seed=11)
    taken = set()
    for shot in shots:
        (first, prev), rest = shot[0], shot[1:]
        assert first == 0, shot
        for _ in range(_ROUNDS_CARRIED):
            (qudit, bit), rest = rest[0], rest[1:]
            assert qudit == 0, shot
            read_c = bool(rest) and rest[0][0] == 2
            assert read_c == (bit != prev), shot
            taken.add(read_c)
            if read_c:
                rest = rest[1:]
            prev = bit
        assert rest == [], shot
    assert taken == {False, True}


@pytest.mark.level1
def test_the_parity_of_three_results_raises_naming_the_fix():
    with pytest.raises(CompilationError) as info:
        _flagged("m0 ^ m1 ^ m2")
    assert str(info.value).splitlines()[0] == (
        "cannot trace ((measurement != measurement) ^ measurement): a measurement result is "
        "known only when the program runs, so it is not compared or combined while the kernel "
        "traces; branch on it directly with `if result:` or `if not result:`"
    )
