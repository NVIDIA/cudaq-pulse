# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The statement ``expectation(qudit, operator)``: where it stands in time,
what a simulation gives for it, and what refuses it; and
``result.code_state(qudit)``.

Values are checked against closed forms (a displaced vacuum, a Rabi
oscillation, a measured qubit, two qubits turned apart, a Fock state's
loss) with the density matrix and with trajectories; placement and the
exports against the same programs without the statement, generated at
random, under each schedule policy.
"""

from __future__ import annotations

import json
import math
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Pass
from cudaq_pulse.ops import (
    drive,
    expectation,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.property_settings import examples


def _system(anharmonicity_hz, count=1):
    return pulse.quantum_system(
        name="expectation",
        qudits={
            i: PhysicalQudit(
                i,
                4.0e9 + 0.3e9 * i,
                0.0,
                0.0,
                anharmonicity_hz=anharmonicity_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(count)
        },
    )


def number(a):
    return a.conj().T @ a


def lowering(a):
    return a


def z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


OSCILLATOR = _system(0.0)
QUBIT = _system(-2.0e8)
CLOCK = OSCILLATOR.clock_ghz


def _cycles(ns):
    return int(round(ns * CLOCK))


def test_the_photon_number_of_a_displaced_vacuum_at_two_times():
    # A resonant drive of Rabi rate A for a time t on a mode with no
    # anharmonicity displaces the vacuum to beta = -i A t / 2 (Glauber 1963):
    # <n> = |beta|^2, <a> = beta.
    amplitude, half = 0.1, _cycles(20.0)

    @pulse.kernel
    def displaced(q):
        d = get_drive_line(q)
        drive(d, square(half, amplitude))
        n1 = expectation(q, number)
        a1 = expectation(q, lowering)
        drive(d, square(half, amplitude))
        n2 = expectation(q, number)
        return {"n1": n1, "a1": a1, "n2": n2}

    got = pulse.simulate(displaced, OSCILLATOR.qudits[0], levels=30).returned
    assert got["n1"] == pytest.approx(1.0, abs=2e-3)
    assert got["n2"] == pytest.approx(4.0, abs=2e-3)
    assert isinstance(got["n1"], float) and isinstance(got["n2"], float)
    # Not Hermitian: a complex number.
    assert isinstance(got["a1"], complex)
    assert (got["a1"].real, got["a1"].imag) == pytest.approx((0.0, -1.0), abs=2e-3)


@pytest.mark.parametrize("quarters", [1, 2, 3])
def test_z_follows_a_rabi_oscillation(quarters):
    # A resonant pi pulse of 40 ns turns the qubit by A t: <Z> = cos(A t).
    rate = math.pi / 40.0
    step = _cycles(10.0)

    @pulse.kernel
    def rabi(q):
        d = get_drive_line(q)
        for _ in range(quarters):
            drive(d, square(step, rate))
        taken = expectation(q, z)
        drive(d, square(step, rate))
        return taken

    got = pulse.simulate(rabi, QUBIT.qudits[0], levels=2).returned
    assert got == pytest.approx(math.cos(rate * 10.0 * quarters), abs=2e-3)


def test_an_expectation_on_qudits_that_give_no_frequency():
    # Each tone an offset from its own qudit's carrier: the compile checks
    # every drive's tone, and the statement is taken as on any system.
    system = pulse.quantum_system(
        name="carriers",
        qudits={
            i: PhysicalQudit(
                i, None, 0.0, 0.0, drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0)
            )
            for i in range(2)
        },
    )
    rate = math.pi / 40.0

    @pulse.kernel
    def driven(a, b):
        drive(get_drive_line(a), square(_cycles(20.0), rate))
        drive(get_drive_line(b), square(_cycles(40.0), rate))

    @pulse.kernel
    def taken(a, b):
        drive(get_drive_line(a), square(_cycles(20.0), rate))
        drive(get_drive_line(b), square(_cycles(40.0), rate))
        return expectation(a, z), expectation(b, z)

    a, b = system.qudits[0], system.qudits[1]
    rho = pulse.simulate(driven, a, b, levels=2).density_matrix
    z0 = (rho[0, 0] + rho[2, 2] - rho[1, 1] - rho[3, 3]).real
    z1 = (rho[0, 0] + rho[1, 1] - rho[2, 2] - rho[3, 3]).real
    got = pulse.simulate(taken, a, b, levels=2).returned
    assert got == pytest.approx((z0, z1), abs=1e-9)
    # A half and a whole pi pulse.
    assert got == pytest.approx((0.0, -1.0), abs=2e-3)


def test_an_expectation_with_idle_windows_replaced_is_refused_by_name():
    @pulse.kernel
    def echo(q, window):
        line = get_drive_line(q)
        wait(line, window)

    @pulse.kernel
    def idle_then_taken(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, 0.1))
        drive(db, square(400, 0.1))
        sync(da, db)
        return expectation(a, z)

    rule = pulse.IdleReplacement(echo, threshold=100 * pulse.ns)
    q = _system(-2.0e8, 2).qudits
    with pytest.raises(pulse.CompilationError, match=r"replace_idle"):
        pulse.compile(idle_then_taken).replace_idle(rule).lower(q[0], q[1])


def test_an_expectation_leaves_the_final_state_as_it_was():
    @pulse.kernel
    def first(q):
        drive(get_drive_line(q), square(40, 0.05))

    @pulse.kernel
    def plain(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        drive(d, square(40, 0.03))

    @pulse.kernel
    def taken(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        n = expectation(q, number)
        drive(d, square(40, 0.03))
        return n

    q, levels = OSCILLATOR.qudits[0], 12
    result = pulse.simulate(taken, q, levels=levels)
    assert np.allclose(
        result.density_matrix, pulse.simulate(plain, q, levels=levels).density_matrix, atol=1e-9
    )
    halfway = pulse.simulate(first, q, levels=levels).density_matrix
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    assert result.returned == pytest.approx(float(np.real(np.trace(number(a) @ halfway))), abs=1e-9)


@pytest.mark.level0
def test_shots_repeat_numbers_and_keep_the_value():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        return expectation(q, number), 3

    got = pulse.simulate(k, OSCILLATOR.qudits[0], levels=6, shots_count=5).returned
    value, three = got
    assert isinstance(value, float)
    assert three.tolist() == [3] * 5


@pytest.mark.level0
def test_the_statement_is_an_op_that_takes_and_gives_back_the_lines():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        get_readout_line(q)
        drive(d, square(40, 0.1))
        n = expectation(q, number)
        drive(d, square(20, 0.1))
        return n

    text = pulse.compile(k).lower(QUBIT.qudits[0]).mlir()
    line = next(x for x in text.splitlines() if "simulation.expectation" in x)
    assert "number = 0" in line
    assert 'operator_name = "number__0"' in line
    assert "duration_cycles = 0" in line
    assert "start_cycles = 40" in line


# ── Placement: no pulse moves ────────────────────────────────────────


def _events(lowered):
    return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule)


_STEP = st.tuples(
    st.sampled_from(
        ["drive0", "drive1", "wait0", "wait1", "readout0", "readout1", "sync", "phase0"]
    ),
    st.integers(min_value=1, max_value=12),
)


def _source(steps, at):
    lines = [
        "def k(q0, q1):",
        "    d0, d1 = get_drive_line(q0), get_drive_line(q1)",
        "    r0, r1 = get_readout_line(q0), get_readout_line(q1)",
        "    taken = []",
    ]
    for index, (kind, size) in enumerate(steps):
        if at is not None and index in at:
            lines.append(f"    taken.append(expectation(q{at[index]}, number))")
        lines.append(
            {
                "drive0": f"    drive(d0, square({4 * size}, 0.1))",
                "drive1": f"    drive(d1, square({4 * size}, 0.1))",
                "wait0": f"    wait(d0, {4 * size})",
                "wait1": f"    wait(d1, {4 * size})",
                "readout0": f"    readout(r0, square({8 * size}, 0.05))",
                "readout1": f"    readout(r1, square({8 * size}, 0.05))",
                "sync": "    sync(d0, d1, r0, r1)",
                "phase0": f"    shift_phase(d0.tone, {0.1 * size})",
            }[kind]
        )
    lines.append("    return taken")
    return "\n".join(lines)


def _kernel(text):
    names = {
        "drive": drive,
        "wait": wait,
        "readout": readout,
        "sync": sync,
        "square": square,
        "shift_phase": shift_phase,
        "get_drive_line": get_drive_line,
        "get_readout_line": get_readout_line,
        "expectation": expectation,
        "number": number,
    }
    exec(compile(text, "<generated>", "exec"), names)
    # Loops stay loops (a statement is never in one).
    return pulse.kernel(unroll_threshold=0)(names["k"])


_PASSES = [p for p in pulse.compiler.DEFAULT_PASSES if p is not Pass.FUSE_PULSES]


def _placed(steps, places):
    """The statements of *places* at a step of *steps*, each of a qudit the
    program uses a line or tone of (an expectation of another is refused)."""
    return {i: q for i, q in places if i < len(steps) and q in _held(k for k, _ in steps)}


def _held(kinds):
    """The qudits a program of steps of *kinds* takes a line or tone of."""
    held = set()
    for kind in kinds:
        if kind == "sync":
            held |= {0, 1}
        elif kind[-1:].isdigit() and kind[:-1] in ("drive", "readout", "wait", "phase", "loop"):
            held.add(int(kind[-1]))
    return held


@given(
    steps=st.lists(_STEP, min_size=1, max_size=10),
    places=st.lists(st.tuples(st.integers(0, 9), st.integers(0, 1)), min_size=1, max_size=3),
    policy=st.sampled_from(["asap", "alap"]),
)
@settings(max_examples=examples(40), deadline=None)
def test_a_program_schedules_as_without_its_expectations(steps, places, policy):
    # With the default passes: two drives fused across a statement are one.
    at = _placed(steps, places)
    if not at:
        return
    system = _system(-2.0e8, 2)
    options = {"schedule": policy, "quantum_system": system}
    plain = pulse.compile(_kernel(_source(steps, None)), **options).lower(*system.qudits)
    taken = pulse.compile(_kernel(_source(steps, at)), **options).lower(*system.qudits)
    assert _events(taken) == _events(plain)


# ── Refused by name, until built ─────────────────────────────────────


def _refused(kernel, *args, match, error=pulse.CompilationError):
    with pytest.raises(error, match=match):
        pulse.compile(kernel).lower(*args)


@pytest.mark.level0
def test_an_expectation_in_a_loop_or_an_if_is_refused():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def written_out(q):
        d = get_drive_line(q)
        for _ in range(2):
            drive(d, square(16, 0.1))
            n = expectation(q, z)
        return n

    _refused(written_out, q, match="expectation in a loop")

    @pulse.kernel(unroll_threshold=0)
    def kept(q):
        d = get_drive_line(q)
        for _ in range(3):
            drive(d, square(16, 0.1))
            n = expectation(q, z)
        return n

    _refused(kept, q, match="not built yet")

    @pulse.kernel
    def in_an_arm(q):
        d, r = get_drive_line(q), get_readout_line(q)
        m = readout(r, square(32, 0.05))
        sync(d, r)
        if m:
            drive(d, square(16, 0.1))
            return expectation(q, z)
        return 0.0

    _refused(in_an_arm, q, match="not built yet")


def test_other_uses_are_refused():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def twice(q0, q1):
        get_drive_line(q0)
        get_drive_line(q1)
        return expectation((q0, q1, q0), number)

    _refused(twice, *_system(-2.0e8, 2).qudits, match="names a qudit twice")

    @pulse.kernel
    def one_without_a_line(q0, q1):
        get_drive_line(q0)
        return expectation((q0, q1), number)

    _refused(
        one_without_a_line, *_system(-2.0e8, 2).qudits, match="on which the program does nothing"
    )

    @pulse.kernel
    def no_line(q):
        return expectation(q, z)

    _refused(no_line, q, match="on which the program does nothing")

    @pulse.kernel
    def matrix(q):
        get_drive_line(q)
        return expectation(q, np.eye(2))

    _refused(matrix, q, match="function of the qudit's lowering operator")

    @pulse.kernel
    def computed(q):
        get_drive_line(q)
        return expectation(q, z) + 1.0

    _refused(computed, q, match="only a simulation has")


def test_a_program_with_an_expectation_runs_only_in_a_simulation():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        return expectation(q, z)

    lowered = pulse.compile(k).lower(q)

    @pulse.kernel
    def plain(q):
        drive(get_drive_line(q), square(40, 0.1))

    # Controllers and their emulator run the pulses only: they take the
    # program as they take the program without the statement.
    assert _exported(lowered) == _exported(pulse.compile(plain).lower(q))
    with pytest.raises(pulse.CompilationError, match="only a simulation has"):
        k(q)
    # A readout model is taken; this qubit has none, so it reports as is.
    assert pulse.simulate(lowered, readout="model", levels=2).returned == pytest.approx(
        pulse.simulate(lowered, levels=2).returned
    )
    # A pickle drops what holds a lambda; one of a module-level function
    # keeps it.
    again = pickle.loads(pickle.dumps(lowered))
    assert pulse.simulate(again, levels=2).returned == pytest.approx(
        pulse.simulate(lowered, levels=2).returned
    )


def _exported(lowered):
    return [
        json.dumps(lowered.export_to_controller(version=1), sort_keys=True),
        json.dumps(lowered.export_to_controller(version=2), sort_keys=True),
        json.dumps(lowered.export_to_emulator(), sort_keys=True),
    ]


@given(
    steps=st.lists(_STEP, min_size=1, max_size=10),
    places=st.lists(st.tuples(st.integers(0, 9), st.integers(0, 1)), min_size=1, max_size=3),
)
@settings(max_examples=examples(25), deadline=None)
@example(steps=[("drive0", 1), ("drive0", 1)], places=[(0, 0), (1, 0)])
def test_a_program_exports_byte_for_byte_as_without_its_expectations(steps, places):
    # With the default passes, fusion among them, and without fusion.
    at = _placed(steps, places)
    if not at:
        return
    system = _system(-2.0e8, 2)
    for passes in (pulse.compiler.DEFAULT_PASSES, _PASSES):
        options = {"passes": passes, "quantum_system": system}
        plain = pulse.compile(_kernel(_source(steps, None)), **options).lower(*system.qudits)
        taken = pulse.compile(_kernel(_source(steps, at)), **options).lower(*system.qudits)
        assert _exported(taken) == _exported(plain)


def test_an_expectation_of_a_qudit_the_program_drives_nothing_on_is_refused():
    # Without the statement the program would hold no line of qudit 1.
    system = _system(-2.0e8, 2)

    @pulse.kernel
    def taken(a, b):
        d = get_drive_line(a)
        get_drive_line(b)
        drive(d, square(40, 0.1))
        return expectation(b, z)

    with pytest.raises(pulse.CompilationError, match="on which the program does nothing"):
        pulse.compile(taken).lower(*system.qudits)

    @pulse.kernel
    def driven(a, b):
        d, e = get_drive_line(a), get_drive_line(b)
        drive(d, square(40, 0.1))
        n = expectation(b, z)
        wait(e, 8)
        return n

    assert pulse.simulate(driven, *system.qudits, levels=2).returned == pytest.approx(1.0)


def test_fusion_joins_drives_across_a_statement_which_reads_the_drive_where_the_first_ended():
    @pulse.kernel
    def taken(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        n = expectation(q, number)
        drive(d, square(40, 0.1))
        return n

    @pulse.kernel
    def plain(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        drive(d, square(40, 0.1))

    q = OSCILLATOR.qudits[0]
    fused = pulse.compile(taken).lower(q)
    assert _events(fused) == _events(pulse.compile(plain).lower(q)) == [("drive", 0, 0, 80)]
    assert _exported(fused) == _exported(pulse.compile(plain).lower(q))
    line = next(x for x in fused.mlir().splitlines() if "simulation.expectation" in x)
    assert "start_cycles = 40" in line and "simulation.line_offsets = array<i64: 40>" in line
    # The value is the one at 40 cycles, fused or not: the displaced vacuum's
    # photon number after the first drive.
    apart = pulse.compile(taken, passes=_PASSES).lower(q)
    want = pulse.simulate(apart, levels=12).returned
    assert pulse.simulate(fused, levels=12).returned == pytest.approx(want, abs=1e-9)
    assert want == pytest.approx((0.1 * 20.0 / 2) ** 2, abs=2e-3)


def test_an_expectation_the_kernel_does_not_return_is_in_the_branches_only():
    @pulse.kernel
    def unreturned(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(_cycles(20.0), math.pi / 2 / 20.0))
        expectation(q, z)
        sync(d, r)
        m = readout(r, square(32, 0.05))
        expectation(q, z)
        return m

    @pulse.kernel
    def nothing(q):
        d = get_drive_line(q)
        drive(d, square(_cycles(20.0), math.pi / 20.0))
        expectation(q, z)

    q = QUBIT.qudits[0]
    result = pulse.simulate(unreturned, q, levels=2, shots_count=50, seed=1)
    assert result.returned.shape == (50,)
    assert result.errors is None and result.counts is None
    values = {b.levels: b.values for b in result.branches}
    assert values[(0,)] == pytest.approx((0.0, 1.0), abs=2e-3)
    assert values[(1,)] == pytest.approx((0.0, -1.0), abs=2e-3)
    result = pulse.simulate(nothing, q, levels=2)
    assert result.returned is None
    assert result.branches[0].values == pytest.approx((-1.0,), abs=2e-3)
    with pytest.raises(pulse.CompilationError, match="only a simulation has"):
        nothing(q)


# ── Measurements, several qudits ─────────────────────────────────────


def _turn_then_measure(angle):
    @pulse.kernel
    def k(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(_cycles(20.0), angle / 20.0))
        before = expectation(q, z)
        sync(d, r)
        m = readout(r, square(32, 0.05))
        after = expectation(q, z)
        return m, before, after

    return k


@pytest.mark.parametrize("angle", [math.pi / 3, math.pi / 2, 2.0])
def test_a_measurement_splits_the_values_by_branch_and_the_mean_is_their_weighted_sum(angle):
    # A turn by angle t on a qubit: <Z> = cos t; a measurement then leaves
    # +1 on the branch that read 0 (probability cos^2 t/2) and -1 on the
    # other, whose weighted mean is cos t again.
    q = QUBIT.qudits[0]
    result = pulse.simulate(_turn_then_measure(angle), q, levels=2)
    with pytest.raises(pulse.ExecutionError, match="simulate with shots_count"):
        result.returned  # noqa: B018
    p0 = math.cos(angle / 2) ** 2
    by_level = {b.levels: b for b in result.branches}
    assert by_level[(0,)].probability == pytest.approx(p0, abs=2e-3)
    assert by_level[(0,)].values == pytest.approx((math.cos(angle), 1.0), abs=2e-3)
    assert by_level[(1,)].values == pytest.approx((math.cos(angle), -1.0), abs=2e-3)
    assert result.errors == (None, 0.0, 0.0)
    assert result.counts == (None, pytest.approx(1.0), pytest.approx(1.0))

    shots = pulse.simulate(_turn_then_measure(angle), q, levels=2, shots_count=400, seed=3)
    m, before, after = shots.returned
    assert m.shape == (400,) and set(m.tolist()) <= {0, 1}
    # The means are the ensemble's, exact: the shots only count.
    assert (before, after) == pytest.approx((math.cos(angle), math.cos(angle)), abs=2e-3)
    assert shots.counts == (None, 400, 400)
    kept = shots.postselect(lambda b: b.levels[0] == 1)
    assert kept.returned[1:] == pytest.approx((math.cos(angle), -1.0), abs=2e-3)
    assert kept.counts[1:] == (kept.records.shape[0],) * 2
    assert [b.values for b in kept.branches] == [by_level[(1,)].values]


def test_a_statement_at_the_time_a_measurement_ends_is_taken_in_program_order():
    # Both read the qudit when the readout ends; the one written before the
    # readout sees the state before it projects.
    @pulse.kernel
    def k(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(_cycles(20.0), math.pi / 2 / 20.0))
        sync(d, r)
        wait(d, 32)
        first = expectation((q,), z)
        m = readout(r, square(32, 0.05))
        sync(d, r)
        second = expectation(q, z)
        return m, first, second

    q = QUBIT.qudits[0]
    text = pulse.compile(k).lower(q).mlir()
    starts = [
        x.split("start_cycles = ")[1].split(" ")[0]
        for x in text.splitlines()
        if "simulation.expectation" in x
    ]
    assert len(starts) == 2 and starts[0] == starts[1]
    result = pulse.simulate(k, q, levels=2)
    assert sorted(b.values[1] for b in result.branches) == pytest.approx([-1.0, 1.0], abs=2e-3)
    assert all(b.values[0] == pytest.approx(0.0, abs=2e-3) for b in result.branches)


def zz(a, b):
    return z(a) @ z(b)


def z_of_the_first(a, b):
    return z(a)


def test_an_operator_of_several_qudits_takes_them_in_the_order_named():
    # Turns by t0 and t1 on two qubits that do not interact: <Z0 Z1> =
    # cos t0 cos t1, and numpy's trace on the final state agrees.
    t0, t1 = 0.7, 2.1
    system = _system(-2.0e8, 2)

    @pulse.kernel
    def k(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        drive(da, square(_cycles(20.0), t0 / 20.0))
        drive(db, square(_cycles(20.0), t1 / 20.0))
        sync(da, db)
        return (
            expectation((a, b), zz),
            expectation((a, b), z_of_the_first),
            expectation((b, a), z_of_the_first),
        )

    result = pulse.simulate(k, *system.qudits, levels=2)
    got = result.returned
    zq = np.diag([1.0, -1.0])
    # Register order: qudit 0 the least significant digit.
    want = np.real(np.trace(np.kron(zq, zq) @ result.density_matrix))
    assert got[0] == pytest.approx(want, abs=1e-9)
    assert got == pytest.approx((math.cos(t0) * math.cos(t1), math.cos(t0), math.cos(t1)), abs=3e-3)


def wrong(a):
    return np.eye(len(a) + 1)


def test_an_operator_of_the_wrong_size_is_refused_naming_the_statement():
    @pulse.kernel
    def k(q):
        drive(get_drive_line(q), square(8, 0.1))
        return expectation(q, wrong)

    with pytest.raises(pulse.InvalidValueError, match=r"expectation 0: .* 3 x 3"):
        pulse.simulate(k, QUBIT.qudits[0], levels=3)


# ── The qubit a qudit encodes ────────────────────────────────────────


@pytest.mark.level0
def test_code_state_is_the_qubit_in_levels_0_and_1_with_the_leakage_above():
    system = _system(-2.0e8, 2)

    @pulse.kernel
    def idle(a, b):
        wait(get_drive_line(a), 8)
        wait(get_drive_line(b), 8)

    # Qudit 0 mixed over three levels, qudit 1 in level 1.
    rho0 = np.diag([0.5, 0.3, 0.2]).astype(complex)
    rho0[0, 1] = rho0[1, 0] = 0.1
    rho1 = np.diag([0.0, 1.0, 0.0])
    start = np.kron(rho1, rho0)
    result = pulse.simulate(idle, *system.qudits, levels=3, initial_state=start)
    first = result.code_state(system.qudits[0])
    want = np.array([[0.5, 0.1], [0.1, 0.3]]) / 0.8
    assert np.allclose(np.abs(first.density_matrix), np.abs(want), atol=1e-6)
    assert first.leakage == pytest.approx(0.2, abs=1e-6)
    second = result.code_state(system.qudits[1])
    assert np.allclose(second.density_matrix, np.diag([0.0, 1.0]), atol=1e-6)
    assert second.leakage == pytest.approx(0.0, abs=1e-9)


def test_code_state_of_a_post_selected_result_and_of_one_qudit():
    result = pulse.simulate(_turn_then_measure(math.pi / 2), QUBIT.qudits[0], levels=3)
    kept = result.postselect(lambda b: b.levels[0] == 0)
    assert np.allclose(kept.code_state().density_matrix, np.diag([1.0, 0.0]), atol=1e-6)
    with pytest.raises(pulse.InvalidValueError, match="not in the result"):
        result.code_state(5)


# ── Trajectories ─────────────────────────────────────────────────────


def _lossy(dense_up_to, levels=8):
    """A linear mode that loses photons at 1/T1 (T1 = 400 ns)."""
    from cudaq_pulse.runtime._trajectories import _TrajectoryOscillatorModel

    return pulse.quantum_system(
        name="lossy",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                0.4,
                0.5,
                anharmonicity_hz=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
        model=_TrajectoryOscillatorModel(levels={0: levels}, dense_up_to=dense_up_to),
    )


def _fock(n, levels=8):
    psi = np.zeros(levels, dtype=complex)
    psi[n] = 1.0
    return psi


@pulse.kernel
def _decaying(q):
    d = get_drive_line(q)
    wait(d, 200)
    n1 = expectation(q, number)
    wait(d, 200)
    return {"n1": n1, "n2": expectation(q, number), "a": expectation(q, lowering)}


def test_trajectories_give_each_mean_with_its_error_against_the_closed_form():
    # Fock 2 under loss alone: <n>(t) = 2 exp(-t / T1), at 100 and 200 ns;
    # <a> = 0. The density matrix gives the same, with no error.
    t1 = 400.0
    want = {"n1": 2 * math.exp(-100.0 / t1), "n2": 2 * math.exp(-200.0 / t1)}
    q = _lossy(10**6).qudits[0]
    dense = pulse.simulate(_decaying, q, initial_state=_fock(2))
    for key, value in want.items():
        assert dense.returned[key] == pytest.approx(value, abs=2e-3)
        assert dense.errors[key] == 0.0
    shots = 2000
    q = _lossy(0).qudits[0]
    result = pulse.simulate(_decaying, q, initial_state=_fock(2), shots_count=shots, seed=11)
    got, errors, counts = result.returned, result.errors, result.counts
    for key, value in want.items():
        assert 0.0 < errors[key] < 0.2
        assert abs(got[key] - value) <= errors[key], (key, got[key], value, errors[key])
        assert abs(got[key] - dense.returned[key]) <= errors[key]
        assert counts[key] == shots
    # <a> is not Hermitian: complex, with an error for each part.
    assert isinstance(got["a"], complex) and isinstance(errors["a"], complex)
    assert abs(got["a"].real) <= errors["a"].real and abs(got["a"].imag) <= errors["a"].imag
    # The one branch holds the means.
    assert result.branches[0].values == pytest.approx((got["n1"], got["n2"], got["a"]), abs=1e-12)
    # The same seed gives the same values.
    again = pulse.simulate(_decaying, q, initial_state=_fock(2), shots_count=shots, seed=11)
    assert again.returned == got


def test_trajectories_too_few_for_the_jumps_are_refused_by_name():
    q = _lossy(0).qudits[0]
    with pytest.raises(pulse.InvalidValueError, match="trajectories cannot resolve"):
        pulse.simulate(_decaying, q, initial_state=_fock(2), shots_count=3, seed=1)


# ── Fusion across statements (read of 159568f86: B1-B3) ──────────────


def _starts(lowered):
    """Each statement's start and its line offsets, in program order."""
    out = []
    for x in lowered.mlir().splitlines():
        if "simulation.expectation" not in x:
            continue
        start = x.split("start_cycles = ")[1].split(" ")[0]
        offsets = (
            x.split("line_offsets = array<i64: ")[1].split(">")[0] if "line_offsets" in x else ""
        )
        out.append((int(start), offsets))
    return out


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_statement_in_a_fused_drive_that_starts_late_reads_it_where_the_first_drive_ended(policy):
    # B1: drive(d0) waits for its tone, which another line plays first, so
    # the fused drive starts at 40, not when its line is ready (0).
    system = _system(0.0, 2)

    @pulse.kernel
    def taken(a, b):
        d0, d1 = get_drive_line(a), get_drive_line(b)
        drive(d1, square(40, 0.05), tone=d0.tone)
        drive(d0, square(40, 0.1))
        n = expectation(a, number)
        drive(d0, square(40, 0.1))
        return n

    fused = pulse.compile(taken, schedule=policy).lower(*system.qudits)
    apart = pulse.compile(taken, schedule=policy, passes=_PASSES).lower(*system.qudits)
    assert [s for s, _ in _starts(fused)] == [s for s, _ in _starts(apart)] == [80]
    want = pulse.simulate(apart, levels=8).returned
    assert want == pytest.approx(1.0, abs=2e-3)
    assert pulse.simulate(fused, levels=8).returned == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("policy", ["rcp", "alap_rcp", "asap", "alap"])
def test_a_statement_in_a_fused_drive_that_waits_for_a_lane_reads_it_where_the_first_ended(policy):
    # B1: under rcp the fifth drive waits for one of four lanes.
    system = _system(0.0, 5)

    @pulse.kernel
    def taken(a, b, c, d, e):
        lines = [get_drive_line(x) for x in (a, b, c, d, e)]
        for i in range(4):
            drive(lines[i], square(40, 0.02))
        drive(lines[4], square(40, 0.1))
        n = expectation(e, number)
        drive(lines[4], square(40, 0.1))
        return n

    fused = pulse.compile(taken, schedule=policy).lower(*system.qudits)
    apart = pulse.compile(taken, schedule=policy, passes=_PASSES).lower(*system.qudits)
    assert [s for s, _ in _starts(fused)] == [s for s, _ in _starts(apart)]
    want = pulse.simulate(apart, levels=3).returned
    assert pulse.simulate(fused, levels=3).returned == pytest.approx(want, abs=1e-9)
    if policy == "rcp":
        assert want == pytest.approx(0.9234, abs=2e-3)


def _shapes():
    @pulse.kernel
    def two(a):
        d = get_drive_line(a)
        drive(d, square(40, 0.1))
        n1 = expectation(a, number)
        n2 = expectation(a, number)
        drive(d, square(40, 0.1))
        return n1, n2

    @pulse.kernel
    def two_plain(a):
        d = get_drive_line(a)
        drive(d, square(40, 0.1))
        drive(d, square(40, 0.1))

    @pulse.kernel
    def three(a):
        d = get_drive_line(a)
        drive(d, square(40, 0.1))
        n1 = expectation(a, number)
        drive(d, square(24, 0.1))
        n2 = expectation(a, number)
        drive(d, square(16, 0.1))
        return n1, n2

    @pulse.kernel
    def three_plain(a):
        d = get_drive_line(a)
        drive(d, square(40, 0.1))
        drive(d, square(24, 0.1))
        drive(d, square(16, 0.1))

    @pulse.kernel
    def between(a):
        d, r = get_drive_line(a), get_readout_line(a)
        drive(d, square(40, 0.1))
        n = expectation(a, number)
        readout(r, square(32, 0.05))
        drive(d, square(40, 0.1))
        return n

    @pulse.kernel
    def between_plain(a):
        d, r = get_drive_line(a), get_readout_line(a)
        drive(d, square(40, 0.1))
        readout(r, square(32, 0.05))
        drive(d, square(40, 0.1))

    return {
        "two statements": (two, two_plain, [40, 40]),
        "drive, statement, drive, statement, drive": (three, three_plain, [40, 64]),
        "a readout between": (between, between_plain, None),
    }


@pytest.mark.parametrize("policy", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("shape", list(_shapes()))
def test_drives_fuse_across_runs_of_statements_and_keep_their_place(shape, policy):
    # B2 (two statements between the drives; d E d E d) and B3 (an op
    # between the statement and the second drive keeps its place in the
    # exports' order).
    taken, plain, starts = _shapes()[shape]
    q = OSCILLATOR.qudits[0]
    fused = pulse.compile(taken, schedule=policy).lower(q)
    without = pulse.compile(plain, schedule=policy).lower(q)
    apart = pulse.compile(taken, schedule=policy, passes=_PASSES).lower(q)
    assert _events(fused) == _events(without)
    assert _exported(fused) == _exported(without)
    assert [s for s, _ in _starts(fused)] == [s for s, _ in _starts(apart)]
    if starts is not None:
        assert [s for s, _ in _starts(fused)] == starts
    got = pulse.simulate(fused, levels=10).returned
    assert got == pytest.approx(pulse.simulate(apart, levels=10).returned, abs=1e-9)


_SWEEP_STEP = st.one_of(
    st.tuples(st.just("E"), st.sampled_from([0, 0, 1])),
    st.tuples(
        st.sampled_from(
            [
                "drive0",
                "drive0",
                "drive1",
                "readout0",
                "readout1",
                "wait0",
                "sync",
                "phase0",
                "loop0",
                "loop1",
            ]
        ),
        st.integers(1, 6),
        st.sampled_from([0.1, 0.1, 0.05]),
    ),
)


def _sweep_source(steps, with_statements):
    # ("late",) fetches q1's drive line there rather than first: a qudit whose
    # only line fetched before a statement is its readout line.
    # ("late2",): q1's drive and readout lines both fetched there.
    late = ("late",) in steps or ("late2",) in steps
    late2 = ("late2",) in steps
    lines = [
        "def k(q0, q1):",
        "    d0 = get_drive_line(q0)"
        if late
        else "    d0, d1 = get_drive_line(q0), get_drive_line(q1)",
        "    r0 = get_readout_line(q0)"
        if late2
        else "    r0, r1 = get_readout_line(q0), get_readout_line(q1)",
        "    taken = []",
    ]
    for step in steps:
        if step[0] == "late":
            lines.append("    d1 = get_drive_line(q1)")
            continue
        if step[0] == "late2":
            lines.append("    d1, r1 = get_drive_line(q1), get_readout_line(q1)")
            continue
        if step[0] == "E":
            if with_statements:
                lines.append(f"    taken.append(expectation(q{step[1]}, number))")
            continue
        kind, size, amp = step
        lines.append(
            {
                "drive0": f"    drive(d0, square({4 * size}, {amp}))",
                "drive1": f"    drive(d1, square({4 * size}, {amp}))",
                "readout0": f"    readout(r0, square({8 * size}, 0.05))",
                "readout1": f"    readout(r1, square({8 * size}, 0.05))",
                "wait0": f"    wait(d0, {4 * size})",
                "sync": "    sync(d0, d1, r0, r1)",
                "phase0": f"    shift_phase(d0.tone, {0.1 * size})",
                "loop0": f"    for _ in range(3):\n        drive(d0, square({4 * size}, {amp}))",
                "loop1": f"    for _ in range(3):\n        wait(d1, {4 * size})",
            }[kind]
        )
    lines.append("    return taken")
    return "\n".join(lines)


@given(
    steps=st.lists(_SWEEP_STEP, min_size=2, max_size=8),
    policy=st.sampled_from(["asap", "alap", "rcp", "alap_rcp"]),
)
@settings(max_examples=examples(60), deadline=None)
@example(
    steps=[
        ("E", 0),
        ("drive0", 4, 0.1),
        ("drive0", 1, 0.1),
        ("readout0", 3, 0.1),
        ("E", 0),
        ("drive0", 3, 0.1),
    ],
    policy="asap",
)
@example(
    steps=[("drive0", 2, 0.1), ("E", 1), ("late",), ("drive1", 3, 0.1)],
    policy="asap",
)
@example(steps=[("drive0", 6, 0.1), ("wait0", 2, 0.1), ("E", 0), ("phase0", 3, 0.1)], policy="asap")
@example(steps=[("drive0", 6, 0.1), ("wait0", 2, 0.1), ("E", 0), ("phase0", 3, 0.1)], policy="alap")
@example(
    steps=[
        ("drive0", 6, 0.1),
        ("readout0", 6, 0.1),
        ("E", 0),
        ("readout1", 3, 0.1),
        ("E", 0),
        ("sync", 1, 0.1),
        ("phase0", 2, 0.1),
    ],
    policy="rcp",
)
@example(
    steps=[("drive1", 6, 0.1), ("E", 0), ("sync", 1, 0.1), ("phase0", 2, 0.1)], policy="alap_rcp"
)
@example(
    steps=[("drive0", 2, 0.1), ("E", 1), ("E", 0), ("late",), ("drive1", 3, 0.1)],
    policy="alap_rcp",
)
@example(
    steps=[("drive0", 2, 0.1), ("E", 1), ("E", 0), ("late",), ("drive1", 3, 0.1)],
    policy="alap",
)
@example(
    steps=[("drive0", 2, 0.1), ("E", 1), ("late",), ("sync", 1, 0.1), ("loop0", 3, 0.1)],
    policy="alap",
)
@example(steps=[("E", 1), ("drive0", 4, 0.1), ("late",), ("loop1", 2, 0.1)], policy="alap_rcp")
@example(steps=[("E", 1), ("drive0", 2, 0.1), ("late2",), ("sync", 1, 0.1)], policy="alap")
@example(steps=[("E", 1), ("drive0", 2, 0.1), ("late2",), ("sync", 1, 0.1)], policy="alap_rcp")
def test_mixed_programs_fuse_schedule_and_export_as_without_their_statements(steps, policy):
    # Statements anywhere (several in a row too), drives of mixed amplitudes,
    # readouts and other lines' ops between a statement and the next drive.
    held = _held(s[0] for s in steps if s[0] not in ("E", "late", "late2"))
    steps = [s for s in steps if s[0] != "E" or s[1] in held]
    if not any(s[0] == "E" for s in steps):
        return
    system = _system(-2.0e8, 2)
    options = {"schedule": policy, "quantum_system": system}
    taken = pulse.compile(_kernel(_sweep_source(steps, True)), **options).lower(*system.qudits)
    plain = pulse.compile(_kernel(_sweep_source(steps, False)), **options).lower(*system.qudits)
    apart = pulse.compile(_kernel(_sweep_source(steps, True)), passes=_PASSES, **options).lower(
        *system.qudits
    )
    assert _events(taken) == _events(plain)
    assert _exported(taken) == _exported(plain)
    assert [s for s, _ in _starts(taken)] == [s for s, _ in _starts(apart)]


# ── Unreturned statements and the window (read of 159568f86: B4, N1-N3) ──


def test_an_unreturned_statement_leaves_returned_errors_and_counts_as_without_it():
    @pulse.kernel
    def taken(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.05))
        expectation(q, z)
        sync(d, r)
        return readout(r, square(32, 0.05))

    @pulse.kernel
    def plain(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.05))
        sync(d, r)
        return readout(r, square(32, 0.05))

    @pulse.kernel
    def pair(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.05))
        expectation(q, z)
        sync(d, r)
        m = readout(r, square(32, 0.05))
        return m, 3

    q = QUBIT.qudits[0]
    result = pulse.simulate(taken, q, levels=2)
    assert result.returned is None
    assert result.returned is pulse.simulate(plain, q, levels=2).returned
    assert len(result.branches[0].values) == 1
    for shots in (None, 20):
        result = pulse.simulate(pair, q, levels=2, shots_count=shots, seed=4)
        assert result.errors is None and result.counts is None


def test_an_expectation_after_the_window_is_refused_when_read():
    @pulse.kernel
    def late(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        drive(d, square(40, 0.2))
        return expectation(q, z)

    result = pulse.simulate(late, QUBIT.qudits[0], levels=2, t_end=10.0)
    with pytest.raises(pulse.ExecutionError, match="lengthen t_end"):
        result.returned  # noqa: B018
    assert result.errors is None and result.counts is None


def test_a_qudit_driven_through_a_line_fetched_after_the_statement_is_not_refused():
    # N1: its readout line is fetched before the statement, its drive line
    # after it, and driven.
    system = _system(-2.0e8, 2)

    @pulse.kernel
    def lazy(a, b):
        d = get_drive_line(a)
        get_readout_line(b)
        drive(d, square(40, 0.1))
        n = expectation(b, z)
        drive(get_drive_line(b), square(40, 0.1))
        return n

    lowered = pulse.compile(lazy, schedule="asap").lower(*system.qudits)
    # Under asap the statement stands at 0, b undriven; it takes no line of b
    # (the program without it drops b's readout line), and names b.
    assert pulse.simulate(lowered, levels=2).returned == pytest.approx(1.0, abs=1e-6)
    assert "simulation.qudits = array<i64: 1>" in lowered.mlir()

    @pulse.kernel
    def plain(a, b):
        d = get_drive_line(a)
        get_readout_line(b)
        drive(d, square(40, 0.1))
        drive(get_drive_line(b), square(40, 0.1))

    without = pulse.compile(plain, schedule="asap").lower(*system.qudits)
    assert _exported(lowered) == _exported(without)


# ── A dialect of its own, loaded where a program holds one ───────────


def _photons():
    @pulse.kernel
    def photons(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        return expectation(q, number)

    return photons


def _plain():
    @pulse.kernel
    def plain(q):
        drive(get_drive_line(q), square(40, 0.05))

    return plain


_TAKEN = """
module {
  func.func @taken(%q: !pulse.qudit) attributes {
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2 = simulation.expectation %d1 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 0 : i64, operator_name = "number__0"} : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
"""


@pytest.mark.level0
def test_a_program_that_takes_an_expectation_is_read_back_on_every_path():
    from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

    q = OSCILLATOR.qudits[0]
    lowered = pulse.compile(_photons()).lower(q)
    want = pulse.simulate(lowered, levels=6).returned
    # Bytecode: a pickle holds the module so.
    again = pickle.loads(pickle.dumps(lowered))
    assert pulse.simulate(again, levels=6).returned == pytest.approx(want)
    # Text, parsed on its own.
    text = lowered.mlir()
    assert "simulation.expectation" in MLIRPipeline().parse_to_module(text).print()
    # Text loaded as another compiler's module (a function of its qudits):
    # the program holds the op, but not the operator, which only a kernel
    # gives.
    loaded = pulse.load(_TAKEN, entry="taken", qudits=[q])
    assert "simulation.expectation" in loaded.mlir()
    with pytest.raises(pulse.UnsupportedError, match="does not hold its operator"):
        pulse.simulate(loaded, levels=6)


def test_the_lowerings_to_the_simulators_dialects_refuse_it_by_name():
    lowered = pulse.compile(_photons()).lower(OSCILLATOR.qudits[0])
    for level in ("qop", "cudm", "llvm"):
        with pytest.raises(RuntimeError, match="takes an expectation .*not built yet"):
            lowered.mlir(level)


def test_programs_with_and_without_one_compile_side_by_side_in_threads():
    import concurrent.futures

    q = OSCILLATOR.qudits[0]

    def one(i):
        lowered = pulse.compile(_photons() if i % 2 else _plain()).lower(q)
        return lowered.mlir(), [(e.kind, e.start_cycles) for e in lowered.schedule]

    serial = [one(i) for i in range(16)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert list(pool.map(one, range(16))) == serial
    assert all("simulation." in text for text, _ in serial[1::2])
    assert not any("simulation." in text for text, _ in serial[0::2])


def test_the_statement_stands_at_the_latest_of_its_lines():
    @pulse.kernel
    def k(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.1))
        readout(r, square(64, 0.05))
        n = expectation(q, number)
        drive(d, square(20, 0.1))
        return n

    text = pulse.compile(k, schedule="asap").lower(QUBIT.qudits[0]).mlir()
    line = next(x for x in text.splitlines() if "simulation.expectation" in x)
    # The drive line comes free at 40, the readout line at 64.
    assert "start_cycles = 64" in line


def test_what_a_kernel_with_a_statement_returns_is_described_under_its_own_name():
    @pulse.kernel
    def gives_a_line(q):
        d = get_drive_line(q)
        drive(d, square(8, 0.1))
        expectation(q, z)
        return d

    with pytest.raises(pulse.CompilationError, match=r"gives_a_line\(\) returns a pulse"):
        pulse.compile(gives_a_line).lower(QUBIT.qudits[0])


# ── Where lines are fetched ───────────────────────────────────────────


_POLICIES = ["asap", "alap", "rcp", "alap_rcp"]


def _lossy_pair():
    """Two qubits, qudit 1 with T1 = 200 ns, so that a statement's time
    shows in its value."""
    return pulse.quantum_system(
        name="lossy_pair",
        qudits={
            i: PhysicalQudit(
                i,
                4.0e9 + 0.3e9 * i,
                0.0 if i == 0 else 0.2,
                0.0,
                anharmonicity_hz=-2.0e8,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(2)
        },
    )


def _fetched(early, statements):
    """b's drive line fetched before the statements (*early*) or after them,
    the program otherwise the same."""

    def k(a, b):
        d = get_drive_line(a)
        get_readout_line(b)
        if early:
            e = get_drive_line(b)
        drive(d, square(200, 0.01))
        taken = statements(a, b)
        if not early:
            e = get_drive_line(b)
        drive(e, square(40, 0.0785))
        return taken

    return pulse.kernel(k)


def _of_b(a, b):
    return expectation(b, number)


def _of_b_then_a(a, b):
    return expectation(b, number), expectation(a, number)


def _of_both(a, b):
    return expectation((a, b), number_of_the_second)


def number_of_the_second(x, y):
    return y.conj().T @ y


@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("statements", [_of_b, _of_b_then_a, _of_both])
def test_where_a_line_is_fetched_changes_neither_time_nor_value(statements, policy):
    # b starts in level 1 and decays (T1 = 200 ns); a drive on b follows the
    # statements in program order, so they read b before it, wherever b's
    # drive line is fetched.
    system = _lossy_pair()
    start = np.zeros(4)
    start[2] = 1.0  # a in 0, b in 1 (qudit 0 the least significant digit)
    got = {}
    for early in (True, False):
        lowered = pulse.compile(_fetched(early, statements), schedule=policy).lower(*system.qudits)
        got[early] = (
            [s for s, _ in _starts(lowered)],
            pulse.simulate(lowered, levels=2, initial_state=start).returned,
        )
    assert got[True][0] == got[False][0]
    assert got[True][1] == pytest.approx(got[False][1], abs=1e-9)
    if statements is _of_both:
        return
    # Against numpy: b's population decayed to the first statement's time,
    # untouched by its own drive, which starts at or after it.
    first = got[True][0][0] / system.clock_ghz
    value = got[True][1]
    n_b = value[0] if isinstance(value, tuple) else value
    assert n_b == pytest.approx(math.exp(-first / 200.0), abs=2e-3)


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_qudit_left_to_decay_reads_its_loss(policy):
    # Ruling 1808: a wait holds the qudit. b starts in level 1 and waits;
    # <n> = exp(-t / T1) with T1 = 200 ns.
    system = _lossy_pair()
    start = np.array([0.0, 1.0])  # the program uses b alone

    @pulse.kernel
    def decay(a, b):
        e = get_drive_line(b)
        wait(e, 200)
        return expectation(b, number)

    lowered = pulse.compile(decay, schedule=policy).lower(*system.qudits)
    (time,) = [s for s, _ in _starts(lowered)]
    got = pulse.simulate(lowered, levels=2, initial_state=start).returned
    assert time == 200
    assert got == pytest.approx(math.exp(-100.0 / 200.0), abs=2e-3)


def test_an_expectation_of_a_qudit_only_statements_use_is_refused():
    @pulse.kernel
    def only_statements(a, b):
        drive(get_drive_line(a), square(16, 0.1))
        get_drive_line(b)
        return expectation(b, number)

    with pytest.raises(pulse.CompilationError, match="on which the program does nothing"):
        pulse.compile(only_statements).lower(*_system(-2.0e8, 2).qudits)


def _synced(early):
    """Read 3, D1: b's drive line fetched before the statement (*early*) or
    after it, its first use a sync."""

    def k(a, b):
        d0 = get_drive_line(a)
        r0, r1 = get_readout_line(a), get_readout_line(b)
        if early:
            d1 = get_drive_line(b)
        n = expectation(b, number)
        readout(r1, square(24, 0.05))
        drive(d0, square(80, 0.0))
        if not early:
            d1 = get_drive_line(b)
        sync(d0, d1, r0, r1)
        drive(d1, square(8, 0.0))
        return n

    return pulse.kernel(k)


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_line_fetched_late_whose_first_use_is_a_sync_places_the_statement_as_early(policy):
    system = _lossy_pair()
    start = np.zeros(4)
    start[2] = 1.0
    got = {}
    for early in (True, False):
        lowered = pulse.compile(_synced(early), schedule=policy).lower(*system.qudits)
        got[early] = (
            [s for s, _ in _starts(lowered)],
            pulse.simulate(lowered, levels=2, initial_state=start).returned,
        )
    assert got[True][0] == got[False][0]
    assert got[True][1] == pytest.approx(got[False][1], abs=1e-9)
    first = got[True][0][0] / system.clock_ghz
    assert got[True][1] == pytest.approx(math.exp(-first / 200.0), abs=2e-3)
    if policy.startswith("alap"):
        assert got[True][0] == [80]


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_qudit_driven_only_in_a_measured_if_is_taken(policy):
    # Read 3, D2: an if without else drives b on a's outcome.
    system = _system(-2.0e8, 2)

    @pulse.kernel
    def fed_back(a, b):
        d1 = get_drive_line(b)
        r0 = get_readout_line(a)
        m = readout(r0, square(16, 0.05))
        sync(d1, r0)
        if m:
            drive(d1, square(_cycles(20.0), math.pi / 20.0))
        return expectation(b, z)

    @pulse.kernel
    def plain(a, b):
        d1 = get_drive_line(b)
        r0 = get_readout_line(a)
        m = readout(r0, square(16, 0.05))
        sync(d1, r0)
        if m:
            drive(d1, square(_cycles(20.0), math.pi / 20.0))

    a_in_one = np.zeros(4)
    a_in_one[1] = 1.0  # a reads 1: b is turned to level 1
    taken = pulse.compile(fed_back, schedule=policy).lower(*system.qudits)
    without = pulse.compile(plain, schedule=policy).lower(*system.qudits)
    assert _events(taken) == _events(without)
    assert _exported(taken) == _exported(without)
    got = pulse.simulate(taken, levels=2, initial_state=a_in_one).returned
    assert got == pytest.approx(-1.0, abs=2e-3)


def _looped(shape, early):
    """Read 4, L1: b's lines fetched before the statement (*early*) or after
    it, their first use in a loop kept as a loop."""

    def k(a, b):
        d0 = get_drive_line(a)
        r0 = get_readout_line(a)
        if shape != "readouts":
            r1 = get_readout_line(b)
        if early:
            d1 = get_drive_line(b)
            if shape == "readouts":
                r1 = get_readout_line(b)
        n = expectation(b, number)
        if shape == "later":
            if not early:
                d1 = get_drive_line(b)
            sync(d0, d1, r0, r1)
            wait(d1, 16)
            for _ in range(4):
                wait(d0, 12)
            return n
        drive(d0, square(80, 0.0))
        if not early:
            d1 = get_drive_line(b)
            if shape == "readouts":
                r1 = get_readout_line(b)
        if shape == "phase":
            shift_phase(d1.tone, 0.3)
        if shape == "sync":
            sync(d0, d1)
        for _ in range(3):
            if shape == "waits":
                wait(d1, 8)
            elif shape == "readouts":
                readout(r1, square(8, 0.0))
            else:
                drive(d1, square(8, 0.0))
        drive(d0, square(8, 0.0))
        return n

    return pulse.kernel(unroll_threshold=0)(k)


@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("shape", ["drives", "waits", "readouts", "phase", "sync", "later"])
def test_a_line_fetched_late_whose_first_use_is_a_loop_places_the_statement_as_early(shape, policy):
    system = _lossy_pair()
    start = np.zeros(4)
    start[2] = 1.0
    got = {}
    for early in (True, False):
        lowered = pulse.compile(_looped(shape, early), schedule=policy).lower(*system.qudits)
        got[early] = (
            [s for s, _ in _starts(lowered)],
            pulse.simulate(lowered, levels=2, initial_state=start).returned,
        )
    assert got[True][0] == got[False][0], (shape, policy)
    assert got[True][1] == pytest.approx(got[False][1], abs=1e-9)
    first = got[True][0][0] / system.clock_ghz
    assert got[True][1] == pytest.approx(math.exp(-first / 200.0), abs=2e-3)
    if policy.startswith("alap") and shape in ("drives", "waits", "readouts", "phase"):
        assert got[True][0] == [64]


def _fetched_at(early):
    """Ruling 1811: b has no line before the statement (*early*: one is
    fetched there)."""

    def k(a, b):
        d0 = get_drive_line(a)
        if early:
            d1 = get_drive_line(b)
        n = expectation(b, number)
        drive(d0, square(80, 0.0))
        if not early:
            d1 = get_drive_line(b)
        drive(d1, square(8, 0.0))
        return n

    return pulse.kernel(k)


@pytest.mark.parametrize("policy", _POLICIES)
def test_a_statement_before_any_line_of_its_qudit_is_placed_as_with_one(policy):
    system = _lossy_pair()
    start = np.zeros(4)
    start[2] = 1.0
    got = {}
    for early in (True, False):
        lowered = pulse.compile(_fetched_at(early), schedule=policy).lower(*system.qudits)
        got[early] = (
            [s for s, _ in _starts(lowered)],
            pulse.simulate(lowered, levels=2, initial_state=start).returned,
            _exported(lowered),
        )
    assert got[True][0] == got[False][0]
    assert got[True][1] == pytest.approx(got[False][1], abs=1e-9)
    assert got[True][2] == got[False][2]
    first = got[True][0][0] / system.clock_ghz
    assert got[True][1] == pytest.approx(math.exp(-first / 200.0), abs=2e-3)


def _sync_last(shape, fetch):
    """Read 5, L2: b's lines first used by a sync with nothing after it.
    *fetch*: "early" (b's lines fetched first), "late" (b's drive line after
    the statement) or "none" (b has no line before the statement)."""

    def k(a, b):
        d0 = get_drive_line(a)
        r0 = get_readout_line(a)
        if fetch != "none":
            r1 = get_readout_line(b)
        if fetch == "early":
            d1 = get_drive_line(b)
        if shape == "joint, loop of syncs":
            n = expectation((a, b), number_of_the_second)
            wait(d0, 4)
            wait(d0, 4)
        else:
            n = expectation(b, number)
            drive(d0, square(8, 0.0))
        if fetch != "early":
            d1 = get_drive_line(b)
        if fetch == "none":
            r1 = get_readout_line(b)
        if shape == "sync(d0, d1)":
            sync(d0, d1)
        elif shape == "sync(d0, d1, r0, r1)":
            sync(d0, d1, r0, r1)
        else:
            for _ in range(4):
                sync(d0, d1)
            readout(r0, square(8, 0.05))
        return n

    return pulse.kernel(unroll_threshold=0)(k)


@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("shape", ["sync(d0, d1)", "sync(d0, d1, r0, r1)", "joint, loop of syncs"])
def test_a_late_line_whose_first_use_is_a_last_sync_places_the_statement_as_early(shape, policy):
    system = _lossy_pair()
    start = np.zeros(4)
    start[2] = 1.0
    got = {}
    for fetch in ("early", "late", "none"):
        lowered = pulse.compile(_sync_last(shape, fetch), schedule=policy).lower(*system.qudits)
        got[fetch] = (
            [s for s, _ in _starts(lowered)],
            pulse.simulate(lowered, levels=2, initial_state=start).returned,
        )
    for fetch in ("late", "none"):
        assert got[fetch][0] == got["early"][0], (shape, policy, fetch, got)
        assert got[fetch][1] == pytest.approx(got["early"][1], abs=1e-9)
    first = got["early"][0][0] / system.clock_ghz
    assert got["early"][1] == pytest.approx(math.exp(-first / 200.0), abs=2e-3)
    if policy.startswith("alap"):
        assert got["early"][0] == [8]


def test_a_statement_that_names_its_qudits_loads_back():
    # F1: load keeps simulation.qudits (and the statement's other own
    # attributes), so a printed statement that names its qudits reads back.
    text = _TAKEN.replace(
        'operator_name = "number__0"}',
        'operator_name = "number__0", simulation.qudits = array<i64: 0>}',
    )
    assert "simulation.qudits" in text
    loaded = pulse.load(text, entry="taken", qudits=[OSCILLATOR.qudits[0]])
    line = next(x for x in loaded.mlir().splitlines() if "simulation.expectation" in x)
    assert "simulation.qudits = array<i64: 0>" in line


def test_a_frame_change_after_a_statement_after_a_wait_stays_where_it_is():
    # Read 2, B1: without the statement the phase change is at 32.
    @pulse.kernel
    def taken(a):
        d = get_drive_line(a)
        drive(d, square(24, 0.1))
        wait(d, 8)
        n = expectation(a, number)
        shift_phase(d.tone, 0.7)
        return n

    @pulse.kernel
    def plain(a):
        d = get_drive_line(a)
        drive(d, square(24, 0.1))
        wait(d, 8)
        shift_phase(d.tone, 0.7)

    q = QUBIT.qudits[0]
    for policy in _POLICIES:
        with_it = pulse.compile(taken, schedule=policy).lower(q)
        without = pulse.compile(plain, schedule=policy).lower(q)
        assert _exported(with_it) == _exported(without), policy


def _coupled_system():
    """Two tuned transmons whose coupling is through charge: each has a
    coupling line of its own (its flux)."""
    from cudaq_pulse.quantum_systems import Coupling
    from cudaq_pulse.quantum_systems.tuning import FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    return pulse.quantum_system(
        name="coupled",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning
            )
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 4.0e6, charge_coupling_hz=3e6)],
    )


_REFUSED_BY_NAME = "holds a coupling line is not simulated yet"


def test_a_program_with_a_coupling_line_compiles_and_its_simulation_is_refused_by_name():
    from cudaq_pulse.ops import get_coupling_line

    @pulse.kernel
    def coupled(q):
        drive(get_coupling_line(q), square(_cycles(20.0), 0.01))
        drive(get_drive_line(q), square(_cycles(20.0), 0.05))
        return expectation(q, z)

    system = _coupled_system()
    q = system.qudits[0]
    # It compiles without a control system, statement and coupling line both.
    text = pulse.compile(coupled, quantum_system=system).lower(q).mlir()
    assert "simulation.expectation" in text and "pulse.get_coupling_line" in text
    with pytest.raises(pulse.UnsupportedError, match=_REFUSED_BY_NAME):
        pulse.simulate(coupled, q, levels=2)


def test_a_qudit_driven_only_on_its_coupling_line_is_one_the_program_uses():
    from cudaq_pulse.ops import get_coupling_line

    @pulse.kernel
    def flux_only(q):
        drive(get_coupling_line(q), square(_cycles(20.0), 0.01))
        return expectation(q, z)

    system = _coupled_system()
    q = system.qudits[0]
    text = pulse.compile(flux_only, quantum_system=system).lower(q).mlir()
    assert "simulation.expectation" in text and "pulse.get_coupling_line" in text
    with pytest.raises(pulse.UnsupportedError, match=_REFUSED_BY_NAME):
        pulse.simulate(flux_only, q, levels=2)


def test_a_refusal_in_a_program_with_a_coupling_line_is_a_compilation_error():
    from cudaq_pulse.ops import get_coupling_line

    @pulse.kernel
    def unused(q, r):
        drive(get_coupling_line(q), square(_cycles(20.0), 0.01))
        drive(get_drive_line(q), square(_cycles(20.0), 0.05))
        get_drive_line(r)
        return expectation(r, z)

    system = _coupled_system()
    with pytest.raises(pulse.CompilationError, match="expectation of qudit 1, on which"):
        pulse.compile(unused, quantum_system=system).lower(system.qudits[0], system.qudits[1])


def test_the_map_of_a_kernel_with_an_expectation_is_the_map_without_it():
    # The statement leaves the state as it was, and the tone it passes over
    # is the tone the map sees from: the map of the kernel is as without it.
    @pulse.kernel
    def plain(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        shift_phase(d.tone, 0.3)
        drive(d, square(40, 0.03))

    @pulse.kernel
    def taken(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        n = expectation(q, z)
        shift_phase(d.tone, 0.3)
        drive(d, square(40, 0.03))
        return n

    q = QUBIT.qudits[0]
    with_it = pulse.simulate_map(taken, q, levels=2)
    without = pulse.simulate_map(plain, q, levels=2)
    assert np.allclose(with_it.superoperator, without.superoperator, atol=1e-9)
