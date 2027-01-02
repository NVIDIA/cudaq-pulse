# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A frequency change on the tone of a line that enters a kept loop only
through a ``sync`` is made where that line is, as with the loop written out:
after the loop at its end, in the loop at the end of each round's sync. The
loop does nothing else to the line, its tone or its pulses, so before #1254
the change was made at cycle 0, where the tone was last free, and the drive
after it ran at the new frequency for longer than written (#995).
"""

from __future__ import annotations

import itertools

import cudaq_pulse as pulse
import numpy as np
import pytest

QS = pulse.quantum_system("transmon_surface17")
A, B = QS.qudit("D1"), QS.qudit("X1")
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Past any loop here, so that every loop is written out.
UNROLL_ALL = 10**6
# A kept loop and its rounds written out split the integration into different
# steps; the issue's bound, far below what a change of 40 cycles moves.
ATOL = 1e-9
_CHANGES = ("shift_frequency", "set_frequency")


def _change(name: str, tone) -> None:
    if name == "shift_frequency":
        shift_frequency(tone, -1e6)  # noqa: F821 (a builtin of kernels)
    else:
        set_frequency(tone, 6.0e9)  # noqa: F821


def _kernels(change: str):
    """The issue's two kernels, with `change` made after the loop or in it."""

    @pulse.kernel
    def after_loop(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(3):
            drive(da, square(40, 0.05))
            sync(da, db)
        _change(change, db.tone)
        drive(db, square(40, 0.02))

    @pulse.kernel
    def in_loop(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(3):
            drive(da, square(40, 0.05))
            sync(da, db)
            _change(change, db.tone)
        drive(db, square(40, 0.02))

    return {"after_loop": after_loop, "in_loop": in_loop}


def _said(lowered) -> list[tuple]:
    """What the controller export says of each drive, readout and tone
    update, in its order: kind, cycle, line, frequency, and phase to nine
    places. A change in effect at a drive is in that drive's frequency and
    phase, so a change made at another cycle shows in the phase."""
    return [
        (
            event["kind"],
            event["start_cycles"],
            event.get("line"),
            event.get("frequency_hz"),
            round(event.get("phase_rad") or 0.0, 9),
        )
        for event in lowered.export_to_controller(version=1)["events"]
        if event["kind"] in ("drive", "readout", "frame_update")
    ]


def _kept_loops(lowered) -> int:
    return len(lowered.timing.loops)


def _state(lowered) -> np.ndarray:
    return pulse.simulate(lowered).density_matrix


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("change", _CHANGES)
@pytest.mark.parametrize("where", ("after_loop", "in_loop"))
def test_a_change_on_a_line_synced_into_a_kept_loop_is_made_where_the_line_is(
    where, change, policy
):
    kernel = _kernels(change)[where]
    kept = pulse.compile(kernel, schedule=policy, unroll_threshold=0).lower(A, B)
    written = pulse.compile(kernel, schedule=policy, unroll_threshold=UNROLL_ALL).lower(A, B)
    assert (_kept_loops(kept), _kept_loops(written)) == (1, 0)
    assert _said(kept) == _said(written)
    # The drive after the loop starts at 120 in both; with the change made
    # at 120 (40, 80 and 120 in the loop) its phase is the one written out.
    [*_, last] = _said(written)
    assert last[:3] == ("drive", 120, 1)
    np.testing.assert_allclose(_state(kept), _state(written), rtol=0, atol=ATOL)


def _swept(rounds: int, where: str, change: str, nested: bool):
    """A loop of `rounds` rounds that only syncs `db` (nested: twice, inside
    a loop of two rounds with a drive of its own on `da` after it), with the
    change before, inside or after it."""

    @pulse.kernel
    def flat(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        if where == "before":
            _change(change, db.tone)
        for _ in range(rounds):
            drive(da, square(40, 0.05))
            sync(da, db)
            if where == "inside":
                _change(change, db.tone)
        if where == "after":
            _change(change, db.tone)
        drive(db, square(40, 0.02))

    @pulse.kernel
    def deep(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        if where == "before":
            _change(change, db.tone)
        for _ in range(2):
            for _ in range(rounds):
                drive(da, square(40, 0.05))
                sync(da, db)
                if where == "inside":
                    _change(change, db.tone)
            drive(da, square(16, 0.03))
        if where == "after":
            _change(change, db.tone)
        drive(db, square(40, 0.02))

    return deep if nested else flat


@pytest.mark.parametrize("policy", ("asap", "alap"))
@pytest.mark.parametrize(
    ("rounds", "where", "change", "nested"),
    list(itertools.product((2, 3, 10), ("before", "inside", "after"), _CHANGES, (False, True))),
    ids=lambda v: str(v),
)
def test_kept_and_written_out_simulate_alike_for_any_rounds_and_nesting(
    rounds, where, change, nested, policy
):
    kernel = _swept(rounds, where, change, nested)
    kept = pulse.compile(kernel, schedule=policy, unroll_threshold=0).lower(A, B)
    written = pulse.compile(kernel, schedule=policy, unroll_threshold=UNROLL_ALL).lower(A, B)
    assert _kept_loops(kept) >= 1
    assert _kept_loops(written) == 0
    assert _said(kept) == _said(written)
    np.testing.assert_allclose(_state(kept), _state(written), rtol=0, atol=ATOL)


@pulse.kernel(unroll_threshold=0)
def _readout_line_synced_in(q):
    """#995's one-qudit form: a readout line synced into a loop that drives,
    its tone retuned after the loop and read out with."""
    d, r = get_drive_line(q), get_readout_line(q)
    for _ in range(3):
        drive(d, square(40, 0.05))
        sync(d, r)
    shift_frequency(r.tone, -1e6)
    readout(r, square(80, 0.05))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_readout_line_synced_into_a_kept_loop_is_retuned_where_it_is(policy):
    kept = pulse.compile(_readout_line_synced_in, schedule=policy).lower(A)
    written = pulse.compile(
        _readout_line_synced_in, schedule=policy, unroll_threshold=UNROLL_ALL
    ).lower(A)
    assert (_kept_loops(kept), _kept_loops(written)) == (1, 0)
    assert _said(kept) == _said(written)
    np.testing.assert_allclose(_state(kept), _state(written), rtol=0, atol=ATOL)


_DRIVEN_AFTER_THE_SYNC = """\
def program(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    for _ in range(ROUNDS):
        m0 = readout(r0, square(40, 0.05))
        sync(r0, d0, d1, r1)
        if m0:
            drive(d0, square(8, 0.0))
        shift_frequency(d1.tone, 1000000.0)
    wait(d0, 1)
    drive(d1, square(8, 0.01))
"""


@pytest.mark.parametrize("rounds", (1, 2, 4))
def test_a_line_synced_with_one_driven_after_the_sync_is_retuned_where_it_is(rounds):
    """The example tests/test_property_programs.py shrank to (#995), in one
    to four rounds: `d1` enters the loop only through the sync, beside `d0`,
    which a measured branch drives after it, so the round before leaves `d0`
    later in one arm than in the other."""
    scope: dict = {}
    exec(_DRIVEN_AFTER_THE_SYNC.replace("ROUNDS", str(rounds)), {}, scope)
    kernel = pulse.kernel(scope["program"])
    qudits = (QS.qudits[0], QS.qudits[10])
    kept = pulse.compile(kernel, unroll_threshold=0).lower(*qudits)
    written = pulse.compile(kernel, unroll_threshold=UNROLL_ALL).lower(*qudits)
    assert _kept_loops(kept) >= 1
    assert _said(kept) == _said(written)
    np.testing.assert_allclose(_state(kept), _state(written), rtol=0, atol=ATOL)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("where", ("inside", "nested", "before"))
def test_phase_on_a_drive_line_synced_with_readout(policy, where):
    """#1413: the first round inherits the entry sync, later ones the final sync."""
    from tests._exports import written_out_differs

    @pulse.kernel
    def program(a, b):
        d0 = get_drive_line(a)
        d1 = get_drive_line(b)
        r0 = get_readout_line(a)
        r1 = get_readout_line(b)
        x0 = d0.get_calibration(pulse.gates.X)
        h1 = d1.get_calibration(pulse.gates.X90)
        ro1 = r1.get_calibration(pulse.gates.READOUT)
        set_frequency(d1.tone, 3992948484.9568615)
        drive(d0, x0)
        sync(d0, r0, d1)
        if where == "before":
            set_phase(d1.tone, 1.0)
        if where == "nested":
            for _ in range(3):
                for _ in range(3):
                    set_phase(d1.tone, 1.0)
                    readout(r1, ro1)
                    sync(d1, r1)
                    drive(d1, h1)
                    sync(d1, r1)
        else:
            for _ in range(3):
                if where == "inside":
                    set_phase(d1.tone, 1.0)
                readout(r1, ro1)
                sync(d1, r1)
                drive(d1, h1)
                sync(d1, r1)
        drive(d1, h1)

    def pulses(threshold):
        lowered = pulse.compile(program, schedule=policy, unroll_threshold=threshold).lower(
            *QS.qudits[:2]
        )
        assert bool(_kept_loops(lowered)) == (threshold == 0)
        fields = ("start_cycles", "line", "kind", "phase_rad")
        return sorted(
            [
                {key: event[key] for key in fields}
                for event in lowered.export_to_controller()["events"]
                if event["kind"] in ("drive", "readout")
            ],
            key=lambda event: (event["start_cycles"], event["line"], event["kind"]),
        )

    kept, written = pulses(0), pulses(UNROLL_ALL)
    assert written_out_differs(kept, written) == []
    if where == "inside" and policy == "asap":
        drives = [e for e in kept if e["kind"] == "drive"][1:]
        assert [e["start_cycles"] for e in drives] == [600, 1280, 1960, 2040]
        assert [e["phase_rad"] for e in drives[:3]] == pytest.approx(
            [-0.6336281798666925, -0.884955592153876, -0.884955592153876], abs=ATOL
        )
