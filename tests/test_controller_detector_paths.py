# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A detector several readout lines share is checked on every path.

A readout holds its detector for its duration plus the recovery. Readouts
of different lines overlap in time, so a readout is refused when it starts
while any earlier readout it can share a path with still holds the
detector, not only the one that started last before it: under a measured
``if``, a long readout in one arm outlasts a short one in the other, and
what follows the short one can still meet the long one.

The check has three forms that must agree: the native one that says
whether there is a violation, the walk that lists them with every
iteration played, and the walk that lists them from one copy of a long
rolled loop. Generated programs with conditions, nested branches, rolled
loops and controllers on other clocks are checked against a search of
every pair of readouts.
"""

from __future__ import annotations

import random
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, controller
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests import _seeds

SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]
QUDITS = 4


def _target(system: ControlSystem | None = None) -> Any:
    qudits = {
        k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6)
        for k in range(QUDITS)
    }
    if system is None:
        return pulse.quantum_system(name="four", qudits=qudits)
    return pulse.quantum_system(name="four", qudits=qudits, control_system=system)


QPU = _target()
# Qudits 1 to 3 on one detector; qudit 0, which the branches measure, on none.
SHARED = Controller(detectors={1: 0, 2: 0, 3: 0}, detector_recovery_cycles=16)


def _detector(found: Any) -> list[str]:
    return [v for v in found if v.startswith("detector ")]


def _native(lowered: Any, limits: Controller) -> list[str] | None:
    """The detector violations the native check finds, or ``None`` when it
    leaves the program to the walk: a loop out of step, or readouts in
    rolled loops beside each other."""
    found = controller._native_check(lowered, limits)
    if any("out of step" in v or "checked from the walk" in v for v in found):
        return None
    return _detector(found)


def _walked(
    monkeypatch: pytest.MonkeyPatch, lowered: Any, limits: Controller, every: bool
) -> list[str]:
    """The detector violations ``check`` lists when the native check sends
    it to its walk; with *every*, with every iteration of every loop played."""
    walk = controller._walk

    def played(*args: Any, summary: Any = None, **kwargs: Any) -> Any:
        return walk(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_found_natively", lambda *args, **kwargs: True)
        if every:
            patch.setattr(controller, "_walk", played)
        return _detector(check(lowered, limits))


def _searched(lowered: Any, limits: Controller) -> list[str]:
    """What the rule gives by a search of every pair: each readout with
    the earlier readout on its detector, not in another arm of a branch it
    is in, that frees the detector last, when that is after it starts."""
    from cudaq_pulse import _clocks

    machine = lowered.options.machine
    clocks = _clocks.plan(limits, lowered.quantum_system.clock_ghz, machine.reference_clock_ghz)
    events = controller._walk(lowered, True, controller._native_clock(clocks), False)[1]
    readouts = sorted(
        (
            e
            for e in events
            if e["kind"] == "readout" and e["qudit"] in limits.detectors and e["end_cycles"]
        ),
        key=lambda e: (e["start_cycles"], e["index"]),
    )

    def apart(a: Any, b: Any) -> bool:
        arms = {c["branch"]: c["arm"] for c in a["conditions"]}
        return any(arms.get(c["branch"], c["arm"]) != c["arm"] for c in b["conditions"])

    found: dict[int, list[str]] = {}
    # The earlier readouts that still hold a detector, in start order.
    holding: list[Any] = []
    for event in readouts:
        detector = limits.detectors[event["qudit"]]
        free, holder = event["start_cycles"], None
        holding = [
            e
            for e in holding
            if e["end_cycles"] + limits.detector_recovery_cycles > event["start_cycles"]
        ]
        for earlier in holding:
            if limits.detectors[earlier["qudit"]] != detector or apart(earlier, event):
                continue
            end = earlier["end_cycles"] + limits.detector_recovery_cycles
            if end > free:
                free, holder = end, earlier
        holding.append(event)
        if holder is not None:
            found.setdefault(detector, []).append(
                f"detector {detector}: the readout of qudit {event['qudit']} at "
                f"{event['start_cycles']} starts before the detector is free at {free} "
                f"(the readout of qudit {holder['qudit']} at {holder['start_cycles']})"
            )
    return [v for detector in sorted(found) for v in found[detector]]


def _agree(
    monkeypatch: pytest.MonkeyPatch, lowered: Any, limits: Controller, flat: bool = False
) -> list[str]:
    """The detector violations of *lowered*, the same from each form of
    the check. The native check samples a loop of three iterations or more:
    it then finds a violation exactly when there is one; of a *flat*
    program, one without such a loop, it finds each of them."""
    searched = _searched(lowered, limits)
    assert _walked(monkeypatch, lowered, limits, True) == searched
    assert _walked(monkeypatch, lowered, limits, False) == searched
    if limits.clock_ghz is None or limits.clock_ghz == lowered.quantum_system.clock_ghz:
        native = _native(lowered, limits)
        if native is not None:
            assert bool(native) == bool(searched)
            if flat:
                assert native == searched
        assert _detector(check(lowered, limits)) == searched
    return searched


# ── The program that was accepted ─────────────────────────────────────────────

LOADED = """
module {
  func.func private @round(%a: !pulse.qudit, %b: !pulse.qudit, %c: !pulse.qudit,
        %d: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %ra, %ta = pulse.get_readout_line %a : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %rb, %tb = pulse.get_readout_line %b : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %rc, %tc = pulse.get_readout_line %c : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %rd, %td = pulse.get_readout_line %d : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %n40 = arith.constant 40 : i64
    %n100 = arith.constant 100 : i64
    %n8 = arith.constant 8 : i64
    %n20 = arith.constant 20 : i64
    %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w100 = pulse.square %n100, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w8 = pulse.square %n8, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w20 = pulse.square %n20, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %ra1, %ta1, %m = pulse.readout %ra, %w40, %ta, iq <{duration_cycles = 40 : i64,
          start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone ->
          !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %rb2, %tb2, %rc2, %tc2 = scf.if %bit -> (!pulse.readout_line, !pulse.tone,
          !pulse.readout_line, !pulse.tone) {
      %rb1, %tb1, %mb = pulse.readout %rb, %w100, %tb, iq <{duration_cycles = 100 : i64,
            start_cycles = 40 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone ->
            !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %rb1, %tb1, %rc, %tc : !pulse.readout_line, !pulse.tone, !pulse.readout_line,
            !pulse.tone
    } else {
      %rc1, %tc1, %mc = pulse.readout %rc, %w8, %tc, iq <{duration_cycles = 8 : i64,
            start_cycles = 48 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone ->
            !pulse.readout_line, !pulse.tone, !pulse.measurement
      scf.yield %rb, %tb, %rc1, %tc1 : !pulse.readout_line, !pulse.tone, !pulse.readout_line,
            !pulse.tone
    }
    %rd1, %td1, %md = pulse.readout %rd, %w20, %td, iq <{duration_cycles = 20 : i64,
          start_cycles = LAST : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone ->
          !pulse.readout_line, !pulse.tone, !pulse.measurement
    return
  }
}
"""


def _loaded(last: int, **kwargs: Any) -> Any:
    text = LOADED.replace("LAST", str(last))
    return pulse.load(text, entry="round", qudits=QPU.qudits, **kwargs)


def test_a_readout_after_the_short_arm_meets_the_long_arm(monkeypatch):
    # One arm reads qudit 1 over cycles 40 to 140, the other qudit 2 over 48
    # to 56; the detector recovers in 16. A readout of qudit 3 at 72 follows
    # the short arm's readout, and on the long arm's path the detector is
    # busy until 156.
    refused = (
        "detector 0: the readout of qudit 3 at 72 starts before the detector is free at 156 "
        "(the readout of qudit 1 at 40)"
    )
    program = _loaded(72)
    assert _agree(monkeypatch, program, SHARED, True) == [refused]
    with pytest.raises(ControllerLimitError) as error:
        _loaded(72, control_system=ControlSystem(controllers=[SHARED]))
    assert list(error.value.violations) == [refused]


@pytest.mark.parametrize("last", [155, 156, 200])
def test_a_readout_may_start_when_the_recovery_ends(monkeypatch, last):
    found = _agree(monkeypatch, _loaded(last), SHARED, True)
    assert bool(found) == (last < 156)
    if last >= 156:
        assert _loaded(last, control_system=ControlSystem(controllers=[SHARED])) is not None


def test_detectors_of_their_own_are_not_held_against_each_other(monkeypatch):
    apart = Controller(detectors={1: 0, 2: 1, 3: 2}, detector_recovery_cycles=16)
    assert _agree(monkeypatch, _loaded(72), apart, True) == []
    # Qudit 3 shares the short arm's detector only: free at 72.
    short = Controller(detectors={1: 0, 2: 1, 3: 1}, detector_recovery_cycles=16)
    assert _agree(monkeypatch, _loaded(72), short, True) == []
    assert len(_agree(monkeypatch, _loaded(71), short, True)) == 1


# ── Kernels ──────────────────────────────────────────────────────────────────


def _kernels(trips: int) -> dict[str, Any]:
    @pulse.kernel
    def long_then(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        if readout(r0, square(40, 0.05)):
            readout(r1, square(100, 0.05))
        else:
            # The wait keeps the short readout at the arm's start.
            readout(r2, square(8, 0.05))
            wait(r2, 92)
        wait(r3, 72)
        readout(r3, square(20, 0.05))

    @pulse.kernel
    def long_else(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        if readout(r0, square(40, 0.05)):
            readout(r2, square(8, 0.05))
            wait(r2, 92)
        else:
            readout(r1, square(100, 0.05))
        wait(r3, 72)
        readout(r3, square(20, 0.05))

    @pulse.kernel
    def nested(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        m = readout(r0, square(20, 0.05))
        k = readout(r0, square(20, 0.05))
        if m:
            if k:
                readout(r1, square(100, 0.05))
            else:
                readout(r2, square(8, 0.05))
                wait(r2, 92)
        else:
            readout(r2, square(8, 0.05))
            wait(r2, 92)
        wait(r3, 72)
        readout(r3, square(20, 0.05))

    @pulse.kernel
    def in_a_loop(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        for _ in range(trips):
            if readout(r0, square(40, 0.05)):
                readout(r1, square(100, 0.05))
            else:
                readout(r2, square(8, 0.05))
                wait(r2, 92)
            wait(r3, 72)
            readout(r3, square(20, 0.05))
            sync(r0, r1, r2, r3)
            wait(r0, 16)
            wait(r3, 16)

    @pulse.kernel
    def loop_in_the_arm(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        if readout(r0, square(40, 0.05)):
            for _ in range(trips):
                readout(r1, square(40, 0.05))
                wait(r1, 16)
        else:
            readout(r2, square(8, 0.05))
            wait(r2, 56 * trips - 8)
        wait(r3, 72)
        readout(r3, square(20, 0.05))

    @pulse.kernel
    def next_iteration(q0, q1, q2, q3):
        # The arm an iteration takes is held against the next iteration's
        # readouts, whichever arm that takes.
        r0, r1, r2 = get_readout_line(q0), get_readout_line(q1), get_readout_line(q2)
        for _ in range(trips):
            if readout(r0, square(40, 0.05)):
                readout(r1, square(100, 0.05))
            else:
                readout(r2, square(8, 0.05))
            wait(r0, 30)

    return {
        "long_then": long_then,
        "long_else": long_else,
        "nested": nested,
        "in_a_loop": in_a_loop,
        "loop_in_the_arm": loop_in_the_arm,
        "next_iteration": next_iteration,
    }


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(
    keep=["alap-loop_in_the_arm-100-1", "alap_rcp-next_iteration-100-1", "rcp-next_iteration-100-1"]
)
@pytest.mark.parametrize("threshold", [1, 1000])
@pytest.mark.parametrize("trips", [4, 100])
@pytest.mark.parametrize("name", list(_kernels(1)))
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_kernel_whose_short_arm_frees_the_detector_early_is_refused(
    monkeypatch, schedule, name, trips, threshold
):
    kernel = _kernels(trips)[name]
    lowered = pulse.compile(
        kernel, quantum_system=QPU, schedule=schedule, unroll_threshold=threshold
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, SHARED, name in ("long_then", "long_else", "nested"))
    assert found
    qpu = _target(ControlSystem(controllers=[SHARED]))
    with pytest.raises(ControllerLimitError) as error:
        pulse.compile(
            kernel, quantum_system=qpu, schedule=schedule, unroll_threshold=threshold
        ).lower(*qpu.qudits)
    assert _detector(error.value.violations) == found


# ── A readout that holds the detector into a rolled loop ─────────────────────


def _spanning(trips: int) -> dict[str, Any]:
    @pulse.kernel
    def before(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(400, 0.05))
        for _ in range(trips):
            readout(r2, square(20, 0.05))
            wait(r2, 20)

    @pulse.kernel
    def in_an_arm_before(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        if readout(r0, square(40, 0.05)):
            wait(r1, 16)
            readout(r1, square(400, 0.05))
        else:
            wait(r3, 16)
            readout(r3, square(8, 0.05))
            wait(r3, 392)
        wait(r2, 100)
        for _ in range(trips):
            readout(r2, square(20, 0.05))
            wait(r2, 20)

    @pulse.kernel
    def in_the_other_arm(q0, q1, q2, q3):
        r0, r1, r2 = get_readout_line(q0), get_readout_line(q1), get_readout_line(q2)
        if readout(r0, square(40, 0.05)):
            wait(r1, 16)
            readout(r1, square(4000, 0.05))
        else:
            wait(r2, 16)
            for _ in range(trips):
                readout(r2, square(20, 0.05))
                wait(r2, 20)

    return {
        "before": before,
        "in_an_arm_before": in_an_arm_before,
        "in_the_other_arm": in_the_other_arm,
    }


@pytest.mark.parametrize("name", ["before", "in_an_arm_before"])
@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_readout_held_into_a_rolled_loop_is_held_against_each_copy_it_reaches(
    monkeypatch, schedule, name
):
    # The loop's copies start 40 cycles apart: the long readout holds the
    # detector into several of them, and into none of the rest.
    lowered = pulse.compile(
        _spanning(100)[name], quantum_system=QPU, schedule=schedule, unroll_threshold=1
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, SHARED)
    assert 5 < len(found) < 15 and all("(the readout of qudit 1 at" in v for v in found)


@pytest.mark.parametrize("trips", [100, 3_000_000])
@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_rolled_loop_in_one_arm_is_not_held_against_the_other_arm(monkeypatch, schedule, trips):
    # The long readout is on no path of the loop, however many copies it
    # spans: they are checked from one copy.
    lowered = pulse.compile(
        _spanning(trips)["in_the_other_arm"],
        quantum_system=QPU,
        schedule=schedule,
        unroll_threshold=1,
    ).lower(*QPU.qudits)
    assert _walked(monkeypatch, lowered, SHARED, False) == []
    assert _native(lowered, SHARED) == []
    assert list(check(lowered, SHARED)) == []
    if trips == 100:
        assert _agree(monkeypatch, lowered, SHARED) == []


# ── A readout beside a rolled loop ───────────────────────────────────────────

BESIDE = Controller(detectors={1: 0, 3: 0}, detector_recovery_cycles=16)


def _beside(trips: int, gap: int, length: int = 20, first: bool = False) -> Any:
    # The loop reads qudit 1 at 0, 40, 80, ... for 20 cycles; qudit 3 is
    # read once, *gap* cycles in, on a line the loop does not touch.
    @pulse.kernel
    def after(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(trips):
            readout(r1, square(20, 0.05))
            wait(r1, 20)
        wait(r3, gap)
        readout(r3, square(length, 0.05))

    @pulse.kernel
    def before(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        wait(r3, gap)
        readout(r3, square(length, 0.05))
        for _ in range(trips):
            readout(r1, square(20, 0.05))
            wait(r1, 20)

    return before if first else after


@pytest.mark.pairwise
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("gap", [0, 40, 80, 200, 210, 3920, 3960])
@pytest.mark.parametrize("trips", [4, 5, 100])
def test_a_readout_beside_a_rolled_loop_is_held_against_the_iteration_it_meets(
    monkeypatch, trips, gap, first
):
    # The native check walks a long loop at its first two iterations and
    # its last: the readout can meet any of the others.
    kernel = _beside(trips, gap, first=first)
    for threshold in (1, 1000):
        lowered = pulse.compile(
            kernel, quantum_system=QPU, schedule="asap", unroll_threshold=threshold
        ).lower(*QPU.qudits)
        found = _agree(monkeypatch, lowered, BESIDE)
        assert bool(found) == (gap < 40 * trips - 4)
        qpu = _target(ControlSystem(controllers=[BESIDE]))
        compiled = pulse.compile(
            kernel, quantum_system=qpu, schedule="asap", unroll_threshold=threshold
        )
        if found:
            with pytest.raises(ControllerLimitError) as error:
                compiled.lower(*qpu.qudits)
            assert _detector(error.value.violations) == found
        else:
            assert compiled.lower(*qpu.qudits) is not None


def _readout(qudit: int, start: int, length: int) -> dict[str, Any]:
    return {"start_cycles": start, "end_cycles": start + length, "conditions": [], "qudit": qudit}


# Events and loops given whole to the sweep, in program order: an event, or
# (the events of a loop's body, its copies), a copy every 40 cycles.
GIVEN_WHOLE = {
    # The second loop reads qudit 3 10 cycles into an iteration of the
    # first and again 30 later, when the next iteration of the first
    # starts: its second readout comes after that one.
    "an iteration reaches past the next of the other loop": (
        [_readout(1, 0, 8), _readout(3, 10, 4), _readout(3, 40, 4)],
        [([0], 6), ([1, 2], 6)],
        11,
    ),
    # The loop's second readout starts with the next iteration's first; a
    # readout before the loop in the program starts with the last
    # iteration's second, and comes before it.
    "a readout starts with the last readout of the loop's last copy": (
        [_readout(3, 240, 4), _readout(1, 0, 8), _readout(1, 40, 4)],
        [0, ([1, 2], 6)],
        6,
    ),
    # The loop of qudit 3, first in the program, starts with the second
    # readout of one copy of the other loop and the first of the next.
    "a loop starts with the last readout of a copy of the loop after it": (
        [_readout(3, 80, 4), _readout(1, 0, 8), _readout(1, 40, 4)],
        [([0], 5), ([1, 2], 6)],
        10,
    ),
}


@pytest.mark.parametrize("name", list(GIVEN_WHOLE))
def test_the_sweep_orders_loops_given_whole_as_every_iteration_played_is(name):
    from cudaq_pulse import _loops

    hold, period = 4, 40
    events, program, violations = GIVEN_WHOLE[name]
    nodes: list[Any] = []
    for node in program:
        if type(node) is int:
            nodes.append(node)
        else:
            body, copies = node
            loop = _loops._Rep(body[0], body[-1] + 1, copies, period, 0)
            loop.body = list(body)
            nodes.append(loop)

    def text(qudit: int, start: Any, holder: int, began: Any) -> Any:
        return _loops._Text(f"{qudit} at ", start, f" after {holder} at ", began)

    def pair(previous: Any, dp: int, event: Any, de: int, fixed: Any, key: int) -> Any:
        return text(
            event["qudit"],
            (event["start_cycles"] + de, key),
            previous["qudit"],
            (previous["start_cycles"] + dp, key),
        )

    sweep = _loops._Held(events, pair, _loops._Budget(), (0, 1), hold)
    found = _loops.finished(sweep.held(sweep.items(nodes, 0, (), ()), [])[0])
    # Every iteration played, in the order of start and place in the program.
    played = []
    for node in program:
        body, copies = ([node], 1) if type(node) is int else node
        for c in range(copies):
            for k in body:
                e = events[k]
                played.append(
                    (
                        e["start_cycles"] + period * c,
                        len(played),
                        e["end_cycles"] + period * c + hold,
                        e["qudit"],
                    )
                )
    played.sort()
    wanted = []
    for at, (start, _, _, qudit) in enumerate(played):
        earlier = [
            (free, -k, began, holder) for k, (began, _, free, holder) in enumerate(played[:at])
        ]
        free, _, began, holder = max(earlier, default=(start, 0, 0, 0))
        if free > start:
            wanted.append(text(qudit, start, holder, began).render(0))
    assert found == wanted and len(found) == violations


def test_a_cut_that_cuts_nothing_still_leaves_less_to_order(monkeypatch):
    # Whatever the cut of a loop around a readout gives, the walk orders
    # fewer copies after it: with a cut that gives the loop back, it opens
    # the copies one by one and lists what every readout played gives.
    from cudaq_pulse import _loops

    lowered = pulse.compile(
        _beside(100, 200), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    wanted = _searched(lowered, BESIDE)
    calls = [0]

    def nothing(self: Any, item: Any, start: int) -> list[Any]:
        calls[0] += 1
        assert calls[0] < 1000
        return [item]

    monkeypatch.setattr(_loops._Held, "cut", nothing)
    assert wanted and _walked(monkeypatch, lowered, BESIDE, False) == wanted


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("gap", [200, 224, 119_999_980])
def test_a_readout_beside_a_loop_of_millions_is_checked_without_playing_it(monkeypatch, gap, first):
    # With 4 cycles of recovery, a readout of 8 cycles fits between two
    # iterations: from 24 to 28 cycles into one.
    limits = Controller(detectors={1: 0, 3: 0}, detector_recovery_cycles=4)
    lowered = pulse.compile(
        _beside(3_000_000, gap, 8, first),
        quantum_system=QPU,
        schedule="asap",
        unroll_threshold=1,
    ).lower(*QPU.qudits)
    from cudaq_pulse import _loops

    taken = _walks(monkeypatch)
    spent = []
    spend = _loops._Budget.spend
    monkeypatch.setattr(
        _loops._Budget, "spend", lambda self, copies: spent.append(copies) or spend(self, copies)
    )
    found = list(check(lowered, limits))
    assert len(found) == (0 if gap == 224 else 1)
    # One cut around the readout: no copy is opened in its turn, and the
    # one copy that the readout starts with counts among those played.
    assert taken[1] == 0 and sum(spent) == (1 if gap == 200 else 0)
    if gap == 200:
        assert found == [
            "detector 0: the readout of qudit 3 at 200 starts before the detector is free at 224 "
            "(the readout of qudit 1 at 200)"
            if not first
            else "detector 0: the readout of qudit 1 at 200 starts before the detector is free "
            "at 212 (the readout of qudit 3 at 200)"
        ]


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["2020-3000000"])
@pytest.mark.parametrize("trips", [100, 3_000_000])
@pytest.mark.parametrize("offset", [20, 24, 2020, 2024])
def test_two_rolled_loops_beside_each_other_are_held_iteration_against_iteration(
    monkeypatch, offset, trips
):
    # One loop reads qudit 1 at 0, 40, ... for 20 cycles, the other qudit 3
    # for 8 cycles, *offset* cycles in and every 40: with 4 cycles of
    # recovery it fits from 24 to 28 cycles into an iteration of the first.
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(trips):
            readout(r1, square(20, 0.05))
            wait(r1, 20)
        wait(r3, offset)
        for _ in range(trips):
            readout(r3, square(8, 0.05))
            wait(r3, 32)

    limits = Controller(detectors={1: 0, 3: 0}, detector_recovery_cycles=4)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    fits = offset % 40 == 24
    assert bool(_native(lowered, limits)) == (not fits)
    found = check(lowered, limits)
    # Every iteration of the second loop that starts beside the first: they
    # are counted from one iteration of both loops, in step.
    assert len(found) == (0 if fits else trips - offset // 40)
    if not fits:
        at = offset - offset % 40
        assert found[0] == (
            f"detector 0: the readout of qudit 3 at {offset} starts before the detector is "
            f"free at {at + 24} (the readout of qudit 1 at {at})"
        )
        last = offset + 40 * (len(found) - 1)
        assert found[len(found) - 1] == (
            f"detector 0: the readout of qudit 3 at {last} starts before the detector is "
            f"free at {last + 4} (the readout of qudit 1 at {last - 20})"
        )
    if trips == 100:
        assert _agree(monkeypatch, lowered, limits) == list(found)


def _nested(phase: int, beside: str) -> Any:
    # 3,000,000 rounds of 200 readouts of qudit 1, 20 cycles every 40, a
    # round every 8020 cycles; beside them, *phase* cycles in, qudit 3 is
    # read for 8 cycles once a round, or 200 times a round in step.
    @pulse.kernel
    def once(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r1, square(20, 0.05))
                wait(r1, 20)
            wait(r1, 20)
        wait(r3, phase)
        for _ in range(3_000_000):
            readout(r3, square(8, 0.05))
            wait(r3, 8012)

    @pulse.kernel
    def twins(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r1, square(20, 0.05))
                wait(r1, 20)
            wait(r1, 20)
        wait(r3, phase)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r3, square(8, 0.05))
                wait(r3, 32)
            wait(r3, 20)

    return once if beside == "once" else twins


@pytest.mark.parametrize(
    "beside, phase, held",
    [
        # After the round's last readout, and between two of its readouts.
        ("once", 8004, 0),
        ("once", 4024, 0),
        ("once", 4004, 3_000_000),
        ("twins", 24, 0),
        ("twins", 20, 0),
        ("twins", 12, 600_000_000),
        # A round on: the first round of the one beside the second of the other.
        ("twins", 8044, 0),
        ("twins", 8036, 599_999_800),
    ],
)
def test_nested_rolled_loops_beside_each_other_are_decided_whatever_their_length(
    beside, phase, held
):
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    kernel = _nested(phase, beside)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    assert bool(_native(lowered, limits)) == bool(held)
    found = check(lowered, limits)
    assert len(found) == held
    qpu = _target(ControlSystem(controllers=[limits]))
    compiled = pulse.compile(kernel, quantum_system=qpu, schedule="asap", unroll_threshold=1)
    if not held:
        assert compiled.lower(*qpu.qudits) is not None
        return
    at = 8020 * (phase // 8020) + 40 * (phase % 8020 // 40)
    assert found[0] == (
        f"detector 0: the readout of qudit 3 at {phase} starts before the detector is free at "
        f"{at + 20} (the readout of qudit 1 at {at})"
    )
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(*qpu.qudits)
    assert len(error.value.violations) == held


def _rounds(
    first: int, second: int, each: int, start: int, sets: int = 0, between: int = 40
) -> Any:
    """Rounds of *each* readouts of 8 cycles, one every 700: *first* rounds
    of qudit 1, 480 cycles between rounds, beside *second* rounds of qudit
    3 from cycle *start*, 2160 cycles between rounds. The rounds of the two
    lines are of different lengths, so they drift past each other. With
    *sets*, each line runs that many sets of its rounds, 40 cycles between
    the second line's sets and *between* between the first's."""
    source = [
        "@pulse.kernel",
        "def rounds(q0, q1, q2, q3):",
        "    r1, r3 = get_readout_line(q1), get_readout_line(q3)",
        f"    wait(r3, {start})",
    ]
    for line, count, rest in ((1, first, 480), (3, second, 2160)):
        indent = "    "
        if sets:
            source.append(f"{indent}for c{line} in range({sets}):")
            indent += "    "
        source += [
            f"{indent}for a{line} in range({count}):",
            f"{indent}    for b{line} in range({each}):",
            f"{indent}        readout(r{line}, square(8, 0.05))",
            f"{indent}        wait(r{line}, 692)",
            f"{indent}    wait(r{line}, {rest})",
        ]
        if sets:
            source.append(f"{indent}wait(r{line}, {between if line == 1 else 40})")
    found: dict[str, Any] = {"pulse": pulse}
    exec("\n".join(source) + "\n", found)
    return found["rounds"]


def _met(first: int, second: int, each: int, start: int) -> int:
    """The readouts of ``_rounds`` that start while one of the other line
    holds the detector, by a count over every pair of rounds."""
    met = 0
    for a in range(first):
        for b in range(second):
            # Readout j of round b starts this many cycles after readout
            # i of round a, plus 700 * (j - i).
            ahead = start + b * (700 * each + 2160) - a * (700 * each + 480)
            by = -((ahead + 7) // 700)
            if abs(ahead + 700 * by) < 8 and abs(by) < each:
                met += each - abs(by)
    return met


def _walks(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts the loops the walk of summarized loops takes from here on,
    and the copies it opens one by one."""
    from cudaq_pulse import _loops

    taken = [0, 0]
    loop, opened = _loops._Held.loop, _loops._Held.opened

    def counted(self: Any, item: Any, leases: Any) -> Any:
        taken[0] += 1
        return loop(self, item, leases)

    def one(self: Any, item: Any, until: Any = None) -> Any:
        taken[1] += 1
        return opened(self, item, until)

    monkeypatch.setattr(_loops._Held, "loop", counted)
    monkeypatch.setattr(_loops._Held, "opened", one)
    return taken


@pytest.mark.parametrize("first, second", [(819, 1011), (700, 864), (410, 506)])
def test_rounds_that_drift_past_each_other_without_meeting_are_accepted_without_a_walk(
    monkeypatch, first, second
):
    # The periods of the rounds let two readouts meet; the numbers of
    # rounds never bring them there. The native check decides it from the
    # periods and the counts: the walk takes no loop.
    assert _met(first, second, 1289, 320) == 0
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    kernel = _rounds(first, second, 1289, 320)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    taken = _walks(monkeypatch)
    assert _native(lowered, limits) == []
    assert list(check(lowered, limits)) == []
    qpu = _target(ControlSystem(controllers=[limits]))
    compiled = pulse.compile(kernel, quantum_system=qpu, schedule="asap", unroll_threshold=1)
    assert compiled.lower(*qpu.qudits) is not None
    assert taken == [0, 0]


def test_rounds_that_drift_into_each_other_are_counted_round_by_round(monkeypatch):
    # From cycle 4 the second line's readouts start in the first line's
    # wherever two rounds run beside each other in step: the walk takes
    # the rounds one by one and the readouts of two rounds from one copy.
    first, second, each = 300, 370, 1289
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(
        _rounds(first, second, each, 4), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    taken = _walks(monkeypatch)
    found = check(lowered, limits)
    assert len(found) == _met(first, second, each, 4) > 10_000
    assert found[0] == (
        "detector 0: the readout of qudit 3 at 4 starts before the detector is free at 8 "
        "(the readout of qudit 1 at 0)"
    )
    # Each round is opened once and taken with the rounds it runs beside:
    # a few loops a round, not one a readout.
    assert taken[0] < 8 * (first + second) and taken[1] <= first + second + 2


def test_rounds_past_what_the_walk_plays_stop_it_at_once(monkeypatch):
    # 3,000,000 rounds of 200 readouts beside as many a little longer: they
    # meet in later rounds, which the walk would have to take one by one.
    # It says so before it takes any.
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r1, square(20, 0.05))
                wait(r1, 20)
            wait(r1, 20)
        wait(r3, 24)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r3, square(8, 0.05))
                wait(r3, 32)
            wait(r3, 40)

    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    assert _native(lowered, limits)
    taken = _walks(monkeypatch)
    with pytest.raises(ValueError, match="plays more than 1048576 copies"):
        check(lowered, limits)
    assert taken[0] < 20 and taken[1] < 20


@pytest.mark.parametrize("start", [4, 320, 696])
@pytest.mark.parametrize("sets", [0, 3])
def test_rounds_that_drift_are_checked_alike_by_every_form_of_the_check(monkeypatch, sets, start):
    # Small enough to play every readout; with sets of rounds, three
    # loops deep.
    first, second, each = (70, 90, 70) if not sets else (5, 6, 70)
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(
        _rounds(first, second, each, start, sets),
        quantum_system=QPU,
        schedule="asap",
        unroll_threshold=1,
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, limits)
    if not sets:
        assert len(found) == _met(first, second, each, start)


def test_sets_of_rounds_three_loops_deep_that_never_meet_are_accepted_without_a_walk(monkeypatch):
    # 40 rounds beside 50 do not meet, and the sets of the two lines are
    # as long as each other: every set repeats the first.
    each = 1289
    between = 50 * (700 * each + 2160) - 40 * (700 * each + 480) + 40
    assert _met(40, 50, each, 320) == 0
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(
        _rounds(40, 50, each, 320, 200_000, between),
        quantum_system=QPU,
        schedule="asap",
        unroll_threshold=1,
    ).lower(*QPU.qudits)
    taken = _walks(monkeypatch)
    assert list(check(lowered, limits)) == []
    assert taken == [0, 0]


def test_a_recovery_that_outlasts_nested_iterations_is_not_followed_copy_by_copy(monkeypatch):
    # After a readout, 3,000,000 rounds of 200 readouts with a recovery of
    # 1,000,000,000 cycles: every readout starts while the one before it
    # holds the detector, which outlasts the first readout from the second
    # round on. The walk stops looking at the first readout there.
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(40, 0.05))
        sync(r1, r2)
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r2, square(20, 0.05))
                wait(r2, 20)
            wait(r2, 20)

    limits = Controller(detectors={1: 0, 2: 0}, detector_recovery_cycles=10**9)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    taken = _walks(monkeypatch)
    found = check(lowered, limits)
    assert len(found) == 600_000_000
    assert found[0].endswith("(the readout of qudit 1 at 0)")
    assert found[1].endswith("(the readout of qudit 2 at 40)")
    assert found[599_999_999].endswith("(the readout of qudit 2 at 24059999940)")
    assert taken[0] < 20


def test_a_readout_that_outlasts_millions_of_nested_iterations_counts_them():
    # 9,000,000,000 cycles of readout beside 3,000,000 rounds of 200
    # readouts, a round every 8020 cycles: it holds the detector against
    # each readout that starts before it ends.
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(9_000_000_000, 0.05))
        for _ in range(3_000_000):
            for _ in range(200):
                readout(r2, square(20, 0.05))
                wait(r2, 20)
            wait(r2, 20)

    limits = Controller(detectors={1: 0, 2: 0})
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    found = check(lowered, limits)
    rounds, rest = divmod(9_000_000_000, 8020)
    held = 200 * rounds + -(-rest // 40)
    assert held == 224_438_903 and len(found) == held
    for k in (0, 1, 199, 200, 100_000_000, held - 1):
        start = 8020 * (k // 200) + 40 * (k % 200)
        assert found[k] == (
            f"detector 0: the readout of qudit 2 at {start} starts before the detector is free "
            "at 9000000000 (the readout of qudit 1 at 0)"
        )


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(keep=["False-384-16"])
@pytest.mark.parametrize("recovery", [15, 16, 17, 100])
@pytest.mark.parametrize("length", [384, 400, 2000])
@pytest.mark.parametrize("nested", [False, True])
def test_the_copies_an_earlier_readout_holds_end_where_it_frees_the_detector(
    monkeypatch, nested, length, recovery
):
    # The readout frees the detector at a copy's start, a cycle before or
    # a cycle after; with 100 cycles of recovery each copy also starts
    # before the copy before it frees the detector, and is listed with the
    # one of the two that frees it last.
    @pulse.kernel
    def flat(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(length, 0.05))
        for _ in range(100):
            readout(r2, square(20, 0.05))
            wait(r2, 20)

    @pulse.kernel
    def rounds(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(length, 0.05))
        for _ in range(70):
            for _ in range(5):
                readout(r2, square(20, 0.05))
                wait(r2, 20)
            wait(r2, 24)

    limits = Controller(detectors={1: 0, 2: 0}, detector_recovery_cycles=recovery)
    lowered = pulse.compile(
        rounds if nested else flat, quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, limits)
    assert any("(the readout of qudit 1 at 0)" in v for v in found)
    assert any("(the readout of qudit 2 at" in v for v in found) == (recovery == 100)


@pytest.mark.each_value
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("gap", [196, 200, 204, 212, 216, 220, 228, 232])
def test_a_readout_that_starts_with_one_of_two_readouts_of_an_iteration_keeps_its_place(
    monkeypatch, gap, first
):
    # An iteration reads qudit 1 at its start and qudit 2 16 cycles in; the
    # readout of qudit 3 starts with one of them, or between them. Readouts
    # that start together are in the order of the program.
    def kernel(trips: int) -> Any:
        @pulse.kernel
        def after(q0, q1, q2, q3):
            r1, r2, r3 = get_readout_line(q1), get_readout_line(q2), get_readout_line(q3)
            for _ in range(trips):
                readout(r1, square(8, 0.05))
                wait(r1, 32)
                wait(r2, 16)
                readout(r2, square(8, 0.05))
                wait(r2, 16)
            wait(r3, gap)
            readout(r3, square(8, 0.05))

        @pulse.kernel
        def before(q0, q1, q2, q3):
            r1, r2, r3 = get_readout_line(q1), get_readout_line(q2), get_readout_line(q3)
            wait(r3, gap)
            readout(r3, square(8, 0.05))
            for _ in range(trips):
                readout(r1, square(8, 0.05))
                wait(r1, 32)
                wait(r2, 16)
                readout(r2, square(8, 0.05))
                wait(r2, 16)

        return before if first else after

    limits = Controller(detectors={1: 0, 2: 0, 3: 0}, detector_recovery_cycles=4)
    lowered = pulse.compile(
        kernel(100), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, limits)
    assert bool(found) == (gap != 228)
    # The same readouts meet whatever the loop's length.
    long = pulse.compile(
        kernel(3_000_000), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    assert list(check(long, limits)) == found


@pytest.mark.parametrize("trips", [100, 3_000_000])
@pytest.mark.parametrize("long", ["then", "else", "both"])
def test_loops_in_step_in_the_two_arms_follow_their_own_copies(monkeypatch, long, trips):
    # The loops of the two arms run in step and share no path. With 30
    # cycles of recovery a readout of 20 or more every 40 cycles still
    # holds the detector when the next starts, and one of 4 does not: each
    # loop is held against its own copy before, not against the other
    # arm's, whichever frees the detector later.
    first = {"then": 20, "else": 4, "both": 20}[long]
    second = {"then": 4, "else": 20, "both": 28}[long]

    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r0, r1, r2 = get_readout_line(q0), get_readout_line(q1), get_readout_line(q2)
        if readout(r0, square(16, 0.05)):
            for _ in range(trips):
                readout(r1, square(first, 0.05))
                wait(r1, 40 - first)
        else:
            for _ in range(trips):
                readout(r2, square(second, 0.05))
                wait(r2, 40 - second)

    limits = Controller(detectors={1: 0, 2: 0}, detector_recovery_cycles=30)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    found = check(lowered, limits)
    assert len(found) == (trips - 1) * (2 if long == "both" else 1)
    for k in (0, 1, len(found) - 1):
        # Each readout is listed with the one of its own qudit before it.
        qudit = found[k].split("qudit ")[1].split(" ")[0]
        assert f"(the readout of qudit {qudit} at" in found[k]
    if trips == 100:
        assert _agree(monkeypatch, lowered, limits) == list(found)


def test_a_readout_between_two_loops_in_step_keeps_its_place_among_their_readouts(monkeypatch):
    # The loops on lines 1 and 3 run in step; the readout of qudit 2,
    # between them in the program, starts with one of qudit 3 and is
    # listed before it.
    def kernel(trips: int) -> Any:
        @pulse.kernel
        def between(q0, q1, q2, q3):
            r1, r2, r3 = get_readout_line(q1), get_readout_line(q2), get_readout_line(q3)
            for _ in range(trips):
                readout(r1, square(12, 0.05))
                wait(r1, 28)
            wait(r2, 2004)
            readout(r2, square(8, 0.05))
            wait(r3, 4)
            for _ in range(trips):
                readout(r3, square(8, 0.05))
                wait(r3, 32)

        return between

    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(
        kernel(100), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    found = _agree(monkeypatch, lowered, limits)
    at = [k for k, v in enumerate(found) if " at 2004 starts" in v]
    assert len(at) == 2 and "qudit 2 at 2004" in found[at[0]] and "qudit 3 at 2004" in found[at[1]]
    long = pulse.compile(
        kernel(3_000_000), quantum_system=QPU, schedule="asap", unroll_threshold=1
    ).lower(*QPU.qudits)
    listed = check(long, limits)
    assert len(listed) == 3_000_001 and listed[: at[1] + 5] == found[: at[1] + 5]


@pytest.mark.parametrize("phase", [10, 16, 20, 24])
def test_a_loop_whose_iteration_outlasts_the_others_period_is_not_taken_in_step(monkeypatch, phase):
    # Both loops repeat every 40 cycles. An iteration of the second reads
    # qudit 3 at its start and 30 cycles in: its second readout comes after
    # the next iteration of the first loop starts, so the two are not one
    # loop of both.
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r1, r3 = get_readout_line(q1), get_readout_line(q3)
        for _ in range(100):
            readout(r1, square(8, 0.05))
            wait(r1, 32)
        wait(r3, phase)
        for _ in range(100):
            readout(r3, square(4, 0.05))
            wait(r3, 26)
            readout(r3, square(4, 0.05))
            wait(r3, 6)

    limits = Controller(detectors={1: 0, 3: 0}, detector_recovery_cycles=4)
    lowered = pulse.compile(kernel, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    found = _agree(monkeypatch, lowered, limits)
    # The second readout starts with the first loop's next iteration, or
    # 6, 10 or 14 cycles into it; an iteration holds the detector for 12.
    # At phase 10 its first readout starts in the first loop's iteration too.
    assert len(found) == {10: 199, 16: 99, 20: 99, 24: 0}[phase]
    assert all(
        "the readout of qudit 3 at" in v and "(the readout of qudit 1 at" in v for v in found
    )


def _in_step(rng: random.Random, rounds: int, each: int) -> str:
    """Loops on three lines that run beside each other: on each line a
    loop of *rounds* readouts, a loop of *rounds* rounds of *each*
    readouts, or one of as many readouts in a row, from a start of its
    own; a readout every 40 cycles, a round every 40 * *each* + 20."""
    lines = [
        "@pulse.kernel",
        "def generated(q0, q1, q2, q3):",
        "    r1, r2, r3 = get_readout_line(q1), get_readout_line(q2), get_readout_line(q3)",
    ]
    period = 40 * each + 20
    for k in (1, 2, 3):
        shape = rng.choice(["rounds", "rounds", "once", "row", "none"])
        length = 4 * rng.randrange(1, 9)
        if shape == "none":
            continue
        lines.append(f"    wait(r{k}, {4 * rng.randrange(0, 2 * period // 4)})")
        if shape == "rounds":
            lines += [
                f"    for a{k} in range({rounds}):",
                f"        for b{k} in range({each}):",
                f"            readout(r{k}, square({length}, 0.05))",
                f"            wait(r{k}, {40 - length})",
                f"        wait(r{k}, 20)",
            ]
        elif shape == "once":
            lines += [
                f"    for a{k} in range({rounds}):",
                f"        readout(r{k}, square({length}, 0.05))",
                f"        wait(r{k}, {period - length})",
            ]
        else:
            lines += [
                f"    for a{k} in range({rounds * each}):",
                f"        readout(r{k}, square({length}, 0.05))",
                f"        wait(r{k}, {40 - length})",
            ]
    lines.append("    wait(r1, 4)")
    return "\n".join(lines) + "\n"


_IN_STEP_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _IN_STEP_SEEDS)
def test_generated_loops_in_step_are_checked_alike_by_every_form_of_the_check(monkeypatch, seed):
    rng = random.Random(7000 + seed)
    source = _in_step(rng, rng.choice([4, 70, 90]), rng.choice([3, 5, 70]))
    found: dict[str, Any] = {"pulse": pulse}
    exec(source, found)
    lowered = pulse.compile(
        found["generated"],
        quantum_system=QPU,
        schedule=rng.choice(["asap", "alap"]),
        unroll_threshold=1,
    ).lower(*QPU.qudits)
    for recovery in (0, 4, 12, 40):
        limits = Controller(detectors={1: 0, 2: 0, 3: 0}, detector_recovery_cycles=recovery)
        _agree(monkeypatch, lowered, limits)


@pytest.mark.level3
def test_generated_loops_in_step_are_checked_alike_by_every_form_of_the_check_at_every_seed():
    _seeds.every_seed(
        test_generated_loops_in_step_are_checked_alike_by_every_form_of_the_check,
        range(60),
        keep="_IN_STEP_SEEDS",
        monkeypatch=True,
    )


@pytest.mark.parametrize("synced", [False, True])
@pytest.mark.parametrize("trips", [1_000_000, 3_000_000])
def test_a_long_readout_before_a_loop_lists_the_iterations_it_holds_without_playing_them(
    synced, trips
):
    # 48,000,000 cycles of readout hold the detector through 1,200,000
    # iterations of 40 cycles: they are counted, not played.
    @pulse.kernel
    def beside(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(48_000_000, 0.05))
        for _ in range(trips):
            readout(r2, square(20, 0.05))
            wait(r2, 20)

    @pulse.kernel
    def after(q0, q1, q2, q3):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        readout(r1, square(40, 0.05))
        sync(r1, r2)
        for _ in range(trips):
            readout(r2, square(20, 0.05))
            wait(r2, 20)

    if synced:
        # The recovery outlasts the loop; so does that of each iteration.
        limits = Controller(detectors={1: 0, 2: 0}, detector_recovery_cycles=10**9)
        lowered = pulse.compile(
            after, quantum_system=QPU, schedule="asap", unroll_threshold=1
        ).lower(*QPU.qudits)
        found = check(lowered, limits)
        assert len(found) == trips
        assert found[0].endswith("free at 1000000040 (the readout of qudit 1 at 0)")
        assert found[1].endswith(
            "at 80 starts before the detector is free at 1000000060 (the readout of qudit 2 at 40)"
        )
        return
    limits = Controller(detectors={1: 0, 2: 0}, detector_recovery_cycles=16)
    lowered = pulse.compile(beside, quantum_system=QPU, schedule="asap", unroll_threshold=1).lower(
        *QPU.qudits
    )
    found = check(lowered, limits)
    held = min(trips, 1_200_001)
    assert len(found) == held
    assert found[0] == (
        "detector 0: the readout of qudit 2 at 0 starts before the detector is free at 48000016 "
        "(the readout of qudit 1 at 0)"
    )
    assert found[held - 1] == (
        f"detector 0: the readout of qudit 2 at {40 * (held - 1)} starts before the detector is "
        "free at 48000016 (the readout of qudit 1 at 0)"
    )


# ── Loops whose iterations are not all alike ─────────────────────────────────

NESTED_UNDER_ALAP = """
@pulse.kernel
def kernel(q0, q1, q2, q3):
    r0, r1 = get_readout_line(q0), get_readout_line(q1)
    r2, r3 = get_readout_line(q2), get_readout_line(q3)
    for i1 in range(30):
        for i2 in range(11):
            sync(r0, r1, r2, r3)
            wait(r1, 8)
            if readout(r0, square(16, 0.05)):
                readout(r3, square(36, 0.05))
            sync(r0, r1, r2, r3)
            wait(r0, 24)
        for i3 in range(3):
            readout(r0, square(96, 0.05))
            sync(r0, r1, r2, r3)
            wait(r0, 20)
        sync(r0, r1, r2, r3)
        wait(r0, 4)
"""


def test_a_loop_walked_in_full_in_the_last_iteration_around_it_is_not_taken_for_its_twin(
    monkeypatch,
):
    # The native check samples the loop of 11 in the outer loop's first two
    # iterations and walks every iteration of it in the last: the records
    # of that last iteration are not those of iteration 1 a number of
    # periods on. The loops' periods are told from iterations 0 and 1, and
    # the readouts of qudit 3, 76 cycles apart, never meet.
    found: dict[str, Any] = {"pulse": pulse}
    exec(NESTED_UNDER_ALAP, found)
    limits = Controller(detectors={1: 0, 2: 0, 3: 0})
    lowered = pulse.compile(
        found["kernel"], quantum_system=QPU, schedule="alap", unroll_threshold=1
    ).lower(*QPU.qudits)
    assert _native(lowered, limits) == []
    assert _agree(monkeypatch, lowered, limits) == []


ARMS_UNDER_ALAP = """
@pulse.kernel
def sub(ra, rb):
    readout(ra, square(16, 0.05))
    if readout(rb, square(16, 0.05)):
        readout(ra, square(64, 0.05))

@pulse.kernel
def kernel(q0, q1, q2, q3):
    r0, r1 = get_readout_line(q0), get_readout_line(q1)
    r2, r3 = get_readout_line(q2), get_readout_line(q3)
    sub(r1, r3)
    if readout(r2, square(16, 0.05)):
        for i0 in range(30):
            wait(r2, 100)
            sync(r0, r1, r2, r3)
            wait(r0, 20)
    else:
        wait(r1, 44)
        for i1 in range(100):
            readout(r3, square(16, 0.05))
            sync(r0, r1, r2, r3)
            wait(r0, 8)
        if readout(r3, square(16, 0.05)):
            wait(r0, 68)
        else:
            readout(r3, square(112, 0.05))
            readout(r0, square(36, 0.05))
    if readout(r3, square(16, 0.05)):
        wait(r3, 80)
        m2 = readout(r0, square(16, 0.05))
    if readout(r0, square(16, 0.05)):
        readout(r3, square(116, 0.05))
        if readout(r2, square(16, 0.05)):
            m3 = readout(r0, square(16, 0.05))
            readout(r1, square(104, 0.05))
            for i4 in range(100):
                if readout(r0, square(16, 0.05)):
                    readout(r3, square(24, 0.05))
                    wait(r1, 8)
                else:
                    wait(r1, 8)
                    sync(r0, r1, r2, r3)
                    readout(r3, square(68, 0.05))
                wait(r2, 68)
        else:
            wait(r1, 136)
            for i5 in range(3):
                for i6 in range(3):
                    wait(r3, 40)
                    readout(r2, square(116, 0.05))
                    readout(r3, square(48, 0.05))
                readout(r1, square(44, 0.05))
                if readout(r1, square(16, 0.05)):
                    readout(r0, square(8, 0.05))
                    readout(r1, square(76, 0.05))
    else:
        readout(r0, square(56, 0.05))
    for i7 in range(100):
        readout(r1, square(44, 0.05))
    readout(r1, square(104, 0.05))
    wait(r0, 96)
"""


def test_a_loop_cut_twice_near_its_end_has_each_copy_once(monkeypatch):
    # Under alap one arm's readout in the loop of 100 starts a whole period
    # after the iteration's first readout, with the next iteration. The
    # other arm of the branch around the loop holds a nest of 3 by 3 whose
    # readouts start in the loop's last iterations: each cuts the loop, and
    # the copy before the first copy that a cut has left is not opened
    # again.
    found: dict[str, Any] = {"pulse": pulse}
    exec(ARMS_UNDER_ALAP, found)
    lowered = pulse.compile(
        found["kernel"], quantum_system=QPU, schedule="alap", unroll_threshold=1
    ).lower(*QPU.qudits)
    for limits in (
        Controller(detectors={0: 0, 1: 0, 2: 0, 3: 0}),
        Controller(detectors={0: 0, 1: 0, 2: 0, 3: 0}, detector_recovery_cycles=8),
    ):
        assert _agree(monkeypatch, lowered, limits)


# ── Generated programs ───────────────────────────────────────────────────────


def _source(rng: random.Random, trips: tuple[int, ...]) -> str:
    """A kernel of readouts, waits, measured branches and loops on four
    readout lines, as source."""
    names = iter(range(1000))
    lines = [
        "@pulse.kernel",
        "def generated(q0, q1, q2, q3):",
        "    r0, r1 = get_readout_line(q0), get_readout_line(q1)",
        "    r2, r3 = get_readout_line(q2), get_readout_line(q3)",
    ]

    def block(indent: str, depth: int, loops: int, size: int, on: tuple[int, ...]) -> None:
        for _ in range(size):
            kind = rng.choice(["readout"] * 4 + ["wait"] * 3 + ["sync", "if", "if", "loop"])
            line = rng.choice(on)
            if kind == "readout":
                lines.append(f"{indent}readout(r{line}, square({4 * rng.randrange(2, 30)}, 0.05))")
            elif kind == "wait":
                lines.append(f"{indent}wait(r{line}, {4 * rng.randrange(1, 40)})")
            elif kind == "sync" and len(on) > 1:
                lines.append(f"{indent}sync({', '.join(f'r{k}' for k in on)})")
            elif kind == "if" and depth < 3:
                lines.append(f"{indent}if readout(r0, square(16, 0.05)):")
                block(indent + "    ", depth + 1, loops, rng.randrange(1, 4), on)
                if rng.random() < 0.8:
                    lines.append(f"{indent}else:")
                    block(indent + "    ", depth + 1, loops, rng.randrange(1, 4), on)
            elif kind == "loop" and loops < 2:
                # A loop in a loop is short, so that the unrolled program is small.
                count = rng.choice(trips if not loops else (2, min(3, trips[0])))
                lines.append(f"{indent}for i{next(names)} in range({count}):")
                # Half the loops read some of the lines only: the others run
                # beside the loop's iterations.
                some = on
                if len(on) > 1 and rng.random() < 0.5:
                    some = tuple(sorted(rng.sample(on, rng.randrange(1, len(on)))))
                at = len(lines)
                block(indent + "    ", depth, loops + 1, rng.randrange(1, 4), some)
                # Its lines leave an iteration at one time, so it repeats.
                synced = [f"r{k}" for k in some]
                if any("readout(r0" in text for text in lines[at:]):
                    synced.insert(0, "r0")
                if len(synced) > 1:
                    lines.append(f"{indent}    sync({', '.join(synced)})")
                lines.append(f"{indent}    wait(r{some[0]}, {4 * rng.randrange(0, 8)})")
            else:
                lines.append(f"{indent}wait(r{line}, 8)")

    block("    ", 0, 0, rng.randrange(3, 8), (1, 2, 3))
    return "\n".join(lines) + "\n"


def _generated(seed: int, trips: tuple[int, ...]) -> tuple[Any, str]:
    source = _source(random.Random(seed), trips)
    found: dict[str, Any] = {"pulse": pulse}
    exec(source, found)
    return found["generated"], source


LIMITS = [
    Controller(detectors={1: 0, 2: 0, 3: 0}, detector_recovery_cycles=16),
    Controller(detectors={1: 0, 2: 0, 3: 0}),
    Controller(detectors={1: 0, 2: 1, 3: 0}, detector_recovery_cycles=40),
    # A controller that counts every other cycle of the program's clock.
    Controller(clock_ghz=1.0, detectors={1: 0, 2: 0, 3: 0}, detector_recovery_cycles=8),
    # The readouts the branches measure hold the detector too.
    Controller(detectors={0: 0, 1: 0, 2: 0, 3: 0}, detector_recovery_cycles=4),
]


_PROGRAM_SEEDS = list(range(20))


@pytest.mark.parametrize("seed", _PROGRAM_SEEDS)
def test_generated_programs_are_checked_alike_by_every_form_of_the_check(monkeypatch, seed):
    rng = random.Random(1000 + seed)
    # Short loops are walked; long ones are sampled natively and summarized.
    trips = rng.choice([(2,), (3, 5, 70), (70, 120)])
    kernel, source = _generated(seed, trips)
    schedule = rng.choice(SCHEDULES)
    threshold = rng.choice([1, 1000])
    lowered = pulse.compile(
        kernel, quantum_system=QPU, schedule=schedule, unroll_threshold=threshold
    ).lower(*QPU.qudits)
    for limits in LIMITS:
        _agree(monkeypatch, lowered, limits, trips == (2,))


@pytest.mark.level3
def test_generated_programs_are_checked_alike_by_every_form_of_the_check_at_every_seed():
    _seeds.every_seed(
        test_generated_programs_are_checked_alike_by_every_form_of_the_check,
        range(60),
        keep="_PROGRAM_SEEDS",
        monkeypatch=True,
    )


def test_generated_programs_have_violations_and_fits():
    # The generator reaches both outcomes, with conditions and with loops.
    refused = fits = 0
    for seed in range(60):
        kernel, source = _generated(seed, (3, 5, 70))
        lowered = pulse.compile(kernel, quantum_system=QPU, unroll_threshold=1).lower(*QPU.qudits)
        if _searched(lowered, LIMITS[0]):
            refused += 1
        else:
            fits += 1
    assert refused >= 10 and fits >= 5


# ── Several controllers on clocks of their own ───────────────────────────────


def _two_boxes() -> ControlSystem:
    return ControlSystem(
        controllers=[
            Controller(
                clock_ghz=2.0,
                drive_lines=[0, 1],
                readout_lines=[0, 1],
                detectors={1: 0},
            ),
            Controller(
                clock_ghz=1.0,
                drive_lines=[2, 3],
                readout_lines=[2, 3],
                detectors={2: 0, 3: 0},
                detector_recovery_cycles=8,
            ),
        ]
    )


def _system_violations(kernel: Any, schedule: str, threshold: int) -> list[str]:
    qpu = _target(_two_boxes())
    try:
        pulse.compile(
            kernel, quantum_system=qpu, schedule=schedule, unroll_threshold=threshold
        ).lower(*qpu.qudits)
    except ControllerLimitError as error:
        return [v for v in error.violations if "detector " in v]
    return []


@pytest.mark.parametrize("trips", [4, 100])
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_each_controller_of_a_system_holds_its_own_detectors(monkeypatch, schedule, trips):
    @pulse.kernel
    def kernel(q0, q1, q2, q3):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        r2, r3 = get_readout_line(q2), get_readout_line(q3)
        for _ in range(trips):
            if readout(r0, square(40, 0.05)):
                readout(r2, square(100, 0.05))
            else:
                readout(r1, square(8, 0.05))
                wait(r1, 92)
            wait(r3, 72)
            readout(r3, square(20, 0.05))
            sync(r0, r1, r2, r3)
            wait(r0, 16)
            wait(r3, 16)

    # Qudits 2 and 3 share the second controller's detector; qudit 1's
    # short readout is on the first controller's and frees nothing there.
    rolled = _system_violations(kernel, schedule, 1)
    assert len(rolled) == trips and all("readout of qudit 3" in v for v in rolled)
    assert _system_violations(kernel, schedule, 1000) == rolled
    walk = controller._walk

    def played(*args: Any, summary: Any = None, **kwargs: Any) -> Any:
        return walk(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_walk", played)
        assert _system_violations(kernel, schedule, 1) == rolled
