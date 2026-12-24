# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Acquisition windows hold the detector of their qudit.

The windows of a probe (``pulse.acquire``) are one acquisition on the
detector ``Controller.detectors`` gives its qudit: it is held from the
first window's start to the last window's end, gaps included, and
``detector_recovery_cycles`` follows the last window. The probe pulse
itself holds nothing. A window or readout that starts while another holds the same
detector is refused with both named, by the native check, by the walk of
every iteration and by the walk of one copy of a rolled loop alike.
``ScheduledKernel.detail()`` names each window's detector, so a backend
reads line, start, length, detector and outcome from one record.
"""

from __future__ import annotations

from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, controller
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.quantum_systems import PhysicalQudit

QUDITS = 3
# Both qudits on detector 0, or each on its own.
SHARED = Controller(detectors={0: 0, 1: 0}, detector_recovery_cycles=16)
APART = Controller(detectors={0: 0, 1: 1}, detector_recovery_cycles=16)


def _target(system: ControlSystem | None = None) -> Any:
    qudits = {
        k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6)
        for k in range(QUDITS)
    }
    if system is None:
        return pulse.quantum_system(name="three", qudits=qudits)
    return pulse.quantum_system(name="three", qudits=qudits, control_system=system)


QPU = _target()


def _kernel(offset: int, *, rounds: int = 0, readout_first: bool = False) -> Any:
    """Probes of 100 cycles on both readout lines at once: qudit 0's window
    of 30 cycles 10 cycles in (or, with *readout_first*, a readout of 40
    cycles in its place), qudit 1's window of 30 cycles *offset* cycles in;
    in a loop of *rounds* rounds when *rounds* is not 0. With a recovery of
    16 cycles, qudit 0 frees a shared detector 56 cycles in."""

    @pulse.kernel
    def windows(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        if readout_first:
            readout(r0, square(40, 0.05))
        else:
            first = probe(r0, square(100, 0.05))
            acquire(
                first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
        second = probe(r1, square(100, 0.05))
        acquire(
            second, offset, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )

    @pulse.kernel
    def rounds_of_windows(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(rounds):
            first = probe(r0, square(100, 0.05))
            acquire(
                first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
            second = probe(r1, square(100, 0.05))
            acquire(
                second,
                offset,
                (square(30, 1.0), square(30, 0.0)),
                ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
            )

    return rounds_of_windows if rounds else windows


def _lowered(kernel: Any, qpu: Any = QPU) -> Any:
    return pulse.compile(kernel, quantum_system=qpu, schedule="asap", unroll_threshold=1).lower(
        *qpu.qudits
    )


def _detector(found: Any) -> list[str]:
    return [v for v in found if v.startswith("detector ")]


def _walked(
    monkeypatch: pytest.MonkeyPatch, lowered: Any, limits: Controller, every: bool
) -> list[str]:
    """The detector violations ``check`` lists from its walk; with *every*,
    with every iteration of every loop played."""
    walk = controller._walk

    def played(*args: Any, summary: Any = None, **kwargs: Any) -> Any:
        return walk(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_found_natively", lambda *args, **kwargs: True)
        if every:
            patch.setattr(controller, "_walk", played)
        return _detector(check(lowered, limits))


def _agree(monkeypatch: pytest.MonkeyPatch, kernel: Any, limits: Controller) -> list[str]:
    """The detector violations of *kernel* on *limits*, the same from the
    native check, both walks and the check at compile time."""
    lowered = _lowered(kernel)
    found = _walked(monkeypatch, lowered, limits, True)
    assert _walked(monkeypatch, lowered, limits, False) == found
    assert _detector(check(lowered, limits)) == found
    assert bool(_detector(controller._native_check(lowered, limits))) == bool(found)
    qpu = _target(ControlSystem(controllers=[limits]))
    if found:
        with pytest.raises(ControllerLimitError) as error:
            _lowered(kernel, qpu)
        assert _detector(error.value.violations) == found
        assert {e["limit"] for e in error.value.exceeded} == {"detector_recovery_cycles"}
    else:
        _lowered(kernel, qpu)
    return found


@pytest.mark.level0
def test_a_window_that_starts_while_another_holds_the_detector_is_refused(monkeypatch):
    # Qudit 0's window holds detector 0 over cycles 10 to 40, and 16 more.
    assert _agree(monkeypatch, _kernel(50), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]
    # The native check names it alike.
    assert _detector(controller._native_check(_lowered(_kernel(50)), SHARED)) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]


@pytest.mark.level0
def test_the_windows_hold_the_detector_and_the_probes_do_not(monkeypatch):
    # The probes play at once, over cycles 0 to 100; the windows meet no
    # earlier lease, so one detector records both.
    assert _agree(monkeypatch, _kernel(56), SHARED) == []
    program = _lowered(_kernel(56), _target(ControlSystem(controllers=[SHARED])))
    windows = program.detail().acquisitions
    assert [
        (w.probe.qudit, w.window_start_cycles, w.window_cycles, w.detector) for w in windows
    ] == [
        (0, 10, 30, 0),
        (1, 56, 30, 0),
    ]
    assert [w.index for w in windows] == [0, 1]


@pytest.mark.level0
def test_a_detector_per_qudit_records_windows_at_once(monkeypatch):
    assert _agree(monkeypatch, _kernel(50), APART) == []
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[APART])))
    assert [w.detector for w in program.detail().acquisitions] == [0, 1]


def test_a_window_is_held_against_a_readout_on_its_detector(monkeypatch):
    assert _agree(monkeypatch, _kernel(50, readout_first=True), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the readout of qudit 0 at 0)"
    ]
    assert _agree(monkeypatch, _kernel(56, readout_first=True), SHARED) == []


def test_a_window_has_no_detector_on_a_controller_that_states_none_for_its_qudit():
    lone = Controller(detectors={1: 3})
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[lone])))
    assert [w.detector for w in program.detail().acquisitions] == [None, 3]
    assert [w.detector for w in _lowered(_kernel(50)).detail().acquisitions] == [None, None]


def _message(start: int) -> str:
    """The violation of the windows of a round that starts at *start*."""
    return (
        f"detector 0: the acquisition window of qudit 1 at {start + 50} starts before the "
        f"detector is free at {start + 56} (the acquisition window of qudit 0 at {start + 10})"
    )


@pytest.mark.parametrize("offset", [50, 56])
def test_windows_in_a_rolled_loop_are_held_round_by_round(monkeypatch, offset):
    kernel = _kernel(offset, rounds=3)
    starts = sorted(
        {w.probe.start_cycles for w in _lowered(kernel).detail().acquisitions if w.probe.qudit == 0}
    )
    assert len(starts) == 3
    found = _agree(monkeypatch, kernel, SHARED)
    assert found == ([_message(start) for start in starts] if offset < 56 else [])


@pytest.mark.parametrize("offset", [50, 56])
def test_windows_in_a_loop_of_a_million_rounds_are_counted_without_playing_it(offset):
    lowered = _lowered(_kernel(offset, rounds=1_000_000))
    found = check(lowered, SHARED)
    assert bool(_detector(controller._native_check(lowered, SHARED))) == (offset < 56)
    assert len(found) == (1_000_000 if offset < 56 else 0)
    if offset < 56:
        period = 100
        assert found[0] == _message(0)
        assert found[999_999] == _message(999_999 * period)


# ── Several windows of one probe ─────────────────────────────────────────────


def _two_windows(second: int, other: int) -> Any:
    """Qudit 0's probe with windows of 30 cycles 10 and *second* cycles in,
    and qudit 1's window of 30 cycles *other* cycles into a probe beside it."""

    @pulse.kernel
    def several(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        first = probe(r0, square(100, 0.05))
        acquire(first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
        acquire(
            first, second, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )
        beside = probe(r1, square(100, 0.05))
        acquire(
            beside, other, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )

    return several


@pytest.mark.level0
def test_a_probes_windows_are_one_acquisition_held_across_their_gap(monkeypatch):
    # Windows over 10 to 40 and 70 to 100: the detector is held from 10 to
    # 100, then 16 cycles of recovery; a window in the gap is refused.
    assert _agree(monkeypatch, _two_windows(70, 50), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 116 (the acquisition windows of qudit 0 at 10)"
    ]
    assert _agree(monkeypatch, _two_windows(70, 116), SHARED) == []


def test_overlapping_windows_of_one_probe_do_not_hold_each_other_off(monkeypatch):
    # Windows over 10 to 40 and 20 to 50: one acquisition, held to 50.
    assert _agree(monkeypatch, _two_windows(20, 66), SHARED) == []
    assert _agree(monkeypatch, _two_windows(20, 60), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 60 starts before the detector is "
        "free at 66 (the acquisition windows of qudit 0 at 10)"
    ]


# ── Branches and loops ───────────────────────────────────────────────────────


@pulse.kernel
def _window_in_an_arm(q0, q1, q2):
    """A window of qudit 0 in one arm of an if on qudit 2's readout, a
    readout of qudit 1 at the same time in the other."""
    r0, r1, r2 = get_readout_line(q0), get_readout_line(q1), get_readout_line(q2)
    if readout(r2, square(40, 0.05)):
        held = probe(r0, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
    else:
        readout(r1, square(40, 0.05))


def test_a_window_in_one_arm_is_not_held_against_a_readout_in_the_other(monkeypatch):
    assert _agree(monkeypatch, _window_in_an_arm, SHARED) == []


def _stated(offset: int) -> Any:
    """Rounds of 150 cycles (``pulse.round_period``): qudit 0's window of
    30 cycles 120 cycles in, past its probe, and qudit 1's window of 30
    cycles *offset* cycles in."""

    @pulse.kernel
    def stated(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(4):
            pulse.round_period(150)
            late = probe(r0, square(100, 0.05))
            acquire(
                late, 120, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
            early = probe(r1, square(100, 0.05))
            acquire(
                early,
                offset,
                (square(30, 1.0), square(30, 0.0)),
                ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
            )

    return stated


@pytest.mark.parametrize("offset", [10, 16])
def test_a_window_is_held_into_the_next_round_of_a_loop_that_states_its_period(monkeypatch, offset):
    # Qudit 0's window of round k frees the detector at 150 k + 166; qudit
    # 1's window of round k + 1 starts at 150 (k + 1) + offset.
    starts = sorted(
        {
            w.probe.start_cycles
            for w in _lowered(_stated(offset)).detail().acquisitions
            if w.probe.qudit == 1
        }
    )
    assert [b - a for a, b in zip(starts, starts[1:], strict=False)] == [150, 150, 150]
    expected = [
        f"detector 0: the acquisition window of qudit 1 at {start + offset} starts before the "
        f"detector is free at {start + 16} (the acquisition window of qudit 0 at "
        f"{start - 30})"
        for start in starts[1:]
    ]
    assert _agree(monkeypatch, _stated(offset), SHARED) == (expected if offset < 16 else [])


# ── Windows placed by values ────────────────────────────────────────────────

PROBED = (
    "!pulse.readout_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.readout_line, !pulse.tone, !pulse.probe"
)
LINES = "!pulse.readout_line, !pulse.tone"
LEVELS = "levels(%z, %z, %thr, %one, %z, %z)\n        : i64 -> !pulse.measurement"


def _placed_by_values(offset: str, length: str, other: int, also_at: str | None = None) -> str:
    """Qudit 0's window at *offset* for *length* cycles (MLIR values, of
    the constants and the values ``x`` and ``y``; ``"samples"``: weights
    of 30 samples), and qudit 1's window of 30 cycles *other* cycles into a
    probe beside it. With *also_at*, qudit 0's probe has a second window
    of 30 cycles there."""
    weights = (
        f"pulse.custom_samples [{', '.join(['1.0'] * 30)}] : !pulse.waveform"
        if length == "samples"
        else f"pulse.square {length}, %one, %z : i64, f64, f64 -> !pulse.waveform"
    )
    second = "" if also_at is None else f"\n    %m2 = pulse.acquire %p, {also_at}, %wt, {LEVELS}"
    return f"""module attributes {{pulse.param_names = ["thr", "x", "y"]}} {{
  func.func @main(%thr: f64, %x: f64, %y: f64, %q0: !pulse.qudit, %q1: !pulse.qudit,
      %q2: !pulse.qudit) {{
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({LINES})
    %s, %st = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({LINES})
    %n = arith.constant 100 : i64
    %c30 = arith.constant 30 : i64
    %c90 = arith.constant 90 : i64
    %c10 = arith.constant 10 : i64
    %other = arith.constant {other} : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %xi = arith.fptosi %x : f64 to i64
    %yi = arith.fptosi %y : f64 to i64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c30, %one, %z : i64, f64, f64 -> !pulse.waveform
    %wl = {weights}
    %r1, %rt1, %p = pulse.probe %r, %w, %rt : {PROBED}
    %m = pulse.acquire %p, {offset}, %wl, {LEVELS}{second}
    %s1, %st1, %p1 = pulse.probe %s, %w, %st : {PROBED}
    %m1 = pulse.acquire %p1, %other, %wt, {LEVELS}
    return
  }}
}}"""


def _load(text: str, qpu: Any, **values: float) -> Any:
    return pulse.load(
        text,
        entry="main",
        qudits=list(qpu.qudits),
        values={"thr": 0.002, **values},
        schedule="asap",
    )


@pytest.mark.parametrize(
    ("offset", "length", "x", "y", "window"),
    [
        # An offset of the value x = 110: qudit 0's window spans 110 to 140.
        ("%xi", "%c30", 110.0, 0.0, (110, 140)),
        # A length of the value y = 30 at offset 90: it spans 90 to 120.
        ("%c90", "%yi", 0.0, 30.0, (90, 120)),
        # Weights of 30 samples at the offset x = 110.
        ("%xi", "samples", 110.0, 0.0, (110, 140)),
        # At x = 90 the window ends at 120, past its probe's end at 100.
        ("%xi", "%c30", 90.0, 0.0, (90, 120)),
    ],
)
def test_a_window_placed_by_values_is_checked_at_its_place_once_they_are_bound(
    monkeypatch, offset, length, x, y, window
):
    # Qudit 1's window starts at 120, before the detector is free at the end
    # of qudit 0's and 16 cycles.
    lowered = _load(_placed_by_values(offset, length, 120), QPU, x=x, y=y)
    (first, _) = lowered.detail().acquisitions
    assert (first.window_start_cycles, first.window_cycles) == (window[0], 30)
    refused = [
        "detector 0: the acquisition window of qudit 1 at 120 starts before the detector is "
        f"free at {window[1] + 16} (the acquisition window of qudit 0 at {window[0]})"
    ]
    assert _walked(monkeypatch, lowered, SHARED, True) == refused
    assert _detector(check(lowered, SHARED)) == refused
    assert _detector(controller._native_check(lowered, SHARED)) == refused
    with pytest.raises(ControllerLimitError) as error:
        _load(
            _placed_by_values(offset, length, 120),
            _target(ControlSystem(controllers=[SHARED])),
            x=x,
            y=y,
        )
    assert _detector(error.value.violations) == refused
    # Past the recovery, it is accepted.
    _load(
        _placed_by_values(offset, length, window[1] + 16),
        _target(ControlSystem(controllers=[SHARED])),
        x=x,
        y=y,
    )


def test_a_probe_with_a_window_placed_by_values_holds_from_its_first_window(monkeypatch):
    # Qudit 0's windows at 10 and, x = 110 placing it, at 110: they hold the
    # detector from 10 to 140, and qudit 1's window at 120 meets them.
    text = _placed_by_values("%xi", "%c30", 120, also_at="%c10")
    lowered = _load(text, QPU, x=110.0, y=0.0)
    refused = [
        "detector 0: the acquisition window of qudit 1 at 120 starts before the detector is "
        "free at 156 (the acquisition windows of qudit 0 at 10)"
    ]
    assert _walked(monkeypatch, lowered, SHARED, True) == refused
    assert _detector(controller._native_check(lowered, SHARED)) == refused
    with pytest.raises(ControllerLimitError) as error:
        _load(text, _target(ControlSystem(controllers=[SHARED])), x=110.0, y=0.0)
    assert _detector(error.value.violations) == refused


def test_the_program_tree_places_a_window_as_detail_does():
    from cudaq_pulse.backends import _program_tree

    class Backend:
        coupling_lines = False

    lowered = _load(_placed_by_values("%xi", "%c30", 300, also_at="%c10"), QPU, x=110.0, y=0.0)
    placed = sorted(
        (w.window_start_cycles, w.window_cycles)
        for w in lowered.detail().acquisitions
        if w.probe.qudit == 0
    )
    assert placed == [(10, 30), (110, 30)]
    nodes = _program_tree(Backend(), lowered)[1]
    windows = {tuple(n[4:6]) for n in nodes if n[0] == "acquire" and n[2] == 0}
    assert windows == set(placed)


def test_a_rebind_moves_a_window_into_and_out_of_a_detector_s_hold():
    # Qudit 1's window spans 120 to 150 and frees the detector at 166.
    qpu = _target(ControlSystem(controllers=[SHARED]))
    program = _load(_placed_by_values("%xi", "%c30", 120), qpu, x=200.0, y=0.0)
    with pytest.raises(ControllerLimitError) as error:
        program.rebind({"x": 110.0})
    assert _detector(error.value.violations) == [
        "detector 0: the acquisition window of qudit 1 at 120 starts before the detector is "
        "free at 156 (the acquisition window of qudit 0 at 110)"
    ]
    moved = program.rebind({"x": 170.0})
    assert moved.detail().acquisitions[0].window_start_cycles == 170


@pytest.mark.parametrize("limits", [Controller(), SHARED])
def test_a_window_placed_by_values_before_the_first_cycle_is_refused(limits):
    # The scheduler places a probe for the offsets that are constants; x =
    # -20 puts qudit 0's window 20 cycles before its probe at 0.
    early = (
        "the acquisition window of qudit 0 at -20 starts before the program's first cycle: "
        "its probe starts at 0 and the offset is -20"
    )
    text = _placed_by_values("%xi", "%c30", 300)
    lowered = _load(text, QPU, x=-20.0, y=0.0)
    assert early in controller._native_check(lowered, limits)
    assert early in check(lowered, limits)
    with pytest.raises(ControllerLimitError) as error:
        _load(text, _target(ControlSystem(controllers=[limits])), x=-20.0, y=0.0)
    assert early in error.value.violations
    _load(text, _target(ControlSystem(controllers=[limits])), x=0.0, y=0.0)


READ = (
    "!pulse.readout_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.readout_line, !pulse.tone, !pulse.measurement"
)


def _placed_by_an_outcome(offset: str, length: str) -> str:
    """Qudit 0's window with an offset or a length (``%chosen``) that qudit
    2's readout chooses: the program knows it only when it runs."""
    return f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {{
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({LINES})
    %u, %ut = pulse.get_readout_line %q2 : (!pulse.qudit) -> ({LINES})
    %n = arith.constant 100 : i64
    %c30 = arith.constant 30 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %u1, %ut1, %m2 = pulse.readout %u, %w, %ut, iq : {READ}
    %set = pulse.is_set %m2 : !pulse.measurement -> i1
    %chosen = arith.select %set, %c10, %c20 : i64
    %wt = pulse.square {length}, %one, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt : {PROBED}
    %m = pulse.acquire %p, {offset}, %wt, {LEVELS}
    return
  }}
}}"""


@pytest.mark.parametrize(("offset", "length"), [("%chosen", "%c30"), ("%c10", "%chosen")])
def test_a_window_placed_when_the_program_runs_is_refused_on_a_detector(
    monkeypatch, offset, length
):
    text = _placed_by_an_outcome(offset, length)
    with pytest.raises(ControllerLimitError) as error:
        _load(text, _target(ControlSystem(controllers=[SHARED])))
    (refused,) = _detector(error.value.violations)
    assert refused.startswith("detector 0: the acquisition window of qudit 0 anchored at ")
    assert refused.endswith(controller._UNKNOWN_WINDOW)
    lowered = _load(text, QPU)
    assert _walked(monkeypatch, lowered, SHARED, True) == [refused]
    assert _walked(monkeypatch, lowered, SHARED, False) == [refused]
    assert _detector(controller._native_check(lowered, SHARED)) == [refused]
    assert _detector(check(lowered, SHARED)) == [refused]
    # Without a detector for qudit 0 it is accepted.
    _load(text, _target(ControlSystem(controllers=[Controller()])))


# ── Control systems ──────────────────────────────────────────────────────────


def test_each_controller_holds_the_detectors_of_its_own_probes(monkeypatch):
    # Qudit 0's line on controller 0, which states a detector for qudit 1
    # too; qudit 1's on controller 1. Windows over 10 to 40 and 50 to 80
    # would meet on one detector, but controller 0 records only qudit 0's.
    first = Controller(
        drive_lines=[0], readout_lines=[0], detectors={0: 0, 1: 0}, detector_recovery_cycles=16
    )
    second = Controller(
        drive_lines=[1, 2], readout_lines=[1, 2], detectors={1: 7}, detector_recovery_cycles=16
    )
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[first, second])))
    mine = [
        [
            (w.probe.qudit, w.window_start_cycles, w.detector)
            for w in program.detail(controller=c).acquisitions
        ]
        for c in (0, 1)
    ]
    assert mine == [[(0, 10, 0)], [(1, 50, 7)]]


def test_a_detector_follows_the_qudit_each_call_binds():
    @pulse.kernel
    def bound(q: pulse.Qudit):
        line = get_readout_line(q)
        held = probe(line, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))

    qpu = _target(ControlSystem(controllers=[Controller(detectors={0: 4, 1: 5})]))
    compiled = pulse.compile(bound, quantum_system=qpu)
    assert [
        [(w.probe.qudit, w.detector) for w in compiled.lower(q).detail().acquisitions]
        for q in qpu.qudits
    ] == [[(0, 4)], [(1, 5)], [(2, None)]]


def test_windows_of_qudits_each_call_binds_are_checked_per_call():
    @pulse.kernel
    def bound(a: pulse.Qudit, b: pulse.Qudit):
        first, second = get_readout_line(a), get_readout_line(b)
        held = probe(first, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
        later = probe(second, square(100, 0.05))
        acquire(later, 50, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))

    qpu = _target(ControlSystem(controllers=[SHARED]))
    compiled = pulse.compile(bound, quantum_system=qpu, schedule="asap")
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(qpu.qudits[0], qpu.qudits[1])
    assert _detector(error.value.violations) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]
    # Qudit 2 has no detector.
    assert compiled.lower(qpu.qudits[0], qpu.qudits[2]) is not None


def _two_controllers(detectors: bool = True) -> Any:
    """Qudit 0's lines on controller 0, which states a detector for qudit 1
    too; qudit 1's and 2's on controller 1. A program clock in common lines
    their pulses up, so a check may take a rolled loop's first copy for all."""
    first = Controller(
        drive_lines=[0],
        readout_lines=[0],
        detectors={0: 0, 1: 0} if detectors else {},
        detector_recovery_cycles=16,
    )
    second = Controller(
        drive_lines=[1, 2],
        readout_lines=[1, 2],
        detectors={1: 7} if detectors else {},
        detector_recovery_cycles=16,
    )
    return _target(ControlSystem(controllers=[first, second], reference_clock_ghz=0.01))


def test_each_controller_holds_its_own_probes_through_a_rolled_loop(monkeypatch):
    from cudaq_pulse import _loops

    reached = []
    parts = _loops.parts

    def counted(*args: Any, **kwargs: Any) -> Any:
        reached.append(args[11:13])
        return parts(*args, **kwargs)

    monkeypatch.setattr(_loops, "parts", counted)
    program = _lowered(_kernel(50, rounds=1000), _two_controllers())
    # The check took the loop's first copy, for each controller of the system.
    assert [index for _, index in reached] == [0, 1]
    assert all(isinstance(whole, _loops.Shared) for whole, _ in reached)
    assert {w.detector for w in program.detail(controller=1).acquisitions} == {7}


def test_a_probe_needs_a_controller_that_reads_out():
    plays = Controller(supports=["play", "wait"])
    with pytest.raises(ControllerLimitError, match="needs 'readout'"):
        _lowered(_kernel(50), _target(ControlSystem(controllers=[plays])))


@pulse.kernel
def _probe_turned_by_an_outcome(q0, q1, q2):
    """A probe on qudit 0's line whose tone turns by qudit 2's readout."""
    r0, r2 = get_readout_line(q0), get_readout_line(q2)
    phase = 0.1
    if readout(r2, square(40, 0.05)):
        phase = 0.5
    shift_phase(r0.tone, phase)
    held = probe(r0, square(100, 0.05))
    acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))


def test_a_probe_on_a_tone_an_outcome_turns_needs_runtime_tone_updates():
    others = [c for c in pulse.Capability if c != pulse.Capability.RUNTIME_PHASE]
    lacking = _target(ControlSystem(controllers=[Controller(supports=others)]))
    with pytest.raises(ControllerLimitError, match="needs 'runtime_phase'"):
        _lowered(_probe_turned_by_an_outcome, lacking)
    _lowered(_probe_turned_by_an_outcome, _target(ControlSystem(controllers=[Controller()])))


def _branch_after_rounds(kind: str) -> Any:
    """Rounds of a readout of qudit 0 (controller 0), then, after the
    loop, a drive or a probe of qudit 1 (controller 1) if the last one is
    set: controller 1 takes the outcome of a copy after the first."""

    @pulse.kernel
    def after(q0, q1, q2):
        r0 = get_readout_line(q0)
        d1, r1 = get_drive_line(q1), get_readout_line(q1)
        m = readout(r0, square(40, 0.05))
        for _ in range(1000):
            m = readout(r0, square(40, 0.05))
        sync(r0, d1, r1)
        if m:
            if kind == "probe":
                held = probe(r1, square(100, 0.05))
                acquire(
                    held,
                    10,
                    (square(30, 1.0), square(30, 0.0)),
                    ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
                )
            else:
                drive(d1, square(20, 0.1))

    return after


@pytest.mark.parametrize("kind", ["drive", "probe"])
def test_a_probe_on_an_outcome_from_a_rolled_loop_is_forwarded_like_a_drive(monkeypatch, kind):
    # A branch the frontends write after a rolled loop tests the value the
    # loop carries out, which names no readout of it; the check is given the
    # branch on the readout of the loop's first copy here, which another
    # controller takes after the loop: then a later copy's readout would be
    # forwarded, and the check walks every copy instead of the first.
    from cudaq_pulse import _system

    summarized = _system.ControlSystem._summarized
    taken: list[Any] = []

    def tested(self: Any, lowered: Any, lines: Any, events: Any, repeats: Any, *rest: Any) -> Any:
        ((begin, end, *_),) = repeats
        (inside,) = [k for k in range(begin, end) if events[k]["kind"] == "readout"]
        (branch,) = [e for e in events if e["kind"] == kind and e["conditions"]]
        branch["conditions"] = [{**branch["conditions"][0], "readouts": [inside]}]
        taken.append(summarized(self, lowered, lines, events, repeats, *rest))
        return taken[-1]

    monkeypatch.setattr(_system.ControlSystem, "_summarized", tested)
    _lowered(_branch_after_rounds(kind), _two_controllers(detectors=False))
    assert taken and all(result is None for result in taken)


# ── Return delays: windows open at the input ─────────────────────────────────

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def _feed(returns: dict[int, float]) -> Controller:
    """Qudits 0 and 1 on one feedline whose return delays are *returns* (ns
    by qudit), both on detector 0 with a recovery of 16 cycles; qudit 2 on
    a line of its own."""
    from cudaq_pulse.controller import ReadoutLine

    feed = ReadoutLine([0, 1], max_concurrent_tones=2, return_delay_ns=returns)
    return Controller(
        drive_lines=[0, 1, 2],
        readout_lines=[feed, 2],
        detectors={0: 0, 1: 0},
        detector_recovery_cycles=16,
    )


def _on_feed(kernel: Any, limits: Controller, policy: str, threshold: int = 1) -> Any:
    """*kernel*'s windows (``detail()``) and its detector violations on a
    system of *limits* alone: () where it compiles."""
    qpu = _target(ControlSystem(controllers=[limits]))
    compiled = pulse.compile(
        kernel, quantum_system=qpu, schedule=policy, unroll_threshold=threshold
    )
    try:
        program = compiled.lower(*qpu.qudits)
    except ControllerLimitError as error:
        return None, _detector(error.violations)
    windows = [(w.probe.qudit, w.window_start_cycles) for w in program.detail().acquisitions]
    return windows, ()


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("returns", "offset", "found"),
    [
        # Qudit 0's window opens 30 cycles (15 ns) late: it holds the
        # detector over 40 to 70, and 16 more.
        ({0: 15.0}, 72, "qudit 1 at 72 starts before the detector is free at 86"),
        ({0: 15.0}, 90, None),
        # On one feedline each qudit keeps its own: qudit 1's opens 20 late.
        ({0: 15.0, 1: 10.0}, 72, None),
        # Without them, the window at 72 is clear of the one over 10 to 40.
        ({}, 72, None),
    ],
)
def test_a_window_holds_its_detector_from_where_its_qudits_return_delay_opens_it(
    monkeypatch, policy, returns, offset, found
):
    """Each qudit's return delay on its readout line moves where its windows
    hold the detector, as ``detail()`` places them. The native check is
    given them and agrees with the walks."""
    limits = _feed(returns)
    assert controller._checks_natively(limits, None)
    windows, violations = _on_feed(_kernel(offset), limits, policy)
    late = {q: round(ns * QPU.clock_ghz) for q, ns in returns.items()}
    if found is None:
        assert violations == ()
        assert windows == [(0, 10 + late.get(0, 0)), (1, offset + late.get(1, 0))]
    else:
        assert violations == [
            f"detector 0: the acquisition window of {found} (the acquisition window of "
            "qudit 0 at 40)"
        ]
    lowered = _lowered(_kernel(offset))
    walked = _walked(monkeypatch, lowered, limits, True)
    assert _walked(monkeypatch, lowered, limits, False) == walked
    assert walked == list(violations)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_window_opens_after_the_fine_delay_its_probes_output_adds(policy):
    """The probe leaves its output the line's fine delay after its start:
    a 2.3 ns line delay at 2 GHz moves the probe 4 cycles and adds 0.3 ns,
    so qudit 0's window opens 15.3 ns, 31 cycles, after its offset (30 with
    no fine delay), holds the detector to 87, and refuses qudit 1's at 86."""
    from cudaq_pulse.controller import ReadoutLine

    def feed(delay_ns: float) -> Controller:
        line = ReadoutLine([0, 1], delay_ns, max_concurrent_tones=2, return_delay_ns={0: 15.0})
        return Controller(
            drive_lines=[0, 1, 2],
            readout_lines=[line, 2],
            detectors={0: 0, 1: 0},
            detector_recovery_cycles=16,
            max_fine_delay_ns=1.0,
        )

    fine, whole = (_on_feed(_kernel(86), feed(ns), policy) for ns in (2.3, 2.0))
    assert whole[1] == ()
    first = next(start for qudit, start in whole[0] if qudit == 0)
    assert fine[1] == [
        f"detector 0: the acquisition window of qudit 1 at {first + 46} starts before the "
        f"detector is free at {first + 47} (the acquisition window of qudit 0 at {first + 1})"
    ]
    # detail() places it there too.
    placed, _ = _on_feed(_kernel(90), feed(2.3), policy)
    assert (0, first + 1) in placed


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_holds_return_delays_as_written_out(monkeypatch, policy):
    """Three rounds of 100 cycles: qudit 1's window, 10 cycles (5 ns) late,
    holds the detector over 100 to 130 of each round and 16 more, past the
    start of qudit 0's in the next, 30 cycles late at 140; 2 cycles (1 ns)
    late, it is free at 138. The loop kept and written out place and refuse
    alike."""
    limits = _feed({0: 15.0, 1: 5.0})
    kernel = _kernel(90, rounds=3)
    kept, written = (_on_feed(kernel, limits, policy, t) for t in (1, 1_000_000))
    assert kept == written
    assert kept[1] == [
        f"detector 0: the acquisition window of qudit 0 at {start + 40} starts before the "
        f"detector is free at {start + 46} (the acquisition window of qudit 1 at {start})"
        for start in (100, 200)
    ]
    free = _feed({0: 15.0, 1: 1.0})
    kept, written = (_on_feed(kernel, free, policy, t) for t in (1, 1_000_000))
    assert kept == written
    assert kept[0] == [(0, 40), (1, 92), (0, 140), (1, 192), (0, 240), (1, 292)]
    lowered = _lowered(kernel)
    assert _walked(monkeypatch, lowered, limits, True) == _walked(
        monkeypatch, lowered, limits, False
    )


def test_a_loop_of_a_million_rounds_holds_return_delays_without_playing_it():
    lowered = _lowered(_kernel(90, rounds=1_000_000))
    found = check(lowered, _feed({0: 15.0, 1: 5.0}))
    assert len(found) == 999_999
    assert found[999_998] == (
        f"detector 0: the acquisition window of qudit 0 at {99_999_940} starts before the "
        f"detector is free at {99_999_946} (the acquisition window of qudit 1 at "
        f"{99_999_900})"
    )
    assert check(lowered, _feed({0: 15.0, 1: 1.0})) == []


# ── A controller on another clock ────────────────────────────────────────────

W = ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))


def _on_clock(*controllers: Controller, reference: float | None = 0.01) -> Any:
    """The three qudits at a program clock of 2 GHz, on *controllers*, with
    a *reference* clock."""
    qudits = {
        k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6)
        for k in range(QUDITS)
    }
    system = ControlSystem(controllers=list(controllers), reference_clock_ghz=reference)
    return pulse.quantum_system(name="three", qudits=qudits, clock_ghz=2.0, control_system=system)


def _held_on(windows: Any, recovery: int) -> list[tuple[int, int]]:
    """The (qudit, start) of each window of *windows* (``Acquisition``s on
    one detector, one window per probe) that starts before the detector is
    free of the one before it."""
    found = []
    ordered = sorted(windows, key=lambda w: w.window_start_cycles)
    for previous, window in zip(ordered, ordered[1:], strict=False):
        free = previous.window_start_cycles + previous.window_cycles + recovery
        if window.window_start_cycles < free:
            found.append((window.probe.qudit, window.window_start_cycles))
    return found


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("offset", [60, 72, 81])
def test_windows_on_a_controller_of_half_the_program_clock_are_in_its_cycles(policy, offset):
    """A controller counting one cycle every two of the program's: each
    window's offset and length rounded up to its cycles, as its probe's
    start and length are, its weights' times too, and the detector held
    over those cycles. Qudit 0's window over program cycles 10 to 40 holds
    the detector over the controller's 5 to 20, and 16 more."""
    half = dict(detector_recovery_cycles=16, clock_ghz=1.0)
    free = _on_clock(Controller(**half))
    program = pulse.compile(_kernel(offset), quantum_system=free, schedule=policy)
    detail = program.lower(*free.qudits).detail()
    assert detail.clock_ghz == 1.0
    windows = detail.acquisitions
    for window, written in zip(windows, (10, offset), strict=True):
        assert window.probe.duration_cycles == 50
        assert window.probe.waveform["params"]["duration"] == 50.0
        assert window.offset_cycles == -(-written // 2)
        assert window.window_cycles == 15
        assert window.window_start_cycles == window.probe.start_cycles + window.offset_cycles
        assert window.weights["of"][0]["params"]["duration"] == 15.0
    held = _held_on(windows, 16)
    if policy in ("asap", "rcp"):
        # Both probes start at 0: qudit 1's window opens at 30, 36 or 41.
        assert held == ([(1, 30)] if offset == 60 else [])
    shared = _on_clock(Controller(detectors={0: 0, 1: 0}, **half))
    compiled = pulse.compile(_kernel(offset), quantum_system=shared, schedule=policy)
    if not held:
        compiled.lower(*shared.qudits)
        return
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(*shared.qudits)
    ((qudit, start),) = held
    first = min(windows, key=lambda w: w.window_start_cycles)
    assert _detector(error.value.violations) == [
        f"detector 0: the acquisition window of qudit {qudit} at {start} starts before the "
        f"detector is free at {first.window_start_cycles + first.window_cycles + 16} (the "
        f"acquisition window of qudit {first.probe.qudit} at {first.window_start_cycles})"
    ]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_of_windows_on_a_slower_controller_is_held_as_written_out(policy):
    """Three rounds of the probes of 100 program cycles: qudit 1's window
    over the controller's 36 to 51 of each round holds the detector into
    the next round, whose qudit 0 window opens 5 cycles after its start at
    50. The loop kept and written out give the same windows and the same
    violations."""
    half = dict(detector_recovery_cycles=16, clock_ghz=1.0)
    free = _on_clock(Controller(**half))
    shared = _on_clock(Controller(detectors={0: 0, 1: 0}, **half))
    kernel = _kernel(72, rounds=3)
    found = []
    for threshold in (1, 1_000_000):
        options = dict(schedule=policy, unroll_threshold=threshold)
        compiled = pulse.compile(kernel, quantum_system=free, **options)
        windows = compiled.lower(*free.qudits).detail().acquisitions
        placed = [(w.probe.qudit, w.window_start_cycles, w.window_cycles) for w in windows]
        compiled = pulse.compile(kernel, quantum_system=shared, **options)
        with pytest.raises(ControllerLimitError) as error:
            compiled.lower(*shared.qudits)
        found.append((placed, _detector(error.value.violations)))
    assert found[0] == found[1]
    placed, violations = found[0]
    assert len(placed) == 6 and len(violations) == 2
    if policy in ("asap", "rcp"):
        assert [start for _, start, _ in placed] == [5, 36, 55, 86, 105, 136]
        assert violations[0] == (
            "detector 0: the acquisition window of qudit 0 at 55 starts before the detector "
            "is free at 67 (the acquisition window of qudit 1 at 36)"
        )


def _beside(late: int) -> Any:
    """Qudit 1's window of 30 cycles 10 cycles into its probe, and qudit 2's
    30 cycles from the start of its probe, *late* cycles in."""

    @pulse.kernel
    def beside(q0, q1, q2):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        first = probe(r1, square(100, 0.05))
        acquire(first, 10, (square(30, 1.0), square(30, 0.0)), W)
        wait(r2, late)
        second = probe(r2, square(100, 0.05))
        acquire(second, 0, (square(30, 1.0), square(30, 0.0)), W)

    return beside


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("late", [50, 60])
def test_each_controller_counts_its_own_probes_in_its_own_cycles(policy, late):
    """On a system whose first controller runs at half the program clock,
    the second's probes and windows stay in the program's cycles, which are
    its own, in its program and its check alike; the first's program has
    nothing of them."""
    slow = Controller(drive_lines=[0], readout_lines=[0], clock_ghz=1.0)
    lines = dict(drive_lines=[1, 2], readout_lines=[1, 2], detector_recovery_cycles=16)
    free = _on_clock(slow, Controller(**lines))
    program = pulse.compile(_beside(late), quantum_system=free, schedule=policy)
    lowered = program.lower(*free.qudits)
    assert lowered.detail(controller=0).acquisitions == ()
    windows = lowered.detail(controller=1).acquisitions
    assert [(w.probe.duration_cycles, w.offset_cycles, w.window_cycles) for w in windows] == [
        (100, 10, 30),
        (100, 0, 30),
    ]
    held = _held_on(windows, 16)
    if policy in ("asap", "rcp"):
        assert [w.window_start_cycles for w in windows] == [10, late]
        assert held == ([(2, 50)] if late == 50 else [])
    shared = _on_clock(slow, Controller(detectors={1: 7, 2: 7}, **lines))
    compiled = pulse.compile(_beside(late), quantum_system=shared, schedule=policy)
    if not held:
        compiled.lower(*shared.qudits)
        return
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(*shared.qudits)
    ((qudit, start),) = held
    first = min(windows, key=lambda w: w.window_start_cycles)
    assert [v for v in error.value.violations if "detector" in v] == [
        f"controllers[1]: detector 7: the acquisition window of qudit {qudit} at {start} starts "
        f"before the detector is free at {first.window_start_cycles + first.window_cycles + 16} "
        f"(the acquisition window of qudit {first.probe.qudit} at {first.window_start_cycles})"
    ]


def test_a_window_of_one_program_cycle_lasts_a_cycle_of_a_slower_controller():
    """Offset and length are each rounded up, so no window shrinks to
    nothing: one program cycle 1 or 99 cycles into its probe is the
    controller's cycle 1 or 50, for one cycle; on a shared detector with no
    recovery, two such windows at once still meet."""

    def at(first: int, second: int) -> Any:
        @pulse.kernel
        def short(q0, q1, q2):
            r0, r1 = get_readout_line(q0), get_readout_line(q1)
            a = probe(r0, square(100, 0.05))
            acquire(a, first, (square(1, 1.0), square(1, 0.0)), W)
            b = probe(r1, square(100, 0.05))
            acquire(b, second, (square(1, 1.0), square(1, 0.0)), W)

        return short

    slow = dict(clock_ghz=1.0)
    free = _on_clock(Controller(**slow))
    for first, second, opens in ((1, 1, 1), (99, 99, 50), (1, 2, 1)):
        windows = _lowered(at(first, second), free).detail().acquisitions
        assert [(w.offset_cycles, w.window_cycles) for w in windows] == [
            (opens, 1),
            (-(-second // 2), 1),
        ]
    shared = _on_clock(Controller(detectors={0: 0, 1: 0}, **slow))
    with pytest.raises(ControllerLimitError) as error:
        _lowered(at(99, 99), shared)
    assert _detector(error.value.violations) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 51 (the acquisition window of qudit 0 at 50)"
    ]


@pytest.mark.parametrize(("offset", "length"), [("%chosen", "%c30"), ("%c10", "%chosen")])
def test_a_window_known_in_part_has_the_known_part_in_a_slower_controllers_cycles(offset, length):
    """An offset or a length the program knows only when it runs stays
    unknown; the other is in the controller's cycles."""
    windows = _load(_placed_by_an_outcome(offset, length), _on_clock(Controller(clock_ghz=1.0)))
    (window,) = windows.detail().acquisitions
    # The walk gives no length where the offset is not known.
    known = (5, None) if length.endswith("chosen") else (None, None)
    assert (window.offset_cycles, window.window_cycles) == known


@pytest.mark.parametrize("policy", POLICIES)
def test_a_slower_controller_of_several_holds_its_probes_in_its_cycles(policy):
    """The second controller, at half the program clock, plays both
    probes: its program and its check count their windows in its cycles,
    once (the check converts copies of them, not the export's)."""
    lines = dict(drive_lines=[1, 2], readout_lines=[1, 2], detector_recovery_cycles=16)
    fast = Controller(drive_lines=[0], readout_lines=[0])
    free = _on_clock(fast, Controller(clock_ghz=1.0, **lines))
    lowered = pulse.compile(_beside(50), quantum_system=free, schedule=policy).lower(*free.qudits)
    windows = lowered.detail(controller=1).acquisitions
    assert [(w.offset_cycles, w.window_cycles) for w in windows] == [(5, 15), (0, 15)]
    for window in windows:
        assert window.window_start_cycles == window.probe.start_cycles + window.offset_cycles
    held = _held_on(windows, 16)
    if policy in ("asap", "rcp"):
        assert [w.window_start_cycles for w in windows] == [5, 25]
        assert held == [(2, 25)]
    shared = _on_clock(fast, Controller(clock_ghz=1.0, detectors={1: 7, 2: 7}, **lines))
    compiled = pulse.compile(_beside(50), quantum_system=shared, schedule=policy)
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(*shared.qudits)
    ((qudit, start),) = held
    first = min(windows, key=lambda w: w.window_start_cycles)
    assert [v for v in error.value.violations if "detector" in v] == [
        f"controllers[1]: detector 7: the acquisition window of qudit {qudit} at {start} starts "
        f"before the detector is free at {first.window_start_cycles + first.window_cycles + 16} "
        f"(the acquisition window of qudit {first.probe.qudit} at {first.window_start_cycles})"
    ]


def test_a_probe_off_a_slower_controllers_cycles_is_refused_on_several_controllers():
    """A probe starts on a cycle of its controller, as its windows' places
    count on it: placed at program cycle 5 on a controller of half the
    program clock, it is refused on a control system of several
    controllers as on one."""
    at = "<{duration_cycles = 16 : i64, start_cycles = 5 : i64}>"
    text = f"""module attributes {{pulse.param_names = ["thr"]}} {{
  func.func @main(%thr: f64, %q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit)
      attributes {{pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %r, %rt = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({LINES})
    %n = arith.constant 16 : i64
    %c4 = arith.constant 4 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c4, %one, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt {at} : {PROBED}
    %m = pulse.acquire %p, %c4, %wt, {LEVELS}
    return
  }}
}}"""
    lines = dict(drive_lines=[1, 2], readout_lines=[1, 2])
    for controllers in (
        [Controller(clock_ghz=1.0, **lines)],
        [Controller(drive_lines=[0], readout_lines=[0]), Controller(clock_ghz=1.0, **lines)],
    ):
        qpu = _on_clock(*controllers)
        with pytest.raises(ControllerLimitError) as error:
            pulse.load(text, entry="main", qudits=list(qpu.qudits), values={"thr": 0.002})
        assert any("the probe starts at cycle 5" in v for v in error.value.violations)


def _rounds_beside(offset: int, rounds: int = 3) -> Any:
    """*rounds* rounds of 200-cycle probes of qudits 1 and 2 at once: qudit
    1's window of 30 cycles 10 cycles in, qudit 2's *offset* cycles in."""

    @pulse.kernel
    def rounds_beside(q0, q1, q2):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        for _ in range(rounds):
            first = probe(r1, square(200, 0.05))
            acquire(first, 10, (square(30, 1.0), square(30, 0.0)), W)
            second = probe(r2, square(200, 0.05))
            acquire(second, offset, (square(30, 1.0), square(30, 0.0)), W)

    return rounds_beside


def _slow_feed(returns: dict[int, float], reference: float | None = 0.01) -> Any:
    """Qudits 1 and 2 on a controller at half the 2 GHz program clock, beside
    one at the program clock: qudit 1's line states *returns*, both share
    detector 7 with a recovery of 16 of the slow controller's cycles."""
    from cudaq_pulse.controller import ReadoutLine

    line = ReadoutLine(1, return_delay_ns=returns[1]) if returns else 1
    slow = Controller(
        clock_ghz=1.0,
        drive_lines=[1, 2],
        readout_lines=[line, 2],
        detectors={1: 7, 2: 7},
        detector_recovery_cycles=16,
    )
    return _on_clock(Controller(drive_lines=[0], readout_lines=[0]), slow, reference=reference)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_return_delay_on_a_slower_controller_is_counted_in_its_cycles(policy):
    """Qudit 1's 15 ns return delay is 15 cycles of its 1 GHz controller:
    its window, 5 of those cycles into its probe, opens at 20 and holds the
    detector to 35 and 16 more, 51, so qudit 2's window 90 program cycles
    (45 of the controller's) into its probe is refused and one 110 in (55)
    is not. The loop kept, which a summarizing walk checks, and written out
    agree, and detail() places the window there."""

    def lowered(offset: int, returns: dict[int, float], threshold: int) -> Any:
        qpu = _slow_feed(returns)
        compiled = pulse.compile(
            _rounds_beside(offset),
            quantum_system=qpu,
            schedule=policy,
            unroll_threshold=threshold,
        )
        try:
            return compiled.lower(*qpu.qudits), ()
        except ControllerLimitError as error:
            return None, [v for v in error.violations if "detector" in v]

    for threshold in (1, 1_000_000):
        refused, found = lowered(90, {1: 15.0}, threshold)
        assert refused is None and found, threshold
        assert lowered(90, {}, threshold)[1] == ()
        placed, none = lowered(110, {1: 15.0}, threshold)
        assert none == ()
        windows = placed.detail(controller=1).acquisitions
        late = [w for w in windows if w.probe.qudit == 1]
        assert late and all(
            w.window_start_cycles == w.probe.start_cycles + w.offset_cycles + 15 for w in late
        )
        assert all(w.offset_cycles == 5 and w.window_cycles == 15 for w in late)
    kept, written = (lowered(90, {1: 15.0}, t)[1] for t in (1, 1_000_000))
    assert kept == written


def test_a_long_loop_on_a_slower_controller_holds_return_delays_in_its_cycles():
    """Ten thousand rounds kept: a control system whose controllers count
    cycles of their own is walked in full, and qudit 1's return delay counts
    in its 1 GHz controller's cycles in every round, refusing qudit 2's
    window 45 of them in and not one 55 in."""
    qpu = _slow_feed({1: 15.0})

    def lowered(offset: int) -> Any:
        compiled = pulse.compile(
            _rounds_beside(offset, 10_000), quantum_system=qpu, unroll_threshold=1
        )
        try:
            return compiled.lower(*qpu.qudits), []
        except ControllerLimitError as error:
            return None, [v for v in error.violations if "detector" in v]

    refused, found = lowered(90)
    assert refused is None and len(found) == 10_000
    assert found[-1] == (
        "controllers[1]: detector 7: the acquisition window of qudit 2 at 999945 starts "
        "before the detector is free at 999951 (the acquisition window of qudit 1 at 999920)"
    )
    assert lowered(110)[1] == []


def _rounds_beside_at(offset: int) -> Any:
    """``_rounds_beside`` with its probes' amplitude a parameter, so that a
    call binds it."""

    @pulse.kernel
    def rounds_beside_at(q0, q1, q2, amplitude: float):
        r1, r2 = get_readout_line(q1), get_readout_line(q2)
        for _ in range(3):
            first = probe(r1, square(200, amplitude))
            acquire(first, 10, (square(30, 1.0), square(30, 0.0)), W)
            second = probe(r2, square(200, amplitude))
            acquire(second, offset, (square(30, 1.0), square(30, 0.0)), W)

    return rounds_beside_at


def test_a_check_against_another_controller_counts_return_delays_in_its_cycles(monkeypatch):
    """A program made for the slower controller of two, checked against a
    controller at the program clock: qudit 1's 15 ns return delay is 30 of
    its cycles, so its window holds the detector to 86 and qudit 2's at 80
    is refused, not counted in the slower controller's cycles of the
    program's own plan."""
    from cudaq_pulse.controller import ReadoutLine

    # No reference clock: a controller at the program clock has no plan of
    # its own, and the program's (whose qudit 1 is on the slower one) must
    # not stand in for it.
    qpu = _slow_feed({}, reference=None)
    call = pulse.compile(_rounds_beside(80), quantum_system=qpu).lower(*qpu.qudits)
    lowered = call._generic or call
    assert lowered.clocks is not None
    other = Controller(
        drive_lines=[0, 1, 2],
        readout_lines=[0, ReadoutLine(1, return_delay_ns=15.0), 2],
        detectors={1: 7, 2: 7},
        detector_recovery_cycles=16,
    )
    found = _walked(monkeypatch, lowered, other, False)
    assert found[0] == (
        "detector 7: the acquisition window of qudit 2 at 80 starts before the detector is "
        "free at 86 (the acquisition window of qudit 1 at 40)"
    )
    assert _detector(check(lowered, other)) == found


def test_a_bound_call_counts_return_delays_in_its_controllers_cycles():
    """A call that binds a value checks and places windows as its generic
    program does: qudit 1's return delay in its 1 GHz controller's cycles."""
    qpu = _slow_feed({1: 15.0})
    call = pulse.compile(_rounds_beside_at(110), quantum_system=qpu).lower(*qpu.qudits, 0.05)
    bound = call.generic.bind([0.04])
    assert bound._generic is not None and bound.clocks is None
    assert check(bound) == []
    late = [w for w in bound.detail(controller=1).acquisitions if w.probe.qudit == 1]
    assert late and all(
        w.window_start_cycles == w.probe.start_cycles + w.offset_cycles + 15 for w in late
    )
    with pytest.raises(ControllerLimitError):
        pulse.compile(_rounds_beside_at(90), quantum_system=qpu).lower(*qpu.qudits, 0.05)


def test_a_bound_call_opens_windows_after_its_lines_fine_delay():
    """The probe's fine delay (0.3 ns of a 2.3 ns line delay at 2 GHz) opens
    a bound call's windows a cycle later, as its generic program's."""
    from cudaq_pulse.controller import ReadoutLine

    def opened(delay_ns: float) -> list[int]:
        line = ReadoutLine([0, 1], delay_ns, max_concurrent_tones=2, return_delay_ns={0: 15.0})
        limits = Controller(drive_lines=[0, 1, 2], readout_lines=[line, 2], max_fine_delay_ns=1.0)
        qpu = _target(ControlSystem(controllers=[limits]))

        @pulse.kernel
        def windows_at(q0, q1, q2, amplitude: float):
            first = probe(get_readout_line(q0), square(100, amplitude))
            acquire(first, 10, (square(30, 1.0), square(30, 0.0)), W)

        call = pulse.compile(windows_at, quantum_system=qpu).lower(*qpu.qudits, 0.05)
        bound = call.generic.bind([0.04])
        assert bound._generic is not None
        return [w.window_start_cycles - w.probe.start_cycles for w in bound.detail().acquisitions]

    assert opened(2.0) == [10 + 30]
    assert opened(2.3) == [10 + 31]
