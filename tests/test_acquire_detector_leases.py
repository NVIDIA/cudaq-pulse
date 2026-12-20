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
