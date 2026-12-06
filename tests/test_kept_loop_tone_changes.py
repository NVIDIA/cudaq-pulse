# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept rolled gives each drive the phase and frequency the loop
written out gives it, with and without passes, when a change of a tone's
phase or frequency follows a pulse in one arm of a branch: the change takes
effect at the tone's next drive, and one that no later drive takes leaves
the tone in the same state at the end of the shot.
"""

from __future__ import annotations

import math
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._handles import Q, ladder_target

# Tone states that persist from shot to shot: the export gives the state
# each tone ends the shot in.
ONE = pulse.ControlSystem(
    controllers=[pulse.Controller(persistent_frames=True)],
    links={"fb": Link(fixed_ns=4, feedback_ns=8)},
)
PASSES = pytest.mark.parametrize("passes", [None, []], ids=["default passes", "no passes"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


def _two_controllers():
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], persistent_frames=True),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], persistent_frames=True),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


def _lowered(body, threshold, passes, *values, two=None):
    options = {} if passes is None else {"passes": passes}
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    if two is None:
        return pulse.compile(kernel, control_system=ONE, **options).lower(Q[0], Q[1], *values)
    compiled = pulse.compile(kernel, quantum_system=two, **options)
    return compiled.lower(two.qudits[0], two.qudits[2], *values)


def _value(value) -> object:
    return round(value, 9) if isinstance(value, float) else repr(value)


def _said(export) -> list[tuple]:
    """What the export says of each drive, in the order it lists them, then
    of the state each tone ends the shot in: for a drive its cycle, line,
    phase to nine places, frequency, and whether it is under a condition;
    for a tone its line and frequency and phase, or, when its state depends
    on run time, the changes no drive took, each with the branch arms it is
    under. A change no later drive takes is in that state only."""
    said: list[tuple] = [
        (
            "drive",
            event["start_cycles"],
            event["line"],
            round(event.get("phase_rad") or 0.0, 9),
            event.get("frequency_hz"),
            bool(event.get("conditions")),
        )
        for event in export["events"]
        if event["kind"] == "drive"
    ]
    assert all(event["kind"] != "frame_update" for event in export["events"])
    for state in export.get("frame_state", []):
        updates = tuple(
            (
                update["op"],
                _value(update["value"]),
                update["start_cycles"],
                tuple((c["branch"], c["arm"]) for c in update["conditions"]),
            )
            for update in state.get("frame_updates", [])
        )
        said.append(
            (
                "end",
                state["line"],
                _value(state.get("phase_rad")),
                state.get("frequency_hz"),
                updates,
            )
        )
    return said


def change_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)


@pytest.mark.level0
@PASSES
@pytest.mark.parametrize("rounds", [1, 3])
def test_a_kept_loop_gives_a_change_after_a_conditional_drive_to_the_next_drive(passes, rounds):
    kept = _lowered(change_after_a_conditional_drive, 0, passes, rounds)
    written_out = _lowered(change_after_a_conditional_drive, 1000, passes, rounds)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    flat = kept.export_to_controller(version=1)
    assert _said(flat) == _said(written_out.export_to_controller(version=1))
    assert _said(controller.unroll(kept.export_to_controller(version=2))) == _said(flat)
    # In each round the drive, at the phase the changes of the rounds before
    # give it; the changes no later drive takes take effect at the end of
    # the shot, which is no event: every path ends the shot with them all.
    driven = [row for row in _said(flat) if row[0] == "drive"]
    assert [row[3] for row in driven] == [0.25 * k for k in range(rounds)]
    [line] = {row[2] for row in driven}
    [state] = [state for state in flat["frame_state"] if state["line"] == line]
    assert state["phase_rad"] == pytest.approx(0.25 * rounds)


def _generated(seed: int, inside: bool = False) -> str:
    """The text of a kernel ``k(a, b)`` whose loop has, in each round, a
    drive in one arm of a branch and a change of that drive's tone after
    the branch, drawn from *seed*. The branch is on the round's measurement
    or on an answer waited for before the loop; with *inside*, on an answer
    waited for in the round."""
    rng = random.Random(seed)
    line = rng.choice(["da", "db"])
    change = rng.choice(["shift_phase({}.tone, 0.25)", "shift_frequency({}.tone, 1e6)"])
    before = []
    test = "m"
    if not inside and rng.random() < 0.5:
        before = [
            "m0 = readout(rb, square(100, 0.05))",
            "f = waited.submit([m0]).result()",
            f"sync({line}, rb)",
        ]
        test = rng.choice(["m", "f"])
    body = [f"m = readout(rb, square({rng.choice([100, 200])}, 0.05))"]
    if inside:
        body += ["f = waited.submit([m]).result()", f"sync({line}, rb)"]
        test = "f"
    elif rng.random() < 0.5:
        body.append(f"sync({line}, rb)")
    body += [f"if {test}:", f"    drive({line}, square(40, 0.2))", change.format(line)]
    closed = rng.random() < 0.4
    if closed:
        body.append(f"drive({line}, square(20, 0.1))")
    # A drive that opens a round takes the change of the round before. Not
    # after a drive that closes the round: written out, the passes join the
    # two into one drive.
    if rng.random() < 0.3 and not closed:
        body.insert(0, f"drive({line}, square(10, 0.1))")
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        *(f"    {text}" for text in before),
        f"    for _ in range({rng.randint(1, 4)}):",
        *(f"        {text}" for text in body),
    ]
    return "\n".join(lines) + "\n"


def _differences(seed: int, passes, inside: bool = False) -> list[str]:
    """Where the kernel of *seed* kept rolled says another thing of its
    drives and tone updates than written out: on one controller, in both
    formats, and in each part on two controllers."""
    scope = {"pulse": pulse, "waited": waited}
    exec(compile(_generated(seed, inside), f"<generated {seed}>", "exec"), scope)  # noqa: S102
    found = []
    kept = _lowered(scope["k"], 0, passes)
    written_out = _lowered(scope["k"], 1000, passes)
    flat = _said(kept.export_to_controller(version=1))
    if flat != _said(written_out.export_to_controller(version=1)):
        found.append("kept against written out")
    if _said(controller.unroll(kept.export_to_controller(version=2))) != flat:
        found.append("rolled format against flat")
    two = _two_controllers()
    try:
        kept = _lowered(scope["k"], 0, passes, two=two)
        written_out = _lowered(scope["k"], 1000, passes, two=two)
    except pulse.PulseError:
        return found
    for part in (0, 1):
        if _said(kept.export_to_controller(version=1, controller=part)) != _said(
            written_out.export_to_controller(version=1, controller=part)
        ):
            found.append(f"controller {part}")
    return found


@PASSES
def test_generated_kept_loops_say_what_the_loops_written_out_say(passes):
    wrong = {seed: found for seed in range(40) if (found := _differences(seed, passes))}
    assert not wrong, {seed: _generated(seed) for seed in wrong}


@pytest.mark.level2
@PASSES
def test_generated_kept_loops_say_what_the_loops_written_out_say_for_four_hundred(passes):
    wrong = {seed: found for seed in range(40, 400) if (found := _differences(seed, passes))}
    assert not wrong


# ── The same program, simulated ─────────────────────────────────────────────


def retunes_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_frequency(db.tone, 1e6)
    drive(db, square(40, 0.2))


@PASSES
def test_a_kept_loop_that_retunes_after_a_conditional_drive_simulates_as_written_out(passes):
    import numpy as np

    kept = _lowered(retunes_after_a_conditional_drive, 0, passes, 3)
    written_out = _lowered(retunes_after_a_conditional_drive, 1000, passes, 3)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    # The drive after the loop takes every retune: the phase it has gained
    # there is the state after the program, not only the listing.
    assert _said(kept.export_to_controller(version=1)) == _said(
        written_out.export_to_controller(version=1)
    )
    np.testing.assert_allclose(
        pulse.simulate(kept).density_matrix,
        pulse.simulate(written_out).density_matrix,
        atol=1e-9,
    )


# ── A tone retuned before or in a kept loop ─────────────────────────────────
#
# A tone of another transition (``d.tones[(1, 2)]``) has no line of its own:
# a change of it takes effect at its next drive, which for a change before a
# loop is a drive inside the loop, kept or written out, so the tone gains no
# phase before the change in either form.

CLOCKED = ladder_target(4, clock_ghz=1.0)
PLAIN = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
)


def set_before_the_loop(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    wait(d, 1001)
    set_frequency(t, 5.3e9)
    for _ in range(12):
        drive(d, square(5, 0.1), tone=t)
        wait(d, 3)


def shifted_before_the_loop_and_in_it(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    wait(d, 777)
    shift_frequency(t, 3.7e8)
    for _ in range(9):
        drive(d, square(5, 0.1), tone=t)
        wait(d, 11)
        shift_phase(t, 0.3)


def own_tone_and_transition_tone(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    drive(d, square(4, 0.1))
    wait(d, 503)
    set_frequency(d.tone, 5.02e9)
    shift_frequency(t, -1.3e8)
    for _ in range(7):
        drive(d, square(6, 0.1))
        wait(d, 9)
        drive(d, square(5, 0.1), tone=t)


def retuned_inside_the_loop(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    wait(d, 301)
    for _ in range(8):
        wait(d, 13)
        set_frequency(t, 4.9e9)
        drive(d, square(5, 0.1), tone=t)
        wait(d, 7)
        set_frequency(d.tone, 5.0e9 + 4.1e6)
        drive(d, square(5, 0.1))
        shift_frequency(d.tone, -4.1e6)


def retuned_between_two_loops(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    for _ in range(5):
        drive(d, square(5, 0.1), tone=t)
        wait(d, 3)
    wait(d, 211)
    set_frequency(t, 5.25e9)
    for _ in range(6):
        wait(d, 17)
        drive(d, square(5, 0.1), tone=t)


def retuned_at_the_start_of_a_round_driven_in_an_inner_loop(a, b):
    # The change is written where the round starts, before the inner loop's
    # drives; it takes effect at the next drive of the line's own tone.
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    for _ in range(3):
        shift_frequency(d.tone, 2.0e7)
        for _ in range(2):
            drive(d, square(5, 0.1), tone=t)
            drive(d, square(5, 0.1))


def transition_tone_retuned_at_the_start_of_a_round(a, b):
    d = get_drive_line(a)
    t = d.tones[(1, 2)]
    for _ in range(3):
        shift_frequency(t, 2.0e7)
        for _ in range(2):
            drive(d, square(5, 0.1))
            drive(d, square(5, 0.1), tone=t)


def retuned_on_another_line_after_a_loop_that_only_turns_it(a, b):
    # The loop changes the tone without driving it: its changes and the one
    # after it take effect together at the tone's next drive, on the other
    # line.
    da = get_drive_line(a)
    db = get_drive_line(b)
    t = da.tones[(1, 2)]
    drive(da, square(5, 0.1), tone=t)
    for _ in range(4):
        shift_phase(t, 0.2)
        wait(da, 10)
    wait(db, 900)
    set_frequency(t, 5.4e9)
    drive(db, square(5, 0.1), tone=t)


RETUNED = [
    set_before_the_loop,
    shifted_before_the_loop_and_in_it,
    own_tone_and_transition_tone,
    retuned_inside_the_loop,
    retuned_between_two_loops,
    retuned_at_the_start_of_a_round_driven_in_an_inner_loop,
    transition_tone_retuned_at_the_start_of_a_round,
    retuned_on_another_line_after_a_loop_that_only_turns_it,
]
POLICIES = [None, "asap", "alap", "rcp", "alap_rcp"]


def _drives(body, threshold, schedule=None):
    """Each drive's cycle, line, frequency and phase, with *body*'s loops
    kept (*threshold* 0) or written out, under the *schedule* policy."""
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    options = {} if schedule is None else {"schedule": schedule}
    compiled = pulse.compile(kernel, control_system=PLAIN, quantum_system=CLOCKED, **options)
    lowered = compiled.lower(CLOCKED.qudits[0], CLOCKED.qudits[1])
    assert ("scf.for" in lowered.mlir()) == (threshold == 0)
    return [
        (e["start_cycles"], e["line"], e["frequency_hz"], e["phase_rad"])
        for e in lowered.export_to_controller(version=1)["events"]
        if e["kind"] == "drive"
    ]


@pytest.mark.level0
def test_a_retuned_tone_drives_at_the_same_phase_kept_or_written_out():
    for body in RETUNED:
        for schedule in POLICIES:
            case = (body.__name__, schedule)
            kept, written_out = _drives(body, 0, schedule), _drives(body, 10**7, schedule)
            assert [row[:3] for row in kept] == [row[:3] for row in written_out], case
            for (start, _, _, a), (*_, b) in zip(kept, written_out, strict=True):
                assert abs(math.remainder(a - b, 2 * math.pi)) < 1e-6, (*case, start, a, b)


def test_a_transition_tone_gains_no_phase_before_it_is_retuned():
    # The 1-2 tone, 0.6 GHz above its own frequency from cycle 1001 on, is at
    # phase 0 at its first drive there and gains 2 pi (0.6 GHz) (8 ns) a round.
    for threshold in (0, 10**7):
        drives = _drives(set_before_the_loop, threshold)
        assert drives[0][:3] == (1001, 0, 5.3e9)
        step = 2 * math.pi * 0.6e9 * 8e-9
        for k, (*_, phase) in enumerate(drives):
            assert abs(math.remainder(phase - k * step, 2 * math.pi)) < 1e-6, (threshold, k)


def test_a_change_at_the_start_of_a_round_takes_effect_at_the_next_drive_of_its_tone():
    # The line's own tone takes the round's shift at its first drive in the
    # round, at cycle 5, not where the round starts: it gains no phase while
    # the 1-2 tone drives first. From there it turns at 20 MHz a round more
    # than its line's frequency, 2 pi (20 MHz) (10 ns) = 1.2566 rad between
    # its drives in the first round, kept as written out.
    step = 2 * math.pi * 2.0e7 * 10e-9
    expected = [
        (5, 5.02e9, 0.0),
        (15, 5.02e9, step),
        (25, 5.04e9, 2 * step),
        (35, 5.04e9, 4 * step),
        (45, 5.06e9, 6 * step),
        (55, 5.06e9, 9 * step),
    ]
    for threshold in (0, 10**7):
        drives = _drives(retuned_at_the_start_of_a_round_driven_in_an_inner_loop, threshold)
        own = [row for row in drives if row[2] != drives[0][2]]
        assert [(row[0], row[2]) for row in own] == [row[:2] for row in expected]
        for (start, _, _, phase), (_, _, want) in zip(own, expected, strict=True):
            assert abs(math.remainder(phase - want, 2 * math.pi)) < 1e-9, (threshold, start)
