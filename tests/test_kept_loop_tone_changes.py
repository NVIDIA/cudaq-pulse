# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept rolled lists a change of a tone's phase or frequency where the
loop written out lists it, with and without passes: after a pulse in one
arm of a branch written before the change, not at the start of the round.
"""

from __future__ import annotations

import math
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._handles import Q, ladder_target

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
PASSES = pytest.mark.parametrize("passes", [None, []], ids=["default passes", "no passes"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


def _two_controllers():
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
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


def _said(export) -> list[tuple]:
    """What the export says of each drive and each tone update, in the order
    it lists them: cycle, line, phase to nine places, frequency, and whether
    it is under a condition."""
    return [
        (
            event["kind"],
            event["start_cycles"],
            event["line"],
            round(event.get("phase_rad") or 0.0, 9),
            event.get("frequency_hz"),
            bool(event.get("conditions")),
        )
        for event in export["events"]
        if event["kind"] in ("drive", "frame_update")
    ]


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
def test_a_kept_loop_lists_a_change_after_the_conditional_drive_before_it(passes, rounds):
    kept = _lowered(change_after_a_conditional_drive, 0, passes, rounds)
    written_out = _lowered(change_after_a_conditional_drive, 1000, passes, rounds)
    flat = kept.export_to_controller(version=1)
    assert _said(flat) == _said(written_out.export_to_controller(version=1))
    assert _said(controller.unroll(kept.export_to_controller(version=2))) == _said(flat)
    # In each round the drive, at the phase the rounds before left, then the
    # change, where the drive ends.
    played = [row for row in _said(flat) if row[0] == "drive"]
    changed = [row for row in _said(flat) if row[0] == "frame_update"]
    assert [row[3] for row in played] == [0.25 * k for k in range(rounds)]
    assert [row[1] for row in changed] == [row[1] + 40 for row in played]
    assert [row[3] for row in changed] == [0.25 * (k + 1) for k in range(rounds)]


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
    # No drive opens a round: it would take the change of the round before,
    # which a kept loop then lists as well and the loop written out does not.
    body = [f"m = readout(rb, square({rng.choice([100, 200])}, 0.05))"]
    if inside:
        body += ["f = waited.submit([m]).result()", f"sync({line}, rb)"]
        test = "f"
    elif rng.random() < 0.5:
        body.append(f"sync({line}, rb)")
    body += [f"if {test}:", f"    drive({line}, square(40, 0.2))", change.format(line)]
    if rng.random() < 0.4:
        body.append(f"drive({line}, square(20, 0.1))")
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
    # Where the tone is retuned decides the phase it has gained at every
    # later drive: the state after the program, not only the listing.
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
# a change of it is made on the line it next plays on, which for a change
# before a loop is a drive inside the loop. The kept loop places it there as
# the loop written out does, after the waits before it on that line, so the
# tone gains no phase before the change in either form.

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
    # The change is where the round starts, before the inner loop's drives:
    # 2 pi (20 MHz) (5 ns) before the drive on the line's own tone.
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
    # The loop passes the tone on without driving it: the change after it is
    # made on the line the tone last drove on before the loop.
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


def test_a_change_at_the_start_of_a_round_is_made_before_the_inner_loop():
    # 2 pi (20 MHz) (5 ns) = 0.628 rad: the line's own tone turns while the
    # 1-2 tone drives first in the round, kept as written out.
    for threshold in (0, 10**7):
        drives = _drives(retuned_at_the_start_of_a_round_driven_in_an_inner_loop, threshold)
        own = [row for row in drives if row[2] != drives[0][2]]
        assert own[0][0] == 5
        assert abs(math.remainder(own[0][3] - 2 * math.pi * 2.0e7 * 5e-9, 2 * math.pi)) < 1e-9


# Seeds of tests/test_tone_oracle's programs whose kept loops listed other
# phases than their loops written out, before each round of a kept loop took
# the place the written-out round gives its tone changes.
_PLACED_APART = [6, 12, 16, 19, 37, 39, 41, 47, 58, 60, 65, 69, 70, 71, 75, 82, 84, 92, 116, 128]


def _rows(lowered) -> list[tuple]:
    return sorted(
        (e["start_cycles"], e["line"], e["frequency_hz"] or 0.0, e["phase_rad"])
        for e in lowered.export_to_controller(version=1)["events"]
        if e["kind"] in ("drive", "readout")
    )


@pytest.mark.parametrize("seed", _PLACED_APART)
def test_a_kept_loop_lists_the_phases_of_its_loops_written_out(seed):
    from tests import test_tone_oracle as oracle

    source, clock = oracle.program(seed, False)
    for policy in oracle.POLICIES:
        kept = _rows(oracle.lowered(source, clock, 0, policy))
        written = _rows(oracle.lowered(source, clock, oracle.WRITTEN_OUT, policy))
        assert [row[:3] for row in kept] == [row[:3] for row in written], (seed, policy)
        for k, w in zip(kept, written, strict=True):
            assert (k[3] is None) == (w[3] is None), (seed, policy, k, w)
            if k[3] is not None:
                assert abs(math.remainder(k[3] - w[3], 2 * math.pi)) < 1e-9, (seed, policy, k, w)


def test_a_change_kept_before_its_tone_is_free_writes_its_loop_out():
    # Oracle seed 847: in round 1 of the outer loop the changes of U follow
    # a drive on U at 824..832, but its rounds written out follow no one
    # pattern, and the kept place would be at 634: before the drive ends.
    # That loop is written out, and each change is made where U is free, as
    # written out.
    from tests import test_tone_oracle as oracle

    source, clock = oracle.program(847, False)
    for policy in oracle.POLICIES:
        kept = _rows(oracle.lowered(source, clock, 0, policy))
        written = _rows(oracle.lowered(source, clock, oracle.WRITTEN_OUT, policy))
        assert [row[:3] for row in kept] == [row[:3] for row in written], policy
        for k, w in zip(kept, written, strict=True):
            assert (k[3] is None) == (w[3] is None), (policy, k, w)
            if k[3] is not None:
                assert abs(math.remainder(k[3] - w[3], 2 * math.pi)) < 1e-9, (policy, k, w)
    kept = _rows(oracle.lowered(source, clock, 0, "alap"))
    [(_, _, frequency, phase)] = [row for row in kept if row[:2] == (832, 1)]
    assert frequency == pytest.approx(4.69968e9)
    assert phase == pytest.approx(1.5178490603483692, abs=1e-9)


def test_a_loop_with_its_first_rounds_taken_off_keeps_its_last_two():
    # Oracle seed 2881: the schedule passes take the first two of four
    # rounds off an inner loop. Taking off one more, for a change whose
    # third round differs from its fourth, would leave one round, which the
    # passes time otherwise than the rounds written out: the loop keeps
    # both, and lists each drive where the rounds written out do.
    from tests import test_tone_oracle as oracle

    source, clock = oracle.program(2881, False)
    for policy in ("asap", "rcp"):
        kept = _rows(oracle.lowered(source, clock, 0, policy))
        written = _rows(oracle.lowered(source, clock, oracle.WRITTEN_OUT, policy))
        assert [row[:3] for row in kept] == [row[:3] for row in written], policy


# A module with a call: the change before the if is placed as branch 1 and
# the written-out program place it (reduced from tone-oracle seed 2824).
_CALL_AFTER = """
def k(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    U = da.tones[(1, 2)]
    V = da.tones[(0, 2)]
    W = db.tones[(1, 2)]
    m = readout(rb, square(10, 0.05))
    drive(db, gaussian(16, 0.058, 4.0), tone=W)
    shift_frequency(V, 1000000.0)
    if m:
        for _ in range(2):
            drive(da, gaussian(16, 0.05, 4.0), tone=V)
    else:
        drive(db, square(16, 0.086), tone=V)
    sub(da, U)
"""

# A kept loop whose rounds branch twice on outcomes, a tone retuned after
# the branches (reduced from tone-oracle seed 3486): its rounds written out
# follow one pattern, and the kept loop takes it without writing a round
# out.
_BRANCHED = """
def k(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    TA = da.tone
    U = da.tones[(1, 2)]
    V = da.tones[(0, 2)]
    W = db.tones[(1, 2)]
    drive(da, gaussian(8, 0.023, 2.0))
    for _ in range(8):
        m = readout(rb, square(10, 0.05))
        sync(rb, db)
        if m:
            wait(da, 30)
        else:
            m = readout(rb, square(10, 0.05))
            if m:
                drive(da, square(4, 0.133), tone=U)
                drive(da, square(8, 0.075), tone=W)
            else:
                drive(da, gaussian(12, 0.096, 3.0), tone=V)
                drive(da, square(4, 0.11), tone=V)
                drive(db, square(2, 0.08), tone=U)
                drive(da, square(5, 0.086), tone=V)
            drive(da, square(16, 0.076))
            shift_phase(V, -1.9114)
            wait(db, 7)
        shift_frequency(U, 50000.0)
        drive(db, square(4, complex(0.117, -0.068)), tone=TA)
    drive(db, gaussian(12, 0.079, 3.0), tone=U)
    drive(da, square(4, 0.1), tone=U)
"""


@pytest.mark.parametrize(
    ("source", "policy"),
    [(_CALL_AFTER, None), (_CALL_AFTER, "asap"), (_BRANCHED, None)],
    ids=["call_after", "call_after_asap", "branched"],
)
def test_a_kept_program_lists_the_phases_of_its_rounds_written_out(source, policy):
    from tests import test_tone_oracle as oracle

    kept = oracle.lowered(source, 2.0, 0, policy)
    written = oracle.lowered(source, 2.0, oracle.WRITTEN_OUT, policy)
    a, b = _rows(kept), _rows(written)
    assert [row[:3] for row in a] == [row[:3] for row in b]
    for k, w in zip(a, b, strict=True):
        assert (k[3] is None) == (w[3] is None), (k, w)
        if k[3] is not None:
            assert abs(math.remainder(k[3] - w[3], 2 * math.pi)) < 1e-9, (k, w)
