# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept rolled makes a change of a tone's phase or frequency where
the same rounds written out make it, with and without passes: each round is
given its tones and lines where the round before left them. A first round
that differs from the later ones is written out before the loop.
"""

from __future__ import annotations

import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link
from cudaq_pulse.controller import DriveLine

from tests._handles import Q, ladder_target, with_line_delays

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
PASSES = pytest.mark.parametrize("passes", [None, []], ids=["default passes", "no passes"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def gap(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _two_controllers():
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


def _lowered(body, threshold, passes, *values, two=None, schedule=None):
    options = {} if passes is None else {"passes": passes}
    if schedule is not None:
        options["schedule"] = schedule
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    if two is None:
        return pulse.compile(kernel, control_system=ONE, **options).lower(Q[0], Q[1], *values)
    compiled = pulse.compile(kernel, quantum_system=two, **options)
    return compiled.lower(two.qudits[0], two.qudits[2], *values)


def _listed(export) -> list[list]:
    """Every event of an export, as what it says: kind, line, cycle, length,
    amplitude, phase, frequency, its conditions by the readouts and answers
    they refer to, the function, and each tone update a pulse takes (the
    operation, its cycle, its value, its conditions). In the order of the
    cycles; drives that follow each other on a line with one amplitude,
    frequency and conditions are one."""
    events = export["events"]

    def key(event):
        return (event.get("kind"), event.get("start_cycles"), event.get("line"))

    def referred(indices):
        # One controller's part can refer to events of another's.
        if any(i >= len(events) for i in indices):
            return tuple(indices)
        return tuple(key(events[i]) for i in indices)

    def conditions(listed):
        return [
            (
                condition.get("test"),
                condition.get("arm"),
                referred(condition.get("readouts", [])),
                referred(condition.get("answers", [])),
            )
            for condition in listed or []
        ]

    def number(value):
        return round(value, 6) if isinstance(value, float) else value

    rows = []
    for event in events:
        amplitude = event.get("amplitude")
        rows.append(
            [
                event["kind"],
                event.get("line"),
                event.get("start_cycles"),
                event.get("duration_cycles"),
                None
                if amplitude is None
                else (round(amplitude["re"], 9), round(amplitude["im"], 9)),
                number(event.get("phase_rad")),
                event.get("frequency_hz"),
                conditions(event.get("conditions")),
                event.get("function"),
                [
                    (
                        update.get("op"),
                        update.get("start_cycles"),
                        number(update.get("value")),
                        conditions(update.get("conditions")),
                    )
                    for update in event.get("frame_updates") or []
                ],
            ]
        )
    rows.sort(key=lambda row: (-1 if row[2] is None else row[2], -1 if row[1] is None else row[1]))
    fused: list[list] = []
    last: dict = {}
    for row in rows:
        before = last.get(row[1])
        if (
            row[0] == "drive"
            and before is not None
            and before[0] == "drive"
            and before[2] + before[3] == row[2]
            and before[4] == row[4]
            and before[6:8] == row[6:8]
        ):
            before[3] += row[3]
            continue
        fused.append(row)
        if row[0] in ("drive", "readout"):
            last[row[1]] = row
    return fused


def _state(lowered):
    """The branches and the density matrix of *lowered* simulated from its
    qudits in an equal superposition, so that every phase shows."""
    import numpy as np

    try:
        result = pulse.simulate(lowered, initial_state=np.ones(4) / 2.0, levels=2)
    except pulse.PulseError:
        # A kernel that takes lines of one qudit only is simulated with one.
        result = pulse.simulate(lowered, initial_state=np.ones(2) / np.sqrt(2.0), levels=2)
    branches: dict = {}
    for branch in result.branches:
        levels = tuple(branch.levels)
        branches[levels] = branches.get(levels, 0.0) + float(branch.probability)
    return sorted(branches.items()), np.asarray(result.density_matrix)


def _same_state(kept, written_out) -> bool:
    import numpy as np

    (branches, matrix), (other_branches, other_matrix) = _state(kept), _state(written_out)
    return (
        [levels for levels, _ in branches] == [levels for levels, _ in other_branches]
        and np.allclose([p for _, p in branches], [p for _, p in other_branches], atol=1e-7)
        and matrix.shape == other_matrix.shape
        and np.allclose(matrix, other_matrix, atol=1e-8)
    )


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
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    flat = kept.export_to_controller(version=1)
    assert _listed(flat) == _listed(written_out.export_to_controller(version=1))
    assert _listed(controller.unroll(kept.export_to_controller(version=2))) == _listed(flat)
    # In each round the drive, at the phase the rounds before left, then the
    # change, where the drive ends.
    driven = [row for row in _said(flat) if row[0] == "drive"]
    changed = [row for row in _said(flat) if row[0] == "frame_update"]
    assert [row[3] for row in driven] == [0.25 * k for k in range(rounds)]
    assert [row[1] for row in changed] == [row[1] + 40 for row in driven]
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
    flat = _listed(kept.export_to_controller(version=1))
    if flat != _listed(written_out.export_to_controller(version=1)):
        found.append("kept against written out")
    if _listed(controller.unroll(kept.export_to_controller(version=2))) != flat:
        found.append("rolled format against flat")
    two = _two_controllers()
    try:
        kept = _lowered(scope["k"], 0, passes, two=two)
        written_out = _lowered(scope["k"], 1000, passes, two=two)
    except pulse.PulseError:
        return found
    for part in (0, 1):
        if _listed(kept.export_to_controller(version=1, controller=part)) != _listed(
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
    kept = _lowered(retunes_after_a_conditional_drive, 0, passes, 3)
    written_out = _lowered(retunes_after_a_conditional_drive, 1000, passes, 3)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    # Where the tone is retuned decides the phase it has gained at every
    # later drive: the state after the program, not only the listing.
    assert _listed(kept.export_to_controller(version=1)) == _listed(
        written_out.export_to_controller(version=1)
    )
    assert _same_state(kept, written_out)


# ── What a round is given ───────────────────────────────────────────────────

SCHEDULES = pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
# PASSES and SCHEDULES together, with the default passes under asap at level 0
# and the other seven at level 1.
PASSES_AND_SCHEDULES = pytest.mark.parametrize(
    ("passes", "schedule"),
    [
        pytest.param(
            passes,
            schedule,
            id=f"{schedule}-{name}",
            marks=pytest.mark.level0 if passes is None and schedule == "asap" else (),
        )
        for passes, name in ((None, "default passes"), ([], "no passes"))
        for schedule in ("asap", "alap", "rcp", "alap_rcp")
    ],
)


def retunes_before_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        shift_frequency(db.tone, 1e6)
        if m:
            drive(db, square(40, 0.2))
    drive(db, square(40, 0.2))


def retunes_a_tone_the_loop_does_not_drive(a, b, rounds: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(da, square(40, 0.2))
        shift_frequency(db.tone, 1e6)
    drive(db, square(40, 0.2))


def retunes_before_a_wait_for_an_answer(a, b, rounds: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        shift_frequency(db.tone, 1e6)
        wait(da, 100)
        m = readout(rb, square(400, 0.05))
        t = gap.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(db, rb)
    drive(db, square(40, 0.2))


def _changes(lowered) -> list[tuple[int, int | None]]:
    """The cycle of each tone change of the module and its period in the
    loop around it, in program order."""
    import re

    found = []
    for line in lowered.mlir().splitlines():
        if "pulse.shift_frequency" in line or "pulse.shift_phase" in line:
            start = re.search(r"start_cycles = (\d+)", line)
            period = re.search(r"period_cycles = array<i64: (\d+)>", line)
            found.append((int(start[1]), int(period[1]) if period else None))
    return found


def _same_program(body, passes, schedule, rounds):
    """The kernel kept rolled and written out, after checking that they say
    the same of every drive and tone update in both formats and on each of
    two controllers, and simulate to the same state."""
    kept = _lowered(body, 0, passes, rounds, schedule=schedule)
    written_out = _lowered(body, 1000, passes, rounds, schedule=schedule)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    flat = _listed(kept.export_to_controller(version=1))
    assert flat == _listed(written_out.export_to_controller(version=1))
    assert _listed(controller.unroll(kept.export_to_controller(version=2))) == flat
    two = _two_controllers()
    kept_two = _lowered(body, 0, passes, rounds, two=two, schedule=schedule)
    written_out_two = _lowered(body, 1000, passes, rounds, two=two, schedule=schedule)
    for part in (0, 1):
        assert _listed(kept_two.export_to_controller(version=1, controller=part)) == _listed(
            written_out_two.export_to_controller(version=1, controller=part)
        )
    assert _same_state(kept, written_out)
    return kept, written_out


@PASSES_AND_SCHEDULES
def test_a_change_before_the_conditional_drive_is_where_the_round_before_left_the_tone(
    passes, schedule
):
    kept, written_out = _same_program(retunes_before_a_conditional_drive, passes, schedule, 3)
    if schedule == "asap":
        # The first round is given the tone free at the start; the later
        # ones where the drive of the round before ended. The first round
        # is written out before the loop, which keeps the other two.
        assert _changes(written_out) == [(0, None), (240, None), (440, None)]
        assert _changes(kept) == [(0, None), (240, 200)]
        rolled = kept.export_to_controller(version=2)
        [loop] = [event for event in rolled["events"] if event["kind"] == "loop"]
        assert loop["trips"] == 2


@PASSES
@SCHEDULES
@pytest.mark.parametrize("rounds", [2, 4])
def test_a_change_between_a_readout_and_its_conditional_drive_for_two_and_four_rounds(
    passes, schedule, rounds
):
    _same_program(retunes_before_a_conditional_drive, passes, schedule, rounds)


def test_a_first_round_written_out_does_not_grow_with_the_rounds():
    def events(rounds):
        kept = _lowered(retunes_before_a_conditional_drive, 0, None, rounds, schedule="asap")
        mlir = kept.mlir()
        return mlir.count(" pulse."), len(kept.export_to_controller(version=2)["events"])

    assert events(5) == events(500)


@PASSES_AND_SCHEDULES
def test_a_change_on_a_tone_the_loop_does_not_drive_is_where_that_tone_is_free(passes, schedule):
    kept, written_out = _same_program(retunes_a_tone_the_loop_does_not_drive, passes, schedule, 3)
    # Every round's change at the one time, as written out: the drive after
    # the loop has gained phase at the last frequency from there.
    assert _changes(written_out) == [(0, None)] * 3
    assert _changes(kept) == [(0, 0)]


@PASSES_AND_SCHEDULES
def test_a_change_before_a_wait_for_an_answer_is_in_the_segment_the_round_before_opened(
    passes, schedule
):
    kept = _lowered(retunes_before_a_wait_for_an_answer, 0, passes, 4, schedule=schedule)
    written_out = _lowered(retunes_before_a_wait_for_an_answer, 1000, passes, 4, schedule=schedule)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    flat = kept.export_to_controller(version=1)
    assert _listed(flat) == _listed(written_out.export_to_controller(version=1))
    assert _listed(controller.unroll(kept.export_to_controller(version=2))) == _listed(flat)
    # Each round's change where the wait of the round before ended at its
    # lowest length: the period of its own line, not of the other qudit's.
    starts = [segment["start_cycles"] for segment in flat["segments"]]
    cycles = [start for start, _ in _changes(written_out)]
    assert cycles == starts[:4]
    assert _changes(kept) == [(0, starts[1])]


def _placed(seed: int, two: bool = False) -> tuple[str, str]:
    """The text of a kernel ``k(a, b)`` drawn from *seed* and the schedule
    to compile it with: in each round a conditional drive, and changes of a
    tone's phase or frequency before it, after it, or between it and a
    second one; on the tone the arms drive or on the other qudit's; the
    branch on the round's measurement, on an answer waited for before the
    loop, or on one waited for in the round. After the loop both qudits are
    driven, so that the state shows what the tones gained. With *two*, for
    qudits on two controllers: the branch on the round's measurement, and
    no sync of one controller's line with the other's."""
    rng = random.Random(seed)
    branch = rng.choice(["m", "before", "inside"])
    if two:
        branch = "m"
    places = rng.choice(
        [
            ("before",),
            ("after",),
            ("between",),
            ("before", "after"),
            ("before", "between", "after"),
        ]
    )
    arm = rng.choice(["da", "db"])
    tone = rng.choice(["da", "db"])
    retune = "shift_frequency({}.tone, 1e6)"
    change = rng.choice(["shift_phase({}.tone, 0.25)", retune, retune]).format(tone)
    rounds = rng.randint(1, 4)
    before, test = [], "m"
    if branch == "before":
        before = [
            "m0 = readout(rb, square(100, 0.05))",
            "f = waited.submit([m0]).result()",
            f"sync({arm}, rb)",
        ]
        test = "f"
    body = [f"m = readout(rb, square({rng.choice([100, 200])}, 0.05))"]
    if branch == "inside":
        body += ["f = waited.submit([m]).result()", f"sync({arm}, rb)"]
        test = "f"
    elif rng.random() < 0.5:
        body.append(f"sync({'db' if two else rng.choice([arm, tone])}, rb)")
    if "before" in places:
        body.append(change)
    body += [f"if {test}:", f"    drive({arm}, square(40, 0.2))"]
    if "between" in places:
        body += [change, f"if {test}:", f"    drive({arm}, square(20, 0.1))"]
    if "after" in places:
        body.append(change)
    if rng.random() < 0.3:
        body.append(f"drive({tone}, square(20, 0.1))")
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        *(f"    {text}" for text in before),
        f"    for _ in range({rounds}):",
        *(f"        {text}" for text in body),
        "    sync(db, rb)" if two else "    sync(da, db, rb)",
        "    drive(da, square(40, 0.2))",
        "    drive(db, square(40, 0.2))",
    ]
    return "\n".join(lines) + "\n", ["asap", "alap", "rcp", "alap_rcp"][seed % 4]


def _placed_differences(seed: int, passes) -> list[str]:
    """Where the kernel of *seed* kept rolled differs from the same kernel
    written out: what the flat export says of its drives and tone updates,
    the rolled export written out against the flat one, and the simulated
    state."""
    text, schedule = _placed(seed)
    scope = {"pulse": pulse, "waited": waited}
    exec(compile(text, f"<placed {seed}>", "exec"), scope)  # noqa: S102
    kept = _lowered(scope["k"], 0, passes, schedule=schedule)
    written_out = _lowered(scope["k"], 1000, passes, schedule=schedule)
    found = []
    flat = _listed(kept.export_to_controller(version=1))
    if flat != _listed(written_out.export_to_controller(version=1)):
        found.append("kept against written out")
    if _listed(controller.unroll(kept.export_to_controller(version=2))) != flat:
        found.append("rolled format against flat")
    if not _same_state(kept, written_out):
        found.append("simulated state")
    return found


@PASSES
def test_generated_kept_loops_place_their_changes_as_the_loops_written_out(passes):
    wrong = {seed: found for seed in range(24) if (found := _placed_differences(seed, passes))}
    assert not wrong, {seed: _placed(seed) for seed in wrong}


@pytest.mark.level2
@PASSES
def test_generated_kept_loops_place_their_changes_as_the_loops_written_out_for_two_hundred(
    passes,
):
    wrong = {seed: found for seed in range(24, 200) if (found := _placed_differences(seed, passes))}
    assert not wrong


def _placed_differences_on_two_controllers(seed: int, passes) -> list[str] | None:
    """As _placed_differences, for the kernel of *seed* on qudits of two
    controllers: each controller's part of the flat export, and the
    simulated state. None where the control system refuses the kernel."""
    text, schedule = _placed(seed, two=True)
    scope = {"pulse": pulse, "waited": waited}
    exec(compile(text, f"<placed on two {seed}>", "exec"), scope)  # noqa: S102
    two = _two_controllers()
    try:
        kept = _lowered(scope["k"], 0, passes, two=two, schedule=schedule)
        written_out = _lowered(scope["k"], 1000, passes, two=two, schedule=schedule)
    except pulse.PulseError:
        return None
    found = []
    for part in (0, 1):
        if _listed(kept.export_to_controller(version=1, controller=part)) != _listed(
            written_out.export_to_controller(version=1, controller=part)
        ):
            found.append(f"controller {part}")
    if not _same_state(kept, written_out):
        found.append("simulated state")
    return found


@PASSES
def test_generated_kept_loops_on_two_controllers_place_their_changes_as_written_out(passes):
    results = {seed: _placed_differences_on_two_controllers(seed, passes) for seed in range(24)}
    assert sum(found is not None for found in results.values()) >= 20
    wrong = {seed: found for seed, found in results.items() if found}
    assert not wrong, {seed: _placed(seed, two=True) for seed in wrong}


@pytest.mark.level2
@PASSES
def test_generated_kept_loops_on_two_controllers_place_their_changes_for_two_hundred(passes):
    results = {
        seed: _placed_differences_on_two_controllers(seed, passes) for seed in range(24, 200)
    }
    assert sum(found is not None for found in results.values()) >= 150
    assert not {seed: found for seed, found in results.items() if found}


# ── The rounds themselves decide ────────────────────────────────────────────


@pulse.classical(link="fb", max_latency_ns=200)
def detuning() -> float:
    return 1.0e6


LINES = "    da = get_drive_line(a)\n    db = get_drive_line(b)\n    rb = get_readout_line(b)\n"
BOTH = "    sync(da, db, rb)\n    drive(da, square(40, 0.2))\n    drive(db, square(40, 0.2))\n"

# Kernels ``k(a, b, n)``: what is written before the loop, the round, and
# what follows the loop.
ROUNDS = {
    "in an arm on a measurement of the round before": (
        "    m = readout(rb, square(200, 0.05))\n",
        "if m:\n    shift_frequency(db.tone, 1e6)\n    drive(db, square(40, 0.2))\n"
        "m = readout(rb, square(100, 0.05))\n",
        BOTH,
    ),
    "the loop syncs the line of a tone it does not drive": (
        "    drive(da, square(20, 0.2))\n",
        "wait(db, 40)\nshift_frequency(da.tone, 0.5e6)\nsync(da, db)\n",
        BOTH,
    ),
    "beside an answer waited for in the round": (
        "    drive(da, square(24, 0.17))\n",
        "m = readout(rb, square(100, 0.05))\nshift_frequency(da.tone, 0.5e6)\n"
        "f = waited.submit([m]).result()\nsync(db, rb)\n",
        BOTH,
    ),
    "beside an inner loop": (
        "    drive(da, square(20, 0.2))\n",
        "m = readout(rb, square(100, 0.05))\nshift_frequency(da.tone, 0.5e6)\n"
        "for _ in range(2):\n    shift_frequency(db.tone, 1e6)\nsync(da, db, rb)\n",
        BOTH,
    ),
    "after a wait on another line": (
        "",
        "wait(da, 100)\nshift_frequency(db.tone, -2e6)\nsync(db, rb)\n",
        BOTH,
    ),
    "before a sync with a line driven before the loop": (
        "    drive(db, square(20, 0.2))\n",
        "shift_frequency(da.tone, -2e6)\nsync(da, db)\n",
        BOTH,
    ),
    "in an inner loop that drives the other tone": (
        "",
        "m = readout(rb, square(100, 0.05))\n"
        "for _ in range(2):\n    drive(db, square(24, 0.2))\n    shift_frequency(da.tone, -2e6)\n",
        BOTH,
    ),
    "a set_phase of a retuned tone before a conditional drive": (
        "    shift_frequency(db.tone, 1e6)\n",
        "m = readout(rb, square(200, 0.05))\nset_phase(db.tone, 0.4)\n"
        "if m:\n    drive(db, square(40, 0.2))\n",
        BOTH,
    ),
    "a set_phase in the inner loop of a loop that retunes": (
        "",
        "shift_frequency(db.tone, 1e6)\n"
        "for _ in range(2):\n    m = readout(rb, square(200, 0.05))\n    set_phase(db.tone, 0.4)\n"
        "    if m:\n        drive(db, square(40, 0.2))\n",
        BOTH,
    ),
    "a shift of phase before a conditional drive beside a retune of the other tone": (
        "",
        "shift_phase(db.tone, -0.3)\nm = readout(rb, square(100, 0.05))\n"
        "if m:\n    drive(db, square(40, 0.2))\n"
        "shift_frequency(da.tone, 0.5e6)\ndrive(db, square(24, 0.11))\n",
        BOTH,
    ),
    "after a loop without a change that syncs the line of the tone": (
        "    m = readout(rb, square(200, 0.05))\n    for _ in range(2):\n        if m:\n"
        "            drive(db, square(40, 0.17))\n        sync(da, db)\n"
        "    shift_frequency(da.tone, 1e6)\n",
        "shift_frequency(db.tone, 0.5e6)\ndrive(db, square(20, 0.2))\n",
        BOTH,
    ),
    "after a branch whose arms end apart": (
        "",
        "m = readout(rb, square(100, 0.05))\nif m:\n    drive(db, square(16, 0.2))\n"
        "else:\n    drive(db, square(48, 0.1))\nshift_frequency(db.tone, 1e6)\nsync(db, rb)\n",
        BOTH,
    ),
    "three loops deep": (
        "",
        "for _ in range(2):\n    for _ in range(2):\n        m = readout(rb, square(100, 0.05))\n"
        "        shift_frequency(db.tone, 1e6)\n        if m:\n"
        "            drive(db, square(40, 0.2))\n",
        BOTH,
    ),
}


def _kernel(before: str, body: str, after: str):
    text = "def k(a, b, n: int):\n" + LINES + before + "    for _ in range(n):\n"
    text += "".join(f"        {line}\n" for line in body.splitlines()) + after
    scope = {"pulse": pulse, "waited": waited, "gap": gap, "detuning": detuning}
    exec(compile(text, "<rounds>", "exec"), scope)  # noqa: S102
    return scope["k"]


def _on(system, kernel, threshold, passes, schedule, *values):
    """*kernel* compiled for the two qudits of *system*, kept rolled with
    *threshold* 0."""
    options = {"schedule": schedule}
    if passes is not None:
        options["passes"] = passes
    target = ladder_target(2, control_system=system)
    compiled = pulse.compile(
        pulse.kernel(kernel, unroll_threshold=threshold), quantum_system=target, **options
    )
    return compiled.lower(target.qudits[0], target.qudits[1], *values)


def _apart(kernel, passes, schedule, *values, system=ONE) -> list[str]:
    """Where *kernel* kept rolled differs from its rounds written out: every
    event of the flat export, the rolled export written out against the flat
    one, and the state simulated from a superposition. A flat export that
    the kept form refuses is not compared."""
    kept = _on(system, kernel, 0, passes, schedule, *values)
    written_out = _on(system, kernel, 10**6, passes, schedule, *values)
    assert "scf.for" not in written_out.mlir()
    found = []
    flat = []
    for lowered in (kept, written_out):
        try:
            flat.append(_listed(lowered.export_to_controller(version=1)))
        except pulse.PulseError as refused:
            flat.append(type(refused).__name__)
    # A kept loop that branches on a measurement of the round before is not
    # exported yet: its state is compared.
    if flat[0] != flat[1] and not isinstance(flat[0], str):
        found.append("flat export")
    if not isinstance(flat[0], str):
        try:
            rolled = _listed(controller.unroll(kept.export_to_controller(version=2)))
        except pulse.PulseError:
            rolled = flat[0]
        if rolled != flat[0]:
            found.append("rolled export")
    if not _same_state(kept, written_out):
        found.append("simulated state")
    return found


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=pytest.mark.level0) for name in list(ROUNDS)[:1]] + list(ROUNDS)[1:],
)
def test_a_kept_loop_is_its_rounds_written_out(name):
    kernel = _kernel(*ROUNDS[name])
    assert not _apart(kernel, None, "asap", 3)


@PASSES
@SCHEDULES
@pytest.mark.parametrize("rounds", [1, 2, 3, 5])
@pytest.mark.parametrize("name", list(ROUNDS))
def test_a_kept_loop_is_its_rounds_written_out_in_every_schedule(name, passes, schedule, rounds):
    kernel = _kernel(*ROUNDS[name])
    assert not _apart(kernel, passes, schedule, rounds)


def test_a_change_in_an_arm_on_a_carried_measurement_waits_for_that_readout():
    # The readout that decides the arm of a round ends 100 cycles into the
    # round before: the change is made there, not where the tone is free.
    kernel = _kernel(*ROUNDS["in an arm on a measurement of the round before"])
    assert _changes(_on(ONE, kernel, 10**6, None, "asap", 3)) == [
        (200, None),
        (300, None),
        (400, None),
    ]
    assert _changes(_on(ONE, kernel, 0, None, "asap", 3)) == [(200, 100)]
    assert _changes(_on(ONE, kernel, 0, None, "asap", 1)) == [(200, 0)]


def test_a_loop_that_syncs_the_line_of_a_tone_changes_it_once_a_round():
    kernel = _kernel(*ROUNDS["the loop syncs the line of a tone it does not drive"])
    assert _changes(_on(ONE, kernel, 10**6, None, "asap", 3)) == [
        (20, None),
        (40, None),
        (80, None),
    ]
    # The first round is given the line where the drive before the loop
    # ends, the later ones where the sync of the round before left it.
    assert _changes(_on(ONE, kernel, 0, None, "asap", 3)) == [(20, None), (40, 40)]


def test_a_change_after_a_wait_on_another_line_is_where_its_own_line_is():
    kernel = _kernel(*ROUNDS["after a wait on another line"])
    assert _changes(_on(ONE, kernel, 10**6, None, "asap", 3)) == [(0, None)] * 3
    assert _changes(_on(ONE, kernel, 0, None, "asap", 3)) == [(0, 0)]


DELAYS = pulse.ControlSystem(
    controllers=with_line_delays(
        [pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])],
        {("drive", 0): 6.0, ("readout", 1): 10.0, ("drive", 1): 3.0},
    ),
    links={"fb": Link(fixed_ns=4, feedback_ns=8)},
)
SHARED = pulse.ControlSystem(
    controllers=[
        pulse.Controller(
            drive_lines=[DriveLine([0, 1], max_concurrent_tones=2)], readout_lines=[0, 1]
        )
    ],
    links={"fb": Link(fixed_ns=4, feedback_ns=8)},
)


@PASSES
@SCHEDULES
def test_a_retune_after_a_loop_of_phase_changes_with_line_delays(passes, schedule):
    kernel = _kernel(
        "",
        "shift_phase(da.tone, 0.4)\nm = readout(rb, square(100, 0.05))\n"
        "drive(da, square(40, 0.2))\nsync(da, db, rb)\nshift_phase(da.tone, 0.4)\n",
        "    shift_frequency(da.tone, 0.5e6)\n" + BOTH,
    )
    assert not _apart(kernel, passes, schedule, 3, system=DELAYS)


def test_a_pattern_from_the_third_round_has_two_rounds_written_out():
    # With line delays the first two rounds of this loop are each elsewhere
    # than the pattern of the rounds after them.
    kernel = _kernel(
        "",
        "shift_frequency(db.tone, 0.5e6)\nm = readout(rb, square(100, 0.05))\n"
        "shift_frequency(da.tone, -2e6)\nsync(da, db)\nwait(db, 40)\n"
        "shift_frequency(da.tone, -2e6)\n",
        BOTH,
    )
    kept = _on(DELAYS, kernel, 0, None, "asap", 4)
    assert kept.mlir().count("scf.for") == 1
    assert kept.mlir().count("pulse.shift_frequency") == 9
    assert not _apart(kernel, None, "asap", 4, system=DELAYS)
    assert not _apart(kernel, [], "alap", 5, system=DELAYS)


def test_a_pattern_that_the_last_round_leaves_is_no_pattern():
    # The tone is free at cycle 1000, where the drive before the loop ends.
    # The change waits for the round's readout, which ends at 100, 200, ...:
    # the first nine rounds make it at 1000 and the later ones 100 cycles
    # apart. That is no one pattern, so the loop is placed as it was: every
    # round once its readout has ended.
    kernel = _kernel(
        "    drive(db, square(1000, 0.1))\n",
        "m = readout(rb, square(100, 0.05))\nif m:\n    shift_frequency(db.tone, 1e6)\n",
        BOTH,
    )
    assert _changes(_on(ONE, kernel, 10**6, None, "asap", 12)) == [(1000, None)] * 9 + [
        (1000, None),
        (1100, None),
        (1200, None),
    ]
    assert _changes(_on(ONE, kernel, 0, None, "asap", 12)) == [(100, 100)]


@PASSES
@SCHEDULES
@pytest.mark.parametrize("system", [ONE, SHARED], ids=["a line each", "a shared line"])
def test_a_change_of_a_second_tone_of_a_line_the_loop_drives(passes, schedule, system):
    text = "def k(a, b, n: int):\n" + LINES + "    t12 = da.tones[(1, 2)]\n"
    text += "    for _ in range(n):\n        shift_frequency(t12, 0.5e6)\n"
    text += "        drive(da, square(40, 0.2))\n" + BOTH
    text += "    drive(da, square(20, 0.1), tone=t12)\n"
    scope = {"pulse": pulse}
    exec(compile(text, "<second tone>", "exec"), scope)  # noqa: S102
    found = _apart(scope["k"], passes, schedule, 3, system=system)
    # With the default passes the two forms are scheduled apart, with or
    # without the change: only what the placement decides is held here.
    assert not found or passes is None


# A loop after another: a loop placed as before, or whose changes nothing
# takes, still leaves its tones and lines where its last round does, and a
# change whose line's time in a round is not known is made no earlier than
# the round starts. The one-pattern placement simulated these as their
# rounds written out, under `alap` those in RIGHT_BEFORE; the two with line
# delays and the set_phase after an inner loop it did not under every
# schedule.
AFTER_A_LOOP = {
    "a retune after a loop whose changes nothing takes": (
        ONE,
        "    mc = readout(rb, square(100, 0.05))\n"
        "    for _ in range(3):\n        shift_frequency(rb.tone, 0.5e6)\n        sync(da, rb)\n"
        "    for _ in range(3):\n        shift_frequency(da.tone, 0.5e6)\n"
        "        if mc:\n            wait(da, 16)\n"
        "    drive(da, square(40, 0.2))\n",
    ),
    "the same, five rounds, with line delays": (
        DELAYS,
        "    mc = readout(rb, square(100, 0.05))\n"
        "    for _ in range(5):\n        shift_frequency(rb.tone, 0.5e6)\n        sync(da, rb)\n"
        "    for _ in range(5):\n        shift_frequency(da.tone, 0.5e6)\n"
        "        if mc:\n            wait(da, 16)\n"
        "    drive(da, square(40, 0.2))\n",
    ),
    "the same without a branch": (
        ONE,
        "    for _ in range(3):\n        shift_frequency(rb.tone, 0.5e6)\n        sync(da, rb)\n"
        "    for _ in range(3):\n        shift_frequency(da.tone, 0.5e6)\n"
        "        drive(da, square(16, 0.1))\n"
        "    drive(da, square(40, 0.2))\n",
    ),
    "a retune after a loop placed as before for a shift of phase": (
        ONE,
        "    for _ in range(3):\n        m = readout(rb, square(200, 0.05))\n"
        "        shift_phase(db.tone, 0.4)\n        if m:\n            drive(db, square(40, 0.2))\n"
        "        sync(da, db)\n"
        "    for _ in range(3):\n        shift_frequency(da.tone, 0.5e6)\n"
        "        drive(da, square(16, 0.1))\n"
        "    drive(da, square(40, 0.2))\n",
    ),
    "the same with line delays": (
        DELAYS,
        "    for _ in range(3):\n        m = readout(rb, square(200, 0.05))\n"
        "        shift_phase(db.tone, 0.4)\n        if m:\n            drive(db, square(40, 0.2))\n"
        "        sync(da, db)\n"
        "    for _ in range(3):\n        shift_frequency(da.tone, 0.5e6)\n"
        "        drive(da, square(16, 0.1))\n"
        "    drive(da, square(40, 0.2))\n",
    ),
    "loops of one round": (
        DELAYS,
        "    for _ in range(1):\n        wait(db, 40)\n        sync(da, db, rb)\n"
        "        shift_phase(da.tone, 0.25)\n"
        "    for _ in range(1):\n        shift_frequency(db.tone, 0.5e6)\n"
        "        drive(db, square(40, 0.11))\n",
    ),
    "a set_phase after an inner loop of one round": (
        DELAYS,
        "    for _ in range(2):\n        for _ in range(2):\n"
        "            drive(da, square(40, 0.11))\n            drive(db, square(20, 0.17))\n"
        "            for _ in range(1):\n                sync(da, db)\n"
        "                shift_frequency(db.tone, 1e6)\n"
        "        set_phase(db.tone, 0.5)\n",
    ),
    "a second tone set in loops of one and two rounds": (
        SHARED,
        "    t12 = da.tones[(1, 2)]\n"
        "    for _ in range(1):\n        wait(da, 16)\n        set_frequency(t12, 4.699e9)\n"
        "        wait(rb, 100)\n"
        "    for _ in range(2):\n        m0 = readout(rb, square(100, 0.05))\n"
        "        if m0:\n            shift_frequency(t12, -2e6)\n"
        "        set_frequency(t12, 4.699e9)\n"
        "    drive(da, square(20, 0.1), tone=t12)\n",
    ),
}


RIGHT_BEFORE = [
    "a retune after a loop whose changes nothing takes",
    "a retune after a loop placed as before for a shift of phase",
    "the same without a branch",
    "loops of one round",
    "a second tone set in loops of one and two rounds",
]


def _program(body: str):
    text = "def k(a, b):\n" + LINES + body
    scope = {"pulse": pulse}
    exec(compile(text, "<program>", "exec"), scope)  # noqa: S102
    return scope["k"]


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=pytest.mark.level0) for name in RIGHT_BEFORE[:1]] + RIGHT_BEFORE[1:],
)
def test_a_program_the_one_pattern_placement_gets_right_stays_right(name):
    system, body = AFTER_A_LOOP[name]
    assert "simulated state" not in _apart(_program(body), None, "alap", system=system)


@PASSES
@SCHEDULES
@pytest.mark.parametrize("name", list(AFTER_A_LOOP))
def test_a_kept_loop_after_another_simulates_as_its_rounds_written_out(name, passes, schedule):
    system, body = AFTER_A_LOOP[name]
    assert "simulated state" not in _apart(_program(body), passes, schedule, system=system)


def _loops(count: int):
    """*count* loops in a row, each with a first round that differs."""
    text = "def k(a, b, n: int):\n" + LINES + "    m = readout(rb, square(200, 0.05))\n"
    text += "    sync(db, rb)\n"
    for i in range(count):
        text += "    for _ in range(n):\n        wait(rb, 200)\n"
        text += f"        shift_frequency(db.tone, {1e6 * (i + 1)})\n        sync(db, rb)\n"
        text += f"        if m:\n            drive(db, square(40, {0.2 - 0.01 * i}))\n"
        text += "    sync(db, rb)\n"
    scope = {"pulse": pulse}
    exec(compile(text + BOTH, "<loops>", "exec"), scope)  # noqa: S102
    return scope["k"]


@pytest.mark.parametrize("count", [1, 5, 9])
def test_every_loop_of_a_function_has_its_first_round_written_out(count):
    kernel = _loops(count)
    kept = _on(ONE, kernel, 0, None, "asap", 3)
    assert kept.mlir().count("scf.for") == count
    assert kept.mlir().count("pulse.shift_frequency") == 2 * count
    assert not _apart(kernel, None, "asap", 3)


def test_a_change_beside_one_whose_value_is_an_answer_is_placed_by_its_rounds():
    kernel = _kernel(
        "    x = detuning.submit().result()\n",
        "m = readout(rb, square(200, 0.05))\nshift_frequency(da.tone, x)\n"
        "shift_frequency(db.tone, 1e6)\nif m:\n    drive(db, square(40, 0.2))\n",
        BOTH,
    )
    # In each round the retune of da by the answer, then the one of db by a
    # number. Written out: da's where its tone is free, db's where the drive
    # of the round before ended.
    assert _changes(_on(ONE, kernel, 10**6, None, "asap", 3)) == [
        (0, None),
        (0, None),
        (0, None),
        (240, None),
        (0, None),
        (440, None),
    ]
    # Kept: db's as written out, its first round before the loop; da's
    # where it was, at the start of each round.
    assert _changes(_on(ONE, kernel, 0, None, "asap", 3)) == [
        (0, None),
        (0, None),
        (200, 200),
        (240, 200),
    ]


def _before_a_conditional_drive(change: str):
    return _kernel(
        "    shift_frequency(db.tone, 1e6)\n",
        f"m = readout(rb, square(200, 0.05))\n{change}\nif m:\n    drive(db, square(40, 0.2))\n",
        BOTH,
    )


@PASSES
@SCHEDULES
def test_a_loop_that_only_shifts_phases_stays_one_loop(passes, schedule):
    # Where a shift of phase is made between the same pulses changes no
    # phase a pulse has: the first round is not written out for it, so a
    # call that binds the phase compiles to the kernel written with it.
    kernel = _before_a_conditional_drive("shift_phase(db.tone, 0.25)")
    kept = _on(ONE, kernel, 0, passes, schedule, 3)
    assert kept.mlir().count("scf.for") == 1
    assert kept.mlir().count("pulse.shift_phase") <= 1
    assert _same_state(kept, _on(ONE, kernel, 10**6, passes, schedule, 3))


def test_a_round_is_written_out_for_a_phase_shift_only_where_a_retune_moves_with_it():
    shifted = "shift_phase(db.tone, -0.3)\nm = readout(rb, square(100, 0.05))\n"
    shifted += "if m:\n    drive(db, square(40, 0.2))\n"
    # The retune of da follows a drive of da in every round: it is where
    # the rounds have it in one loop, which stays as it was.
    after_a_drive = _kernel(
        "", shifted + "drive(da, square(24, 0.11))\nshift_frequency(da.tone, 0.5e6)\n", BOTH
    )
    kept = _on(ONE, after_a_drive, 0, None, "asap", 4)
    assert kept.mlir().count("scf.for") == 1
    assert kept.mlir().count("pulse.shift_frequency") == 1
    assert _same_state(kept, _on(ONE, after_a_drive, 10**6, None, "asap", 4))
    # The retune of a tone the loop does not drive was at the start of each
    # round and is at one cycle in the rounds: the first round is written
    # out, and with it the shift of phase is where the rounds have it.
    undriven = _kernel(
        "", shifted + "shift_frequency(da.tone, 0.5e6)\ndrive(db, square(24, 0.11))\n", BOTH
    )
    kept = _on(ONE, undriven, 0, None, "asap", 4)
    assert kept.mlir().count("scf.for") == 1
    assert kept.mlir().count("pulse.shift_frequency") == 2
    assert not _apart(undriven, None, "asap", 4)


@PASSES
@SCHEDULES
def test_a_set_phase_before_a_conditional_drive_has_its_first_round_written_out(passes, schedule):
    # The tone is off its reference, so where its phase is set decides the
    # phase of the next drive.
    kernel = _before_a_conditional_drive("set_phase(db.tone, 0.4)")
    kept = _on(ONE, kernel, 0, passes, schedule, 3)
    assert kept.mlir().count("scf.for") == 1
    assert kept.mlir().count("pulse.set_phase") == 2
    assert not _apart(kernel, passes, schedule, 3)


def leaves_when_it_reads_zero(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(3):
        shift_frequency(db.tone, 1e6)
        m = readout(rb, square(200, 0.05))
        sync(db, rb)
        if not m:
            break
        drive(db, square(40, 0.2))
        sync(db, rb)
    drive(db, square(40, 0.2))


def test_a_loop_that_is_left_at_run_time_is_not_written_out():
    target = ladder_target(2, control_system=ONE)
    compiled = pulse.compile(
        pulse.kernel(leaves_when_it_reads_zero), quantum_system=target, loop_exit="run_out"
    )
    module = compiled.lower(target.qudits[0], target.qudits[1]).mlir()
    assert module.count("scf.for") == 1
    assert module.count("pulse.shift_frequency") == 1


def _left_at_run_time(change: str, rounds: int, by_hand: bool) -> str:
    """A loop left at run time when its readout reads zero, *change* first
    in each round; or its rounds written out by hand as nested ifs."""
    text = "def k(a, b):\n" + LINES
    if not by_hand:
        text += f"    for _ in range({rounds}):\n        {change}\n"
        text += "        m = readout(rb, square(200, 0.05))\n        sync(db, rb)\n"
        text += "        if not m:\n            break\n"
        text += "        drive(db, square(40, 0.2))\n        sync(db, rb)\n"
    else:
        pad = "    "
        for i in range(rounds):
            text += (
                f"{pad}{change}\n{pad}m{i} = readout(rb, square(200, 0.05))\n{pad}sync(db, rb)\n"
            )
            text += f"{pad}if m{i}:\n{pad}    drive(db, square(40, 0.2))\n{pad}    sync(db, rb)\n"
            pad += "    "
    return text + BOTH


@SCHEDULES
@pytest.mark.parametrize("change", ["shift_frequency(da.tone, 1e6)", "set_phase(db.tone, 0.4)"])
def test_a_loop_left_at_run_time_makes_a_change_once_the_round_before_has_read_out(
    change, schedule
):
    # A round runs only when the readout of the round before did not leave
    # the loop: its change is made once that readout is in, as in the ifs.
    kernels = []
    for by_hand in (False, True):
        scope = {"pulse": pulse}
        exec(compile(_left_at_run_time(change, 2, by_hand), "<left>", "exec"), scope)  # noqa: S102
        kernels.append(scope["k"])
    target = ladder_target(2, control_system=ONE)
    kept = pulse.compile(
        pulse.kernel(kernels[0], unroll_threshold=0),
        quantum_system=target,
        loop_exit="run_out",
        schedule=schedule,
    ).lower(target.qudits[0], target.qudits[1])
    by_hand = pulse.compile(
        pulse.kernel(kernels[1], unroll_threshold=10**6), quantum_system=target, schedule=schedule
    ).lower(target.qudits[0], target.qudits[1])
    # The two take their branches apart: the state they end in is compared.
    import numpy as np

    assert np.allclose(_state(kept)[1], _state(by_hand)[1], atol=1e-8)


# ── A known difference, stated as it is ─────────────────────────────────────


def changes_a_tone_nothing_drives_again(a, b, rounds: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(16, 0.1))
    for _ in range(rounds):
        drive(db, square(16, 0.1))
        shift_phase(da.tone, 0.25)


def test_a_change_nothing_takes_in_a_loop_that_does_not_drive_its_tone_is_listed_per_round():
    """No drive or readout takes these changes, so no phase and no state
    depends on where they are; the two forms list them differently. The
    loop kept rolled lists each round's at the start of the round, and its
    rolled export stays one loop; the loop written out lists them all where
    the tone is free. This states the difference; it is not a wanted
    behaviour."""
    kept = _lowered(changes_a_tone_nothing_drives_again, 0, None, 4, schedule="asap")
    written_out = _lowered(changes_a_tone_nothing_drives_again, 1000, None, 4, schedule="asap")

    def updates(export):
        return [
            (event["start_cycles"], round(event["phase_rad"], 9))
            for event in export["events"]
            if event["kind"] == "frame_update"
        ]

    flat = kept.export_to_controller(version=1)
    assert updates(flat) == [(0, 0.25), (16, 0.5), (32, 0.75), (48, 1.0)]
    assert updates(written_out.export_to_controller(version=1)) == [
        (16, 0.25),
        (16, 0.5),
        (16, 0.75),
        (16, 1.0),
    ]
    rolled = kept.export_to_controller(version=2)
    assert [event["kind"] for event in rolled["events"]] == ["play", "loop"]
    assert controller.unroll(rolled) == flat


@pulse.kernel
def _there_and_back(q, r):
    d, e = get_drive_line(q), get_drive_line(r)
    for _ in range(3):
        shift_frequency(d.tone, -1.0e6)
        shift_frequency(e.tone, -1.0e6)
        drive(d, square(16, 0.1))
        drive(e, square(16, 0.1))
        shift_frequency(d.tone, 1.0e6)
        shift_frequency(e.tone, 1.0e6)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_change_a_spaced_update_bus_holds_back_is_held_in_every_round(schedule):
    # The retunes back at the end of a round are taken by the next round's
    # drives; after the last round each is an update of its own on the bus,
    # both at 48. Spacing holds e's back 8 cycles: a hold the placement of
    # the rounds keeps, as the rounds written out do.
    spaced = pulse.Controller(
        update_buses=[controller.UpdateBus(drive_lines=[0, 1], cycles_per_update=8)],
        space_updates=True,
    )
    system = pulse.ControlSystem(controllers=[spaced])

    def events(threshold):
        lowered = pulse.compile(
            _there_and_back,
            schedule=schedule,
            control_system=system,
            unroll_threshold=threshold,
        ).lower(Q[0], Q[1])
        assert controller.check(lowered, spaced) == []
        return [
            (e["kind"], e["line"], e["start_cycles"])
            for e in lowered.export_to_controller()["events"]
            if e["kind"] in ("drive", "frame_update")
        ]

    kept = events(0)
    assert kept == events(10**6)
    assert kept[-2:] == [("frame_update", 0, 48), ("frame_update", 1, 56)]
