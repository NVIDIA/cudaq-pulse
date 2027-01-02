# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A frequency change, or a phase set on a detuned tone, in a kept loop whose
lines meet in a sync is made where the loop written out makes it.

A sync in a round joins a line the loop hands from round to round, free where
the round before left it, with lines of this round. The change after it is
made where the sync frees its line, or, before it, where the round before left
the line; its tone runs at the new frequency from there. Made at the next
drive instead, that drive and those after it played with another phase. Here
the kept loop's export is compared with the export of the same loop written
out, under ``asap`` and ``alap``.
"""

from __future__ import annotations

import math
import random
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

from ._exports import written_out_differs

QS = pulse.quantum_system(
    name="synced",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8)
        for i in range(2)
    },
)
POLICIES = ("asap", "alap")
KEPT, WRITTEN_OUT = 0, 10**6
NAMES: dict[str, Any] = {
    "drive": drive,
    "readout": readout,
    "set_frequency": set_frequency,
    "set_phase": set_phase,
    "shift_frequency": shift_frequency,
    "shift_phase": shift_phase,
    "square": square,
    "sync": sync,
    "wait": wait,
    "pulse": pulse,
}

# Two drives in a row have different amplitudes: written out they do not fuse.
PROGRAMS = {
    # The drive line reaches the change through a sync with the readout line.
    "after_a_sync": """\
    drive(d, square(16, 0.1))
    sync(d, r)
    for _ in range(3):
        readout(r, square(200, 0.05))
        sync(d, r)
        shift_frequency(t12, -2.5e6)
        drive(d, square(40, 0.3))
        drive(d, square(40, 0.2), tone=t12)
        sync(d, r)
""",
    "set_after_a_sync": """\
    for _ in range(3):
        readout(r, square(200, 0.05))
        sync(d, r)
        set_frequency(t12, 4.6984734685e9)
        drive(d, square(40, 0.3))
        drive(d, square(40, 0.2), tone=t12)
        sync(d, r)
""",
    # The first round makes the change where the line came into the loop, the
    # rest where the round before left it, before the round's sync.
    "phase_set_before_a_sync": """\
    set_frequency(e.tone, 5.0929484849568615e9)
    drive(d, square(80, 0.1))
    sync(d, r, e)
    for _ in range(3):
        set_phase(e.tone, 1.0)
        readout(s, square(520, 0.05))
        sync(e, s)
        drive(e, square(80, 0.3))
        sync(e, s)
    drive(e, square(80, 0.2))
""",
    # The line only meets others in the inner loop, never plays there.
    "through_an_inner_loop": """\
    for _ in range(3):
        for _ in range(2):
            readout(r, square(24, 0.05))
            sync(d, r)
        shift_frequency(t12, 1e6)
        drive(d, square(40, 0.3))
        drive(d, square(40, 0.2), tone=t12)
""",
    "in_an_inner_loop": """\
    drive(d, square(48, 0.1))
    for _ in range(3):
        drive(e, square(24, 0.1))
        for _ in range(2):
            sync(d, e)
            shift_frequency(t12, 1e6)
            drive(e, square(40, 0.3))
            drive(d, square(24, 0.2))
            drive(d, square(24, 0.25), tone=t12)
""",
    # The line is later than the tone in every round after the first alone.
    "line_later_past_the_first_round": """\
    for _ in range(3):
        shift_frequency(t12, 1e6)
        for _ in range(2):
            if readout(r, square(24, 0.05)):
                wait(d, 20)
        readout(r, square(24, 0.05))
        readout(r, square(16, 0.07))
""",
    # One round: the lines are free where they came into the loop.
    "one_round": """\
    for _ in range(1):
        readout(r, square(40, 0.05))
        sync(r, d)
        shift_frequency(t12, 1e6)
    wait(d, 8)
    drive(d, square(8, 0.01))
""",
}


def _lowered(body: str, threshold: int, policy: str) -> pulse.ScheduledKernel:
    source = (
        "def k(q, p):\n"
        "    r, s = get_readout_line(q), get_readout_line(p)\n"
        "    d, e = get_drive_line(q), get_drive_line(p)\n"
        "    t12 = d.tones[(1, 2)]\n"
        f"{body}"
        "    drive(d, square(16, 0.45))\n"
        "    drive(d, square(16, 0.4), tone=t12)\n"
        "    drive(e, square(16, 0.45))\n"
    )
    names = dict(NAMES, get_drive_line=get_drive_line, get_readout_line=get_readout_line)
    exec(compile(source, "<synced>", "exec"), names)  # noqa: S102
    kernel = pulse.kernel(unroll_threshold=threshold)(names["k"])
    return pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits[:2])


def _events(body: str, threshold: int, policy: str) -> list[dict]:
    lowered = _lowered(body, threshold, policy)
    said = ("kind", "line", "start_cycles", "duration_cycles", "frequency_hz", "phase_rad")
    pulses = [
        {key: event[key] for key in said}
        for event in lowered.export_to_controller()["events"]
        if event["kind"] in ("drive", "readout")
    ]
    return sorted(pulses, key=lambda e: (e["start_cycles"], e["line"], e["kind"]))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_a_kept_loop_with_syncs_plays_as_written_out(name: str, policy: str) -> None:
    body = PROGRAMS[name]
    written = _events(body, WRITTEN_OUT, policy)
    assert all(event["phase_rad"] is not None for event in written)
    assert not written_out_differs(written, _events(body, KEPT, policy))
    # Kept, not written out: a loop written out would pass the comparison
    # above whatever the kept placement does.
    assert _lowered(body, KEPT, policy).timing.loops


# A phase shift after a sync of its line, right after a frequency change of
# its tone. Written out, the sync waits for no busier line and every change
# is at the start of its round; kept, the phase shift is made a round late.
# Not placed yet: the kept placement does not show that the sync frees the
# line no later than before it (wrong on main too).
PHASE_AFTER_A_SYNC_OF_ITS_LINE = """\
    for _ in range(3):
        shift_frequency(e.tone, -3e6)
        sync(r, e)
        shift_phase(e.tone, 0.3)
        readout(s, square(72, 0.05))
"""

# The same after a sync that waits for a busy line: the phase shift is made
# where the sync frees its line, not with the frequency change before it.
PHASE_AFTER_A_SYNC_THAT_WAITS = """\
    shift_phase(d.tone, 0.3)
    for _ in range(3):
        sync(e, r)
        drive(e, square(20, 0.25))
        drive(e, square(8, 0.15))
        for _ in range(2):
            shift_frequency(d.tone, -3e5)
            sync(e, d)
            shift_phase(d.tone, 0.3)
            if readout(r, square(24, 0.05)):
                wait(e, 8)
"""


@pytest.mark.xfail(strict=True, reason="a phase shift after a sync is made a round late")
@pytest.mark.parametrize("policy", POLICIES)
def test_a_phase_shift_after_a_sync_of_its_line_plays_as_written_out(policy: str) -> None:
    body = PHASE_AFTER_A_SYNC_OF_ITS_LINE
    assert _lowered(body, KEPT, policy).timing.loops
    assert not written_out_differs(_events(body, WRITTEN_OUT, policy), _events(body, KEPT, policy))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_phase_shift_after_a_sync_that_waits_plays_as_written_out(policy: str) -> None:
    body = PHASE_AFTER_A_SYNC_THAT_WAITS
    # Under asap the loop stays kept; under alap its rounds are written out.
    if policy == "asap":
        assert _lowered(body, KEPT, policy).timing.loops
    assert not written_out_differs(_events(body, WRITTEN_OUT, policy), _events(body, KEPT, policy))


# A loop that states its period, a frequency set of t12 in an inner loop of
# one round: each round plays t12 at the same place in its 1200 cycles.
STATED_PERIOD = """\
    for _ in range({rounds}):
        pulse.round_period(1200)
        drive(d, square(40, 0.2), tone=t12)
        for _ in range(5):
            for _ in range(1):
                sync(r, s)
                set_frequency(t12, 4700200000.0)
            readout(s, square(24, 0.05))
            sync(d, r)
        shift_frequency(e.tone, -3e6)
"""


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("rounds", [2, 3, 6])
def test_a_stated_period_loop_keeps_its_rounds_apart(rounds: int, policy: str) -> None:
    # Compiled, not refused: each round's first drive of t12 is 1200 cycles
    # after the one before, and from the second round on t12 is 200 kHz off
    # its 4.7 GHz frame all round, so each is 2 pi 200 kHz 1200 cycles further
    # on. (The loop written out cannot state its period, so it is not the
    # reference.)
    events = _events(STATED_PERIOD.format(rounds=rounds), KEPT, policy)
    firsts = [event for event in events if event["duration_cycles"] == 40]
    assert [event["start_cycles"] for event in firsts] == [1200 * k for k in range(rounds)]
    step = 2 * math.pi * 200e3 * 1200 / (QS.clock_ghz * 1e9)
    for before, after in zip(firsts[1:-1], firsts[2:], strict=True):
        turned = math.remainder(after["phase_rad"] - before["phase_rad"], 2 * math.pi)
        assert turned == pytest.approx(step, abs=1e-9)


def test_the_change_is_made_where_the_sync_frees_its_line() -> None:
    """The phase itself, so the test does not rest on the loop written out: the
    tone runs 2.5 MHz low for the 40 cycles (20 ns) from the sync to its drive."""
    first = next(
        event
        for event in _events(PROGRAMS["after_a_sync"], KEPT, "asap")
        if event["frequency_hz"] == 4.7e9 - 2.5e6
    )
    assert first["start_cycles"] == 256
    assert first["phase_rad"] == pytest.approx(-0.3141592653589793, abs=1e-12)


CHANGES = (
    "shift_frequency({}, 1e6)",
    "shift_frequency({}, -3e6)",
    "shift_phase({}, 0.3)",
    "set_phase({}, 0.7)",
)


def _statement(rng: random.Random, indent: str, depth: int) -> list[str]:
    draw = rng.random()
    if draw < 0.3:
        return [indent + rng.choice(CHANGES).format(rng.choice(("d.tone", "e.tone", "t12")))]
    if draw < 0.55:
        line, tone = rng.choice((("d", "d.tone"), ("d", "t12"), ("e", "e.tone")))
        return [
            f"{indent}drive({line}, square(16, 0.1), tone={tone})",
            f"{indent}drive({line}, square({rng.choice((8, 40))}, 0.2), tone={tone})",
        ]
    if draw < 0.75:
        return [
            f"{indent}sync({', '.join(rng.sample(('d', 'e', 'r', 's'), rng.choice((2, 2, 3))))})"
        ]
    if draw < 0.82:
        return [f"{indent}wait({rng.choice('de')}, {rng.choice((8, 52))})"]
    if draw < 0.92 and depth < 2:
        lines = [f"{indent}for _ in range({rng.choice((1, 2, 3))}):"]
        for _ in range(rng.randint(2, 4)):
            lines += _statement(rng, indent + "    ", depth + 1)
        return lines
    return [f"{indent}readout({rng.choice('rs')}, square({rng.choice((24, 200, 72))}, 0.05))"]


def _program(seed: int) -> str:
    rng = random.Random(seed)
    lines = []
    for _ in range(rng.randint(0, 3)):
        lines += _statement(rng, "    ", 2)
    lines.append(f"    for _ in range({rng.choice((2, 3, 5))}):")
    for _ in range(rng.randint(3, 7)):
        lines += _statement(rng, "        ", 1)
    return "\n".join(lines) + "\n"


@pytest.mark.level2
@pytest.mark.parametrize("policy", POLICIES)
def test_generated_kept_loops_with_syncs_play_as_written_out(policy: str) -> None:
    wrong = [
        seed
        for seed in range(150)
        if written_out_differs(
            _events(_program(seed), WRITTEN_OUT, policy), _events(_program(seed), KEPT, policy)
        )
    ]
    assert not wrong, f"seeds {wrong}, the first:\n{_program(wrong[0])}"
