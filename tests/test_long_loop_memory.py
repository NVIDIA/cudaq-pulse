# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loops of 1e8 rounds schedule and export in the time and memory of a few.

Two kinds of loop grew with their rounds. A measured if inside an inner loop,
whose lines then move by periods of their own (the drive line waits for each
readout and falls further behind the readout line every round), was
scheduled round by round: the scheduler's test that such a loop is steady
compared an op of the inner loop only as an op of the body. And format /2,
which keeps a loop rolled only where every event moves by one period, wrote
such a loop out once per round. The scheduler now finds the loop steady
after a few rounds; the export refuses a loop it would write out past a
bound, before it walks it.

Each program runs in a child process stopped past a CPU, wall and memory
limit, at 1e3, 2e3 and 1e8 rounds: what it schedules and exports is the
same at each, but for numbers affine in the rounds (starts after the loop,
the loop's trips and length, and the phases a tone turns by meanwhile).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from typing import Any

import pytest

from tests import _child
from tests.export_v2.plugin import child_hook

# A program of a few rounds compiles and exports in well under a second and
# a hundred MB; a round-by-round walk of 1e8 rounds takes minutes and tens of
# GB.
CPU_S = 30
RSS_MB = 600
ROUNDS = (1000, 2000, 10**8)

# The probe programs: a measured if in an inner loop while two detuned tones
# take a phase every round (G1c d2_mif), and a tone retuned (or set a phase)
# every round while its own drive of the round before holds it (G1b
# self_held and self_held_sp). Their lines move by periods of their own;
# each has a twin that syncs its lines every round.
_PROGRAMS = {
    "measured_if": """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(3)]
    r = get_readout_line(qs[0])
    shift_frequency(d[0].tone, 1e5)
    shift_frequency(d[1].tone, 1.01e5)
    drive(d[0], square(200, 0.05))
    drive(d[1], square(700, 0.05))
    for _ in range(ROUNDS):
        for _ in range(2):
            wait(d[2], 7)
            set_phase(d[0].tone, 0.654)
            set_phase(d[1].tone, 0.654)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))
        SYNC(d[2], r)
    sync(*d, r)
    wait(d[0], 5)
    drive(d[0], square(4, 0.1))
    wait(d[1], 8)
    drive(d[1], square(4, 0.1))
""",
    "self_held": """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(2)]
    shift_frequency(d[0].tone, 1e5)
    for _ in range(ROUNDS):
        set_frequency(d[0].tone, 5.1e9)
        wait(d[1], 5)
        drive(d[0], square(30, 0.1))
        wait(d[1], 20)
        SYNC(*d)
    sync(*d)
    drive(d[0], square(4, 0.1))
""",
    "self_held_sp": """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(2)]
    shift_frequency(d[0].tone, 1e5)
    for _ in range(ROUNDS):
        set_phase(d[0].tone, 0.4)
        wait(d[1], 5)
        drive(d[0], square(30, 0.1))
        wait(d[1], 20)
        SYNC(*d)
    sync(*d)
    drive(d[0], square(4, 0.1))
""",
}

# Measured ifs in an inner loop whose lines move apart, for the scheduler:
# an arm that also holds the readout line, an else arm, nested ifs on two
# readouts, the last measurement read after the loop, and a stated period.
_HEAD = """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(3)]
    r = get_readout_line(qs[0])
    r2 = get_readout_line(qs[1])
    for _ in range(ROUNDS):
"""
_TAIL = """
    sync(*d, r, r2)
    drive(d[0], square(4, 0.1))
"""
_SHAPES = {
    "both_groups": """
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))
                wait(r, 3)""",
    "else_arm": """
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))
            else:
                wait(d[2], 4)""",
    "nested_ifs": """
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            m2 = readout(r2, square(12, 0.05))
            if m:
                if m2:
                    drive(d[2], square(9, 0.1))""",
    "read_after": """
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))
    if m:
        drive(d[1], square(5, 0.1))""",
    "stated": """
        pulse.round_period(64)
        for _ in range(2):
            wait(d[2], 7)
            m = readout(r, square(10, 0.05))
            if m:
                drive(d[2], square(9, 0.1))""",
}
_PROGRAMS.update({name: _HEAD + body.lstrip("\n") + _TAIL for name, body in _SHAPES.items()})

_CHILD = """
import json
import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from tests._handles import ladder_target

source = {source!r}
scope = {{}}
exec("import cudaq_pulse as pulse\\nfrom cudaq_pulse.ops import *\\n"
     "from cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\\n" + source, scope)
n = source.count("get_drive_line") and int(source.split("range(")[1].split(")")[0])
target = ladder_target(n, clock_ghz=1.0)
system = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=list(range(n)), readout_lines=list(range(n)))]
)
passes = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]
lowered = pulse.compile(
    pulse.kernel(scope["k"], unroll_threshold=0),
    control_system=system, quantum_system=target, passes=passes, schedule="asap",
).lower(target.qudits[:n])
out = {{"mlir": lowered.mlir()}}
try:
    out["events"] = lowered.export_to_controller(version=2)["events"]
except Exception as refused:
    out["refused"] = f"{{type(refused).__name__}}: {{refused}}"
print(json.dumps(out))
"""


def _source(name: str, rounds: int, synced: bool) -> str:
    """Program *name* of *rounds* rounds; *synced*, the twin that syncs."""
    source = _PROGRAMS[name].replace("ROUNDS", str(rounds))
    if synced:
        return source.replace("SYNC(", "sync(")
    return re.sub(r"\n *SYNC\(.*\)", "", source)


def _in_a_child(name: str, rounds: int, synced: bool) -> dict[str, Any]:
    """What lowering and exporting program *name* of *rounds* rounds gives,
    in a child process that is stopped past CPU_S seconds or RSS_MB MB."""
    code = (
        _child.limits(CPU_S, RSS_MB)
        + child_hook()
        + _CHILD.format(source=_source(name, rounds, synced))
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=4 * CPU_S,
    )
    assert out.returncode == 0, f"the child exited {out.returncode}: {out.stderr[-2000:]}"
    result: dict[str, Any] = json.loads(out.stdout.splitlines()[-1])
    return result


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def _mlir_leaves(text: str) -> tuple[str, list[float]]:
    """The scheduled module's text with each number taken out, and the numbers."""
    return _NUMBER.sub("#", text), [float(x) for x in _NUMBER.findall(text)]


def _leaves(value: Any, path: str = "") -> tuple[list[str], list[Any]]:
    """The places and the values of the leaves of an export's events."""
    if isinstance(value, dict):
        places, leaves = [], []
        for key in sorted(value):
            p, v = _leaves(value[key], f"{path}.{key}")
            places += p
            leaves += v
        return places, leaves
    if isinstance(value, list):
        places, leaves = [f"{path}[]"], [len(value)]
        for i, item in enumerate(value):
            p, v = _leaves(item, f"{path}[{i}]")
            places += p
            leaves += v
        return places, leaves
    return [path], [value]


def _affine(few: Any, more: Any, most: Any, phase: bool) -> bool:
    """Whether a leaf at ROUNDS is the same at each, or moves with the rounds
    as from the first to the second (a phase modulo a turn)."""
    if few == more == most:
        return True
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (few, more, most)):
        return False
    a, b, c = ROUNDS
    ratio = (c - a) // (b - a)
    assert ratio * (b - a) == c - a
    if phase:
        return abs(math.remainder(most - few - ratio * (more - few), 2 * math.pi)) < 1e-6
    return most - few == ratio * (more - few)


def _same_but_rounds(name: str, synced: bool) -> list[dict[str, Any]]:
    """Program *name* at each of ROUNDS, checked to schedule the same but for
    numbers affine in the rounds."""
    runs = [_in_a_child(name, rounds, synced) for rounds in ROUNDS]
    skeletons, numbers = zip(*(_mlir_leaves(run["mlir"]) for run in runs), strict=True)
    assert skeletons[0] == skeletons[1] == skeletons[2]
    moved = [
        i for i, leaf in enumerate(zip(*numbers, strict=True)) if not _affine(*leaf, phase=False)
    ]
    assert not moved, [tuple(n[i] for n in numbers) for i in moved[:5]]
    return runs


def _events_same_but_rounds(runs: list[dict[str, Any]]) -> None:
    places, leaves = zip(*(_leaves(run["events"]) for run in runs), strict=True)
    assert places[0] == places[1] == places[2]
    moved = [
        (place, leaf)
        for place, *leaf in zip(places[0], *leaves, strict=True)
        if not _affine(*leaf, phase=place.endswith("phase_rad"))
    ]
    assert not moved, moved[:5]


@pytest.mark.parametrize("name", sorted(_PROGRAMS))
def test_a_loop_whose_lines_move_apart_schedules_1e8_rounds_as_1e3(name):
    # The child finishing within its limits is the bound on memory and time,
    # whether the export writes the loop out, keeps it, or refuses it.
    runs = _same_but_rounds(name, synced=False)
    big = runs[2]
    if name == "measured_if":
        # Format /2 writes this loop out once per round, and refuses to write
        # 1e8 rounds out, at once. It counts the rounds it would write out:
        # all but those before, which the export lists one by one where a
        # change in them is held back (at most 4096).
        assert "refused" in big, big.get("events", [])[:3]
        assert "iterations do not repeat one period apart" in big["refused"]
        found = re.search(r"this one's (\d+) iterations", big["refused"])
        assert found and 10**8 - 4096 <= int(found.group(1)) <= 10**8, big["refused"]
    elif name.startswith("self_held"):
        # Line 0 drives every 30 cycles and line 1 waits every 25: format /2
        # writes one loop per line, each of every round but the first that
        # is peeled off, the same at each number of rounds.
        assert all("events" in run for run in runs), [run.get("refused") for run in runs]
        _events_same_but_rounds(runs)
        loops = [e for e in runs[2]["events"] if e["kind"] == "loop"]
        assert len(loops) == 2, runs[2]["events"]
        assert all(loop["trips"] in (10**8, 10**8 - 1) for loop in loops)


@pytest.mark.parametrize("name", ["measured_if", "self_held", "self_held_sp"])
def test_a_loop_synced_every_round_exports_1e8_rounds_as_1e3(name):
    runs = _same_but_rounds(name, synced=True)
    assert all("events" in run for run in runs), [run.get("refused") for run in runs]
    _events_same_but_rounds(runs)
    # A loop whose rounds stop holding back a change is exported in parts
    # (once per change, at most 4096 rounds before the last): the last is
    # the rest of the 1e8 rounds.
    *_, loop = [e for e in runs[2]["events"] if e["kind"] == "loop"]
    assert 10**8 - 4096 <= loop["trips"] <= 10**8


def test_the_export_writes_out_a_loop_of_a_few_rounds_whose_lines_move_apart():
    # Below the bound, the loop format /2 refuses at 1e8 rounds is written
    # out round by round.
    few = _in_a_child("measured_if", 1000, synced=False)
    assert "events" in few, few.get("refused")
    assert not any(e["kind"] == "loop" and e["trips"] >= 999 for e in few["events"])


def _lowered(name: str, rounds: int, unroll: int, schedule: str) -> Any:
    """Program *name* of *rounds* rounds, its lines not synced, lowered with
    its loops kept (*unroll* 0) or unrolled."""
    import cudaq_pulse as pulse
    from cudaq_pulse.compiler import DEFAULT_PASSES

    from tests._handles import ladder_target

    source = _source(name, rounds, False)
    scope: dict[str, Any] = {}
    exec(
        "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\n"
        "from cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n" + source,
        scope,
    )
    n = int(source.split("range(")[1].split(")")[0])
    target = ladder_target(n, clock_ghz=1.0)
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=unroll),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=list(range(n)), readout_lines=list(range(n)))]
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=schedule,
    ).lower(target.qudits[:n])


def _flat(name: str, unroll: int, schedule: str) -> list[tuple[Any, ...]]:
    """The format /1 events of program *name* of 200 rounds, as (kind,
    line, start, duration, frequency, phase)."""
    return [
        (
            e["kind"],
            e.get("line"),
            e.get("start_cycles"),
            e.get("duration_cycles"),
            e.get("frequency_hz"),
            None if e.get("phase_rad") is None else round(e["phase_rad"], 9),
        )
        for e in _lowered(name, 200, unroll, schedule).export_to_controller(version=1)["events"]
    ]


_SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]


def _by_line(events: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """*events* (``_flat``), each line's in their order."""
    return sorted(events, key=lambda event: -1 if event[1] is None else event[1])


@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize("name", ["measured_if", "self_held", "self_held_sp"])
def test_a_loop_whose_lines_move_apart_kept_schedules_as_unrolled(name, schedule):
    # The rounds the scheduler does not simulate land where simulating them
    # puts them: the kept loop plays what the same loop unrolled plays, each
    # phase too up to the sync after the loop. (After it a tone the loop set
    # a phase on while a drive held it plays another phase kept than
    # unrolled, on main as here: the tone timing work's.)
    # The kept loop of self_held and self_held_sp is split: format /1 lists
    # each line's rounds in turn, so each line's events are compared.
    kept = _flat(name, 0, schedule)
    unrolled = _flat(name, 10**6, schedule)
    after = max(i for i, event in enumerate(kept) if event[0] == "sync")
    assert _by_line(kept[:after]) == _by_line(unrolled[:after])
    assert [e[:5] for e in kept[after:]] == [e[:5] for e in unrolled[after:]]


@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize("name", sorted(set(_SHAPES) - {"stated"}))
def test_a_measured_if_whose_lines_move_apart_kept_schedules_as_unrolled(name, schedule):
    # Each op of the kept loop starts where it does in the loop unrolled.
    def starts(unroll: int) -> list[tuple[Any, ...]]:
        lowered = _lowered(name, 200, unroll, schedule)
        return sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)

    assert starts(0) == starts(10**6)


# The export bounds a loop it writes out by the loop's own records, as the
# controller check bounds the rounds it plays. These export millions of
# events, gigabytes of dictionaries: level 3.
_WRITTEN_OUT = {
    # 750,000 inner rounds written out, three events each (2.25e6, under the
    # bound), in an outer loop that repeats, its first round peeled off: the
    # inner loops of the outer rounds walked to be compared and then dropped
    # do not count.
    "nested": """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(2)]
    shift_frequency(d[0].tone, 1e5)
    for _ in range(1000):
        for _ in range(750_000):
            set_frequency(d[0].tone, 5.1e9)
            wait(d[1], 5)
            drive(d[0], square(30, 0.1))
            wait(d[1], 20)
        sync(*d)
    drive(d[0], square(4, 0.1))
""",
    # A phase changed in a branch: the program computes at run time, and
    # the export writes out every round, as the check plays every round.
    "run_time": """
def k(qs):
    d = [get_drive_line(qs[i]) for i in range(2)]
    r = get_readout_line(qs[0])
    for _ in range(1_000_000):
        m = readout(r, square(10, 0.05))
        if m:
            shift_phase(d[0].tone, 0.1)
        drive(d[0], square(8, 0.1))
        wait(d[0], 2)
        wait(d[1], 3)
        drive(d[1], square(4, 0.1))
""",
}


@pytest.mark.level3
@pytest.mark.parametrize("name", sorted(_WRITTEN_OUT))
def test_the_export_writes_out_only_the_lines_that_do_not_repeat(name):
    import cudaq_pulse as pulse

    from tests._handles import ladder_target

    scope: dict[str, Any] = {}
    exec(
        "from cudaq_pulse.ops import *\n"
        "from cudaq_pulse.ops import set_frequency, shift_frequency, shift_phase\n"
        + _WRITTEN_OUT[name],
        scope,
    )
    target = ladder_target(2, clock_ghz=1.0)
    lowered = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
        ),
        quantum_system=target,
        schedule="asap",
    ).lower(target.qudits[:2])
    events = lowered.export_to_controller(version=2)["events"]

    def count(items: list[dict[str, Any]]) -> int:
        return sum(1 + (count(e["body"]) if e["kind"] == "loop" else 0) for e in items)

    # At run time, the readout line and the drive line its branch changes
    # are written out, 3 events a round, past the bound, and line 1 (2
    # events a round, another period) is a loop of its own. Nested, the
    # inner loop's lines move by periods of their own: each line is a loop
    # of its own, in the outer round peeled off and in the outer loop's
    # body, so nothing is written out.
    assert count(events) == (3 * 1_000_000 + 3 if name == "run_time" else 15)
