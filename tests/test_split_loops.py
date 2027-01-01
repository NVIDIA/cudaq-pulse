# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose lines fall into groups that repeat at different periods
(nothing in the body orders one group against another) is walked one group
at a time: format /2 writes one loop per group, each with its own period,
and format /1 lists each group's rounds in turn, as it lists two loops one
after the other. A loop of one group, or whose groups share a period, is
walked as before."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Qudit
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.controller import unroll

from tests import _seeds
from tests._handles import ladder_target
from tests.test_controller_structured import _unrolled_differences

_TARGET = ladder_target(3, clock_ghz=1.0)
_SYSTEM = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[0])]
)

# The body of the loop of the self_held kernel and of its variants: line 1
# idles 25 cycles a round while line 0 drives for 30 (base, noset), both 30
# (even), a sync at the end of each round (sync), line 1 not in the loop (one).
_BODIES = {
    "base": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 20)",
    ],
    "noset": ["wait(d[1], 5)", "drive(d[0], square(30, 0.1))", "wait(d[1], 20)"],
    "even": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 25)",
    ],
    "sync": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 20)",
        "sync(*d)",
    ],
    "one": ["set_frequency(d[0].tone, 5.1e9)", "drive(d[0], square(30, 0.1))"],
}
# The periods of the loops format /2 writes for each body, a group first
# where its first op is.
_PERIODS = {"base": [30, 25], "noset": [25, 30], "even": [30], "sync": [30], "one": [30]}


def _source(body, rounds, lines=2, before=("shift_frequency(d[0].tone, 1e5)",), readout=False):
    text = [
        "def k(qs):",
        f"    d = [get_drive_line(qs[i]) for i in range({lines})]",
        *(["    r = get_readout_line(qs[0])"] if readout else []),
        *(f"    {line}" for line in before),
        f"    for _ in range({rounds}):",
        *(f"        {line}" for line in body),
        f"    sync(*d{', r' if readout else ''})",
        "    drive(d[0], square(4, 0.1))",
    ]
    return "\n".join(text) + "\n"


def _lower(source, policy="asap", unroll_threshold=0, lines=2):
    scope: dict = {}
    exec(source, scope)
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=unroll_threshold),
        control_system=_SYSTEM,
        quantum_system=_TARGET,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    ).lower(_TARGET.qudits[:lines])


def _loops(events):
    return [e for e in events if e["kind"] == "loop"]


def _events(flat):
    """The /1 events of *flat* in order, each as what it does: kind, line,
    start, length, frequency, phase, waveform (a digest) and the arms of its
    branches; without the numbers that place an event among the other
    lines' (index, iteration, branch number)."""
    out = []
    for e in flat["events"]:
        waveform = e.get("waveform")
        digest = None
        if waveform is not None:
            text = json.dumps(waveform, sort_keys=True).encode()
            digest = hashlib.sha256(text).hexdigest()[:12]
        phase = e.get("phase_rad")
        out.append(
            [
                e["kind"],
                e["line"],
                e["start_cycles"],
                e["duration_cycles"],
                e.get("frequency_hz"),
                None if phase is None else round(phase, 9),
                digest,
                [c["arm"] for c in e.get("conditions", ())],
            ]
        )
    return out


def _per_line(events):
    """*events* (``_events``) by line, in order; syncs left out."""
    lines: dict = {}
    for e in events:
        if e[0] != "sync":
            lines.setdefault(str(e[1]), []).append(e)
    return lines


def _same(a, b):
    """Whether two lists of ``_events`` are the same, phases to rounding."""
    if len(a) != len(b):
        return False
    for p, q in zip(a, b, strict=True):
        if p[:5] != q[:5] or p[6:] != q[6:] or (p[5] is None) != (q[5] is None):
            return False
        if p[5] is not None and abs(math.remainder(p[5] - q[5], 2 * math.pi)) > 1e-6:
            return False
    return True


# The /1 events of each program below as exported before loops were split:
# `python -m tests.test_split_loops` with that build writes them.
_GOLDEN_FILE = Path(__file__).with_name("split_loops_golden.json")


def _golden():
    return json.loads(_GOLDEN_FILE.read_text())


def _as_before(name, flat, split):
    """Whether *flat* is what main exported for program *name*: the same
    events in the same order where no loop is split, and each line's events
    in the same order where one is."""
    before = _golden()[name]
    now = _events(flat)
    if not split:
        return _same(now, before)
    x, y = _per_line(now), _per_line(before)
    return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)


def _split(lowered):
    """Whether a loop of *lowered* has ops that move by different periods."""
    periods = {int(p) for p in re.findall(r"period_cycles = array<i64: (\d+)>", lowered.mlir())}
    return len(periods) > 1


def _walk(lowered, split):
    """The events and tones of the walk of *lowered*: the export's, which
    splits loops, or one that walks every loop whole, as before."""
    from cudaq_pulse import controller

    tied = controller._tied(lowered) if split else None
    with lowered._lock:
        _, events, tones = lowered._concrete().controller_program_split(
            controller._PARAMETERS,
            controller._AMPLITUDES,
            lowered.classical != (),
            split=[] if split else None,
            tied=tied,
        )
    return events, tones


def walks_split(lowered) -> bool:
    """Whether the export of *lowered* walks a loop one group of lines at a time."""
    from cudaq_pulse import controller

    split: list[int] = []
    tied = controller._tied(lowered)
    with lowered._lock:
        lowered._concrete().controller_program_split(
            controller._PARAMETERS,
            controller._AMPLITUDES,
            lowered.classical != (),
            split=split,
            tied=tied,
        )
    return bool(split[0])


def by_line(events):
    """Each line's *events* (format /1 dictionaries, in order), every number
    kept, tones and branches included, but for their places in the list: an
    event's index, and the readouts, answers and requests it reads, named
    by what they are (kind, line, start)."""

    def named(i):
        e = events[i]
        return (e["kind"], e.get("line"), e["start_cycles"])

    lines: dict = {}
    for event in events:
        e = {k: v for k, v in event.items() if k != "index"}
        if "refs" in e:
            e["refs"] = [named(i) for i in e["refs"]]
        if "conditions" in e:
            e["conditions"] = [
                {
                    k: [named(i) for i in v] if k in ("readouts", "answers") else v
                    for k, v in c.items()
                }
                for c in e["conditions"]
            ]
        lines.setdefault(str(e.get("line")), []).append(e)
    return lines


def _as_walked(lowered):
    """Whether each line's events of the export's walk, with their tone and
    branch numbers, are those of the walk of every loop whole."""
    (split, tones), (whole, before) = _walk(lowered, True), _walk(lowered, False)
    return by_line(split) == by_line(whole) and tones == before


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("name", list(_BODIES))
def test_a_loop_is_written_as_one_loop_per_group_of_lines_that_repeat_alike(name, policy):
    lowered = _lower(_source(_BODIES[name], 6), policy)
    flat, structured = lowered.export_to_controller(), lowered.export_to_controller(version=2)
    assert [loop["period_cycles"] for loop in _loops(structured["events"])] == _PERIODS[name]
    # /2 unrolls to /1 exactly.
    assert _unrolled_differences(flat, structured) == []
    # Each line does what it did; a loop not split is listed as it was.
    assert _as_before(f"body:{name}:{policy}", flat, _split(lowered))
    assert _as_walked(lowered)


@pytest.mark.level0
def test_a_split_loop_lists_each_groups_rounds_in_turn():
    flat = _lower(_source(_BODIES["base"], 3)).export_to_controller()
    order = [(e["kind"], e["line"], e["start_cycles"]) for e in flat["events"]]
    assert order == [
        ("drive", 0, 0),
        ("drive", 0, 30),
        ("drive", 0, 60),
        ("wait", 1, 0),
        ("wait", 1, 5),
        ("wait", 1, 25),
        ("wait", 1, 30),
        ("wait", 1, 50),
        ("wait", 1, 55),
        ("sync", None, 90),
        ("drive", 0, 90),
    ]


@pytest.mark.level0
def test_a_split_loop_of_a_hundred_million_rounds_exports_at_once():
    lowered = _lower(_source(_BODIES["base"], 10**8))
    began = time.perf_counter()
    structured = lowered.export_to_controller(version=2)
    took = time.perf_counter() - began
    loops = _loops(structured["events"])
    assert [
        (loop["period_cycles"], loop.get("first_iteration", 0) + loop["trips"]) for loop in loops
    ] == [
        (30, 10**8),
        (25, 10**8),
    ]
    assert len(structured["events"]) < 10
    # Main took 474-609 s, writing 3e8 events.
    assert took < 5.0, took


# Statements on line i of a random body; line 2 has the readout line r.
def _statement(rng, line):
    tone = f"d[{line}].tone"
    return rng.choice(
        [
            f"wait(d[{line}], {rng.randint(1, 40)})",
            f"drive(d[{line}], square({rng.randint(2, 40)}, 0.1))",
            f"drive(d[{line}], gaussian({rng.randint(8, 32)}, 0.1, 4.0))",
            f"shift_phase({tone}, {rng.choice([0.25, 0.3, 1.7])})",
            f"set_phase({tone}, {rng.choice([0.0, 0.4])})",
            f"set_frequency({tone}, {5.0e9 + 1.0e8 * line + rng.choice([0.0, 2.0e5])})",
        ]
    )


def _random_body(rng):
    lines = rng.choice([2, 3])
    readout = rng.random() < 0.3
    body = []
    for _ in range(rng.randint(2, 9)):
        roll = rng.random()
        if roll < 0.08 and lines > 1:
            a, b = rng.sample(range(lines), 2)
            body.append(f"sync(d[{a}], d[{b}])")
        elif roll < 0.15 and readout:
            line = rng.randrange(lines)
            body += [
                "m = readout(r, square(20, 0.05))",
                "if m:",
                f"    drive(d[{line}], square(12, 0.1))",
            ]
        else:
            body.append(_statement(rng, rng.randrange(lines)))
    before = [
        f"shift_frequency(d[{i}].tone, {1e5 * (i + 1)})" for i in range(lines) if rng.random() < 0.6
    ]
    return body, lines, readout, before


def _programs(seed):
    """Three random programs of *seed*: (name, source, policy, lines)."""
    rng = random.Random(seed)
    out = []
    for k in range(3):
        body, lines, readout, before = _random_body(rng)
        rounds = rng.choice([2, 3, 7])
        policy = rng.choice(["asap", "alap"])
        out.append(
            (f"fuzz:{seed}:{k}", _source(body, rounds, lines, before, readout), policy, lines)
        )
    return out


_SPLIT_SEEDS = [*range(24)]


@pytest.mark.parametrize("seed", _SPLIT_SEEDS)
def test_random_loops_unroll_to_format_1_and_keep_each_lines_events(seed):
    golden = _golden()
    for name, source, policy, lines in _programs(seed):
        lowered = _lower(source, policy, lines=lines)
        flat, structured = lowered.export_to_controller(), lowered.export_to_controller(version=2)
        assert _unrolled_differences(flat, structured) == [], source
        split = _split(lowered)
        if not split:
            # One period: /1 lists the loop round by round.
            rounds_seen = [e["iteration"][0] for e in flat["events"] if e["iteration"]]
            assert rounds_seen == sorted(rounds_seen), source
        if name in golden:
            assert _as_before(name, flat, split), source
        assert _as_walked(lowered), source


@pytest.mark.level3
def test_random_loops_unroll_to_format_1_and_keep_each_lines_events_at_every_seed():
    _seeds.every_seed(
        test_random_loops_unroll_to_format_1_and_keep_each_lines_events,
        range(1000),
        keep="_SPLIT_SEEDS",
    )


def test_unroll_reads_sibling_loops_as_it_reads_loops_one_after_the_other():
    structured = _lower(_source(_BODIES["base"], 4)).export_to_controller(version=2)
    flat = unroll(structured)
    assert [e["line"] for e in flat["events"]] == [0] * 4 + [1] * 8 + [None, 0]


@pulse.kernel
def _echo(qudit, window):
    line = get_drive_line(qudit)  # noqa: F821
    lead = (window - 40) // 2
    wait(line, lead)  # noqa: F821
    drive(line, square(40, 0.1))  # noqa: F821
    wait(line, window - 40 - lead)  # noqa: F821


def test_the_readers_of_the_walks_take_a_split_loop():
    from cudaq_pulse import controller
    from cudaq_pulse._program_pieces import at_round_starts
    from cudaq_pulse.controller import DriveLine

    lowered = _lower(_source(_BODIES["base"], 6))
    flat = lowered.export_to_controller()
    # The checks walk every loop whole: the instruction counts are every
    # execution and the first round's, and with no loop of round starts
    # left, a shot may be cut anywhere, as before.
    total, held = controller._rolled_counts(controller._rolled_walk(lowered)[1], True)
    assert total == len(flat["events"])
    assert held == sum(not any(e["iteration"]) for e in flat["events"])
    assert at_round_starts(lowered, [0, 30, 50, 60, 150]) == [0, 30, 50, 60, 150]

    # Two lines that are tones of one shared physical line.
    shared = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1],
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=[DriveLine([0, 1], max_concurrent_tones=2)])]
        ),
    )
    scope: dict = {}
    exec(_source(_BODIES["noset"], 6, before=()), scope)
    kernel = pulse.kernel(scope["k"], unroll_threshold=0)
    on_shared = pulse.compile(kernel, quantum_system=shared).lower(shared.qudits[:2])
    # Its handles share one output: the loop stays whole and, its lines
    # moving by different periods, is written out round by round, as before.
    structured = on_shared.export_to_controller(version=2)
    assert _loops(structured["events"]) == []
    assert not walks_split(on_shared)
    assert unroll(structured)["events"] == on_shared.export_to_controller()["events"]

    # Idle fills in line 1's rounds, which idle 150 cycles while line 0
    # drives for 100.
    scope = {}
    exec(_source(["drive(d[0], square(100, 0.1))", "wait(d[1], 150)"], 6, before=()), scope)
    compiled = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), quantum_system=_TARGET, schedule="asap"
    )
    filled = compiled.replace_idle(pulse.IdleReplacement(_echo, threshold=100)).lower(
        _TARGET.qudits[:2]
    )
    structured = filled.export_to_controller(version=2)
    assert sorted(loop["period_cycles"] for loop in _loops(structured["events"])) == [100, 150]
    assert _unrolled_differences(filled.export_to_controller(), structured) == []


# Two readout lines, line 0 measuring every 30 cycles and line 1 every 25,
# apart from each other for the two rounds.
_READOUTS = [
    "readout(r[0], square(10, 0.05))",
    "wait(r[0], 20)",
    "wait(r[1], 15)",
    "readout(r[1], square(5, 0.05))",
    "wait(r[1], 5)",
]


def _on_detectors(detectors):
    scope: dict = {}
    source = "\n".join(
        [
            "def k(qs):",
            "    r = [get_readout_line(qs[i]) for i in range(2)]",
            "    for _ in range(2):",
            *(f"        {line}" for line in _READOUTS),
            "    sync(*r)",
        ]
    )
    exec(source + "\n", scope)
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], detectors=detectors)
        ]
    )
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), control_system=system, quantum_system=_TARGET
    ).lower(_TARGET.qudits[:2])


def test_lines_that_share_a_detector_stay_in_one_group():
    # On one detector the loop stays whole: written out round by round, as
    # before.
    for detectors, loops in (({0: 0, 1: 1}, 2), ({0: 0, 1: 0}, 0)):
        lowered = _on_detectors(detectors)
        structured = lowered.export_to_controller(version=2)
        assert len(_loops(structured["events"])) == loops, detectors
        assert walks_split(lowered) == (loops == 2)
        assert _unrolled_differences(lowered.export_to_controller(), structured) == []
        assert _as_walked(lowered)


def test_the_links_of_one_processor_are_tied():
    from cudaq_pulse import controller

    links = {"a": pulse.Link(), "b": pulse.Link(), "c": pulse.Link()}
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1],
                readout_lines=[0],
                processors=[pulse.Processor(links=["a", "b"]), pulse.Processor(links=["c"])],
            )
        ],
        links=links,
    )
    scope: dict = {}
    exec(_source(_BODIES["base"], 4), scope)
    lowered = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), control_system=system, quantum_system=_TARGET
    ).lower(_TARGET.qudits[:2])
    machine = lowered.options.machine
    assert controller._tied(lowered)[1] == (
        tuple(sorted([machine.link_id("a"), machine.link_id("b")])),
    )
    # No call: the loop splits as on a system without processors.
    assert walks_split(lowered)


@pulse.classical(max_latency_ns=200)
def _detuning() -> float:
    return 0.0


def _tracked_tones_k(a, b):
    d = [get_drive_line(a), get_drive_line(b)]  # noqa: F821
    upper = d[0].tones[(1, 2)]
    x = _detuning.submit().result()
    shift_frequency(d[0].tone, x)  # noqa: F821
    shift_frequency(upper, x)  # noqa: F821
    shift_frequency(d[1].tone, x)  # noqa: F821
    for _ in range(4):
        drive(d[0], square(16, 0.1))  # noqa: F821
        drive(d[1], square(25, 0.1))  # noqa: F821
        drive(d[0], square(16, 0.1), tone=upper)  # noqa: F821
    sync(*d)  # noqa: F821


_tracked_tones = pulse.kernel(_tracked_tones_k, unroll_threshold=0)


def test_a_split_loop_numbers_its_tones_and_branches_as_the_whole_loop_did():
    # Line 0 plays its own tone and its 1-2 tone every 32 cycles, line 1 its
    # own every 25: the walk numbers the tones tracked at run time in the
    # order the program first plays them (line 0's, line 1's, the 1-2 tone),
    # not in the order of the groups.
    lowered = pulse.compile(_tracked_tones, control_system=_SYSTEM, quantum_system=_TARGET).lower(
        *_TARGET.qudits[:2]
    )
    assert walks_split(lowered)
    assert _as_walked(lowered)
    flat = lowered.export_to_controller()
    assert _unrolled_differences(flat, lowered.export_to_controller(version=2)) == []
    tones = [e["tone"] for e in flat["events"] if e["kind"] == "drive" and "tone" in e]
    assert tones[:3] == [0, 2, 0]


def test_a_value_an_if_yields_ties_what_it_is_computed_from():
    # k is what the if yields: it comes from the readout, whatever the if
    # tests, so the drive on line 1 that reads it is with the readout.
    scope: dict = {}
    source = "\n".join(
        [
            "def k(qs):",
            "    d = [get_drive_line(qs[i]) for i in range(2)]",
            "    r = get_readout_line(qs[0])",
            "    for i in range(4):",
            "        m = readout(r, square(20, 0.05))",
            "        wait(r, 10)",
            "        k = False",
            "        if i < 2:",
            "            if m:",
            "                k = True",
            "        if k:",
            "            drive(d[1], square(25, 0.1))",
            "        else:",
            "            wait(d[1], 25)",
            "    sync(*d, r)",
        ]
    )
    exec(source + "\n", scope)
    lowered = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), control_system=_SYSTEM, quantum_system=_TARGET
    ).lower(_TARGET.qudits[:2])
    structured = lowered.export_to_controller(version=2)
    assert not walks_split(lowered)
    assert _unrolled_differences(lowered.export_to_controller(), structured) == []


def _two_qudits(controllers):
    return pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1],
        control_system=pulse.ControlSystem(controllers=controllers),
    )


def _role_kernel():
    def k(a: Qudit, b: Qudit, f: float):
        d = [get_drive_line(a), get_drive_line(b)]  # noqa: F821
        set_frequency(d[0].tone, f)  # noqa: F821
        for _ in range(6):
            drive(d[0], square(30, 0.1))  # noqa: F821
            wait(d[1], 5)  # noqa: F821
            wait(d[1], 20)  # noqa: F821
        sync(*d)  # noqa: F821

    return pulse.kernel(k, unroll_threshold=0)


def test_symbols_land_on_the_events_whose_values_they_name():
    # A runtime frequency f on line 0: each of its drives names f, and none
    # of line 1's waits does, whether the export splits the loop (one
    # controller) or walks it whole (two).
    from cudaq_pulse import controller
    from cudaq_pulse._coupling_limits import _PlainView

    def named(program):
        found = []
        for e in program["events"]:
            if e["kind"] in ("drive", "wait"):
                found.append((e["kind"], e.get("symbols", {}).get("frequency_hz")))
        return found

    one = _two_qudits([pulse.Controller(drive_lines=[0, 1])])
    lowered = _role_kernel().lower(one.qudits[0], one.qudits[1], 5.1e9)
    assert walks_split(lowered)
    found = named(lowered.export_to_controller())
    assert ("drive", ["f"]) in found
    assert all(names == (["f"] if kind == "drive" else None) for kind, names in found)
    # A program with a coupling line is walked whole (its check's view), and
    # so is what its events depend on.
    module = lowered._module
    ties = controller._tied(lowered) or ([], [])
    assert _PlainView(module, {}).controller_dependencies(ties) == module.controller_dependencies(
        None
    )
    assert module.controller_dependencies(None) != module.controller_dependencies(ties)

    two = _two_qudits([pulse.Controller(drive_lines=[0]), pulse.Controller(drive_lines=[1])])
    lowered = _role_kernel().lower(two.qudits[0], two.qudits[1], 5.1e9)
    for index in (0, 1):
        found = named(lowered.export_to_controller(controller=index))
        assert found
        assert all(names == (["f"] if kind == "drive" else None) for kind, names in found)


def _role_readouts():
    def k(a: Qudit, b: Qudit, f: float):
        r = [get_readout_line(a), get_readout_line(b)]  # noqa: F821
        set_frequency(r[0].tone, f)  # noqa: F821
        for _ in range(2):
            readout(r[0], square(10, 0.05))  # noqa: F821
            wait(r[0], 20)  # noqa: F821
            wait(r[1], 15)  # noqa: F821
            readout(r[1], square(5, 0.05))  # noqa: F821
            wait(r[1], 5)  # noqa: F821
        sync(*r)  # noqa: F821

    return pulse.kernel(k, unroll_threshold=0)


def _symbols(program):
    """Each event's kind, line and symbols."""
    return [(e["kind"], e["line"], e.get("symbols")) for e in program["events"]]


def test_placements_that_tie_their_lines_apart_name_their_own_symbols():
    # Qudits 0 and 1 share a detector (one group: the loop is written out),
    # qudits 2 and 3 do not (the loop is split): each placement's exports
    # name the symbols they name when exported alone, whichever placement
    # of the kernel is exported first.
    from cudaq_pulse import controller

    system = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1, 2, 3],
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(readout_lines=[0, 1, 2, 3], detectors={0: 0, 1: 0, 2: 1, 3: 2})
            ]
        ),
    )
    q = system.qudits

    def exports(kernel, a, b):
        lowered = kernel.lower(q[a], q[b], 7.1e9)
        flat = _symbols(lowered.export_to_controller())
        structured = lowered.export_to_controller(version=2)
        return lowered, flat, _symbols(unroll(structured)), len(_loops(structured["events"]))

    alone = {(a, b): exports(_role_readouts(), a, b)[1:] for a, b in ((0, 1), (2, 3))}
    for flat, _, _ in alone.values():
        named = [symbols for kind, line, symbols in flat if kind == "readout"]
        assert {s.get("qudit") for s in named} == {"s0", "s1"}
        assert any(s.get("frequency_hz") == ["f"] for s in named)
    for order in ([(0, 1), (2, 3)], [(2, 3), (0, 1)]):
        kernel = _role_readouts()
        for a, b in order:
            lowered, flat, unrolled, loops = exports(kernel, a, b)
            assert walks_split(lowered) == (a == 2)
            assert loops == (2 if a == 2 else 0)
            assert (flat, unrolled, loops) == alone[(a, b)], (order, a)
            # The ties of a placement are found once, on its first export.
            assert controller._kept_ties(lowered)[1] is controller._tied(lowered)


def test_the_ties_of_a_placement_are_found_once(monkeypatch):
    from cudaq_pulse import controller

    found = []
    ties_of = controller._ties_of
    monkeypatch.setattr(controller, "_ties_of", lambda *args: found.append(1) or ties_of(*args))
    # Two readout lines on one detector: the system has ties to look for.
    lowered = _on_detectors({0: 0, 1: 0})
    lowered.export_to_controller()
    lowered.export_to_controller(version=2)
    lowered.export_to_controller()
    assert found == [1]


def _retuned_pairs(rounds):
    """Two drive lines, each moving its tone's frequency every round (so no
    round repeats the one before), the first every 30 cycles and the second
    every 25: two groups written out round by round."""
    scope: dict = {}
    source = "\n".join(
        [
            "def k(qs):",
            "    d = [get_drive_line(qs[i]) for i in range(2)]",
            f"    for _ in range({rounds}):",
            "        shift_frequency(d[0].tone, 1e3)",
            "        drive(d[0], square(30, 0.1))",
            "        shift_frequency(d[1].tone, 2e3)",
            "        drive(d[1], square(25, 0.1))",
            "    sync(*d)",
        ]
    )
    exec(source + "\n", scope)
    # No controller: no check plays the loop first (a check bounds the
    # rounds it plays, the whole loop's), so the export's own bound refuses.
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), quantum_system=_TARGET
    ).lower(_TARGET.qudits[:2])


def test_the_bound_on_a_loop_written_out_counts_every_group():
    # Split, a few rounds are written out group by group, one event a round
    # each.
    few = _retuned_pairs(100)
    assert walks_split(few)
    events = few.export_to_controller(version=2)["events"]
    assert len(events) == 201 and not _loops(events)
    # 2.5e6 rounds are under the bound one group at a time (2.5e6 events)
    # and over it together (5e6): refused, as main refuses the whole loop.
    # The loop's first round is taken off: under the default policy the
    # second line's first drive starts later than its tone came into the
    # loop, where the loop written out makes the first change.
    with pytest.raises(ValueError, match=r"iterations do not repeat one period apart") as refused:
        _retuned_pairs(2_500_000).export_to_controller(version=2)
    assert re.search(r"this one's 2499999 iterations make more than 4194304", str(refused.value)), (
        refused.value
    )


def test_a_tone_that_plays_on_another_line_ties_that_line():
    # Line 0's tone plays on line 1 before the loop, and takes a phase in
    # it: the pulses on line 1 hold the tone, so the loop is not split
    # though line 0 moves every 21 cycles and line 1 every 3.
    scope: dict = {}
    source = "\n".join(
        [
            "def k(qs):",
            "    d = [get_drive_line(qs[i]) for i in range(2)]",
            "    drive(d[1], square(12, 0.1), tone=d[0].tone)",
            "    for _ in range(300):",
            "        wait(d[0], 13)",
            "        wait(d[1], 3)",
            "        wait(d[0], 8)",
            "        shift_phase(d[0].tone, -0.7)",
            "    sync(*d)",
            "    drive(d[0], square(16, 0.1))",
        ]
    )
    exec(source + "\n", scope)
    lowered = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), control_system=_SYSTEM, quantum_system=_TARGET
    ).lower(_TARGET.qudits[:2])
    assert _split(lowered)
    assert not walks_split(lowered)


def _tone_loop(first, lines, waits, system=_SYSTEM, target=_TARGET, readout=False):
    """A kernel whose tone of line *first[0]* plays first by *first[1]*
    (a statement) on another line, then, in a loop of 300 rounds, line
    *lines[0]* moves 21 cycles a round and takes a phase while line
    *lines[1]* moves *waits* cycles: lowered on *target* with *system*."""
    scope: dict = {}
    source = "\n".join(
        [
            "def k(qs):",
            "    d = [get_drive_line(qs[i]) for i in range(3)]",
            *(["    r = get_readout_line(qs[0])"] if readout else []),
            f"    {first}",
            "    for _ in range(300):",
            f"        wait({lines[0]}, 13)",
            f"        wait({lines[1]}, {waits})",
            f"        wait({lines[0]}, 8)",
            f"        shift_phase({lines[0]}.tone, -0.7)",
            f"    sync(*d{', r' if readout else ''})",
            f"    drive({lines[0]}, square(16, 0.1))",
        ]
    )
    exec(source + "\n", scope)
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), control_system=system, quantum_system=target
    ).lower(target.qudits[:3])


def test_a_tone_probed_on_another_line_ties_that_line():
    # Line 1's tone is probed on the readout line before the loop: the
    # probe holds the tone, so the loop is not split though line 1 moves
    # every 21 cycles and the readout line every 3.
    lowered = _tone_loop(
        "probe(r, square(12, 0.1), tone=d[1].tone)", ("d[1]", "r"), 3, readout=True
    )
    assert _split(lowered)
    assert not walks_split(lowered)


def test_a_tone_ties_the_lines_that_share_hardware_with_a_line_it_plays_on():
    # Line 0's tone plays on line 1, which shares one output with line 2:
    # the three are one group, so the loop is not split though line 0
    # moves every 21 cycles and line 2 every 3.
    from cudaq_pulse.controller import DriveLine

    system = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, DriveLine([1, 2], max_concurrent_tones=2)])]
    )
    target = pulse.quantum_system("transmon_surface17", layout=[0, 1, 2], control_system=system)
    lowered = _tone_loop(
        "drive(d[1], square(12, 0.1), tone=d[0].tone)", ("d[0]", "d[2]"), 3, system, target
    )
    assert _split(lowered)
    assert not walks_split(lowered)
    # Without line 0's tone on line 1, line 0 and line 2 are apart.
    apart = _tone_loop("drive(d[1], square(12, 0.1))", ("d[0]", "d[2]"), 3, system, target)
    assert walks_split(apart)


@pytest.mark.parametrize("loop", ["no_line_2", "line_2", "split"])
def test_a_check_and_an_export_choose_alike_in_either_order(loop):
    # With a frequency change, no change of the loop is held back, line 2
    # in the loop or not: each is made where its tone and line are free in
    # every round, as the loop written out makes it. Neither walk walks
    # again, and the check after the export takes its choice. Without a
    # frequency change, each phase shift is made at the start of its round,
    # line 2 moves by a period of its own, and the export splits the loop:
    # the check's walk, which splits nothing, and the export's each keep
    # their own choice, whichever is made first.
    from cudaq_pulse import controller

    line_2 = loop != "no_line_2"
    retunes = loop != "split"
    source = "\n".join(
        [
            "def k(qs):",
            "    d = [get_drive_line(qs[i]) for i in range(3)]",
            *(["    shift_frequency(d[0].tone, 1e5)"] if retunes else []),
            "    drive(d[0], square(4, 0.1), tone=d[1].tone)",
            "    drive(d[0], square(24, 0.1))",
            "    for _ in range(65):",
            "        shift_phase(d[1].tone, 0.3)",
            "        shift_phase(d[0].tone, 0.1)",
            "        wait(d[1], 13)",
            *(
                ["        drive(d[2], square(7, 0.1))", "        shift_phase(d[2].tone, 0.2)"]
                if line_2
                else []
            ),
            *(["    shift_frequency(d[1].tone, 1e5)"] if retunes else []),
            "    drive(d[0], square(16, 0.1))",
            "    drive(d[1], square(16, 0.1))",
            "    drive(d[2], square(16, 0.1))",
            "    drive(d[0], square(4, 0.1), tone=d[1].tone)",
        ]
    )
    scope: dict = {}
    exec(source + "\n", scope)
    lacking = pulse.Controller(
        drive_lines=[0, 1, 2],
        readout_lines=[0],
        supports=["play", "readout", "wait", "sync", "branch", "loop"],
    )
    found = []
    for export_first in (False, True):
        lowered = pulse.compile(
            pulse.kernel(scope["k"], unroll_threshold=0),
            control_system=_SYSTEM,
            quantum_system=_TARGET,
        ).lower(_TARGET.qudits[:3])
        module = lowered._concrete()
        walks = {}

        def check(module=module, walks=walks):
            before = module.rolled_walks()
            unknown = module.unknown_tone(False)
            walks["check"] = module.rolled_walks() - before
            return unknown

        def export(lowered=lowered, module=module, walks=walks):
            before = module.rolled_walks()
            exported = lowered.export_to_controller(version=2)
            walks["export"] = module.rolled_walks() - before
            return exported

        if export_first:
            exported = export()
            unknown = check()
        else:
            unknown = check()
            exported = export()
        found.append(
            (
                exported,
                unknown,
                module.unknown_tone(True),
                module.rolled_again(False),
                list(controller.check(lowered)),
                list(controller.check(lowered, lacking)),
            )
        )
        if not retunes:
            # Each walks for itself: the export, after the check, stops
            # where it finds the loop to split, then walks it split.
            assert walks == (
                {"export": 1, "check": 1} if export_first else {"check": 1, "export": 2}
            )
        else:
            assert walks == (
                {"export": 1, "check": 0} if export_first else {"check": 1, "export": 1}
            )
    assert found[0] == found[1]
    assert walks_split(lowered) == (not retunes)
    assert not module.rolled_promoted(False, controller._walk_key(lowered, True))
    assert not found[0][3]
    if retunes:
        # The phases the loop written out gives.
        written = pulse.compile(
            pulse.kernel(scope["k"], unroll_threshold=10**7),
            control_system=_SYSTEM,
            quantum_system=_TARGET,
        ).lower(_TARGET.qudits[:3])

        def drives(program):
            return [
                (e["line"], e["start_cycles"], e["phase_rad"])
                for e in program.export_to_controller()["events"]
                if e["kind"] == "drive"
            ]

        kept, out = sorted(drives(lowered)), sorted(drives(written))
        assert [k[:2] for k in kept] == [o[:2] for o in out]
        for k, o in zip(kept, out):
            assert abs(math.remainder(k[2] - o[2], 2 * math.pi)) < 1e-9


def test_a_tone_change_on_no_line_keeps_the_symbols():
    # A change of a tone of its own before it plays is on no line: -1 in the
    # walk of what events depend on, None in the export. It aligns, so the
    # call's events keep their symbols.
    from cudaq_pulse import controller

    dependencies = [("frame_update", -1, {}), ("drive", 0, {"frequency_hz": ["f"]})]
    events = [{"kind": "frame_update", "line": None}, {"kind": "drive", "line": 0}]
    assert controller._aligned(dependencies, events)
    assert not controller._aligned(dependencies, [events[0], {"kind": "drive", "line": 1}])
    assert not controller._aligned([("frame_update", 0, {}), dependencies[1]], events)


if __name__ == "__main__":
    found = {}
    for body in _BODIES:
        for policy in ("asap", "alap"):
            found[f"body:{body}:{policy}"] = _events(
                _lower(_source(_BODIES[body], 6), policy).export_to_controller()
            )
    for seed in _SPLIT_SEEDS:
        for name, source, policy, lines in _programs(seed):
            found[name] = _events(_lower(source, policy, lines=lines).export_to_controller())
    rows = (f"{json.dumps(name)}: {json.dumps(events)}" for name, events in sorted(found.items()))
    _GOLDEN_FILE.write_text("{\n" + ",\n".join(rows) + "\n}\n")
